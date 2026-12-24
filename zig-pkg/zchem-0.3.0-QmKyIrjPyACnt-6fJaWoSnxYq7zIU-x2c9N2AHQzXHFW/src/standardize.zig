//! Molecule standardization: the part of RDKit's `MolStandardize` that a
//! compound registration needs to turn a drawn or supplied structure into
//! the one it files it under.
//!
//! - `fragments` splits a molecule into its connected components, and
//!   `largestFragment` picks one the way RDKit's `LargestFragmentChooser`
//!   does.
//! - `Uncharger` neutralizes charges by adding and removing hydrogens: a
//!   port of RDKit's `Uncharger` (`MolStandardize/Charge.cpp`).
//! - `fragmentParent` and `chargeParent` combine the two without RDKit's
//!   clean-up (see `Standardizer` for RDKit's parents).
//! - `Normalizer` rewrites functional groups into a preferred form with
//!   reaction transforms (`reaction.zig`): RDKit's `Normalizer` with its
//!   default transforms.
//! - `MetalDisconnector`, `Reionizer` and `FragmentRemover` are RDKit's
//!   (`Metal.cpp`, `Charge.cpp`, `Fragment.cpp`) with their default
//!   patterns and tables.
//! - `Standardizer` holds all of them and runs RDKit's `Cleanup` and its
//!   parents: fragment, charge, isotope, stereo, tautomer (with
//!   `tautomer.zig`) and super, each with or without `skipStandardize`.
//! - `removeStereo`, `removeIsotopes` and `clearAtomMaps` drop one kind of
//!   information each.
//!
//! Everything takes sanitized molecules and gives back sanitized molecules,
//! and enhanced stereo groups go with their atoms.
//!
//! Some choices depend on zchem's canonical ranks or canonical SMILES,
//! which are not RDKit's: which sites the uncharger leaves charged when it
//! does not neutralize all of them, which of several fragments of equal
//! size and weight is the largest, which product the normalizer takes when
//! a transform fits at several places, which acid the reionizer ionizes
//! when a pattern fits at several, and how the charge of a ligand bound to
//! several metals is shared out. None of them depends on the input atom
//! order (RDKit's last two do), but RDKit can pick differently; see
//! "Standardization" in `docs/rdkit-differences.md`, which also lists the
//! deliberate differences.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const canon = @import("canon.zig");
const hydrogens = @import("hydrogens.zig");
const atrop = @import("atrop.zig");
const nontetrahedral = @import("nontetrahedral.zig");
const query_mod = @import("query.zig");
const reaction = @import("reaction.zig");
const sanitize_mod = @import("sanitize.zig");
const smarts = @import("smarts.zig");
const smiles_writer = @import("smiles_writer.zig");
const stereo = @import("stereo.zig");
const substructure = @import("substructure.zig");
const tautomer_mod = @import("tautomer.zig");
const valence = @import("valence.zig");

const Mol = mol_mod.Mol;
const Atom = mol_mod.Atom;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Query = query_mod.Query;

/// Changing charges and hydrogen counts ends in a new sanitization, which
/// can fail: the input was not a sanitized molecule, or (rarely) the
/// neutral form has no Kekule structure.
pub const Error = sanitize_mod.SanitizeError;

const none = std.math.maxInt(u32);

// ---------------------------------------------------------------------------
// Fragments

/// The connected components of a molecule. Bonds of every order connect,
/// dative and zero-order bonds included, as in RDKit's `GetMolFrags`.
pub const Components = struct {
    allocator: Allocator,
    /// Component of every atom. Components are numbered in the order of
    /// their lowest atom.
    of: []u32,
    count: u32,

    pub fn find(allocator: Allocator, mol: *const Mol) Allocator.Error!Components {
        const n = mol.numAtoms();
        const of = try allocator.alloc(u32, n);
        errdefer allocator.free(of);
        @memset(of, none);
        const stack = try allocator.alloc(AtomIdx, n);
        defer allocator.free(stack);
        var count: u32 = 0;
        for (0..n) |seed| {
            if (of[seed] != none) continue;
            of[seed] = count;
            stack[0] = @intCast(seed);
            var top: usize = 1;
            while (top > 0) {
                top -= 1;
                const a = stack[top];
                for (mol.bondsOf(a)) |bi| {
                    const nbr = mol.neighbor(a, bi);
                    if (of[nbr] != none) continue;
                    of[nbr] = count;
                    stack[top] = nbr;
                    top += 1;
                }
            }
            count += 1;
        }
        return .{ .allocator = allocator, .of = of, .count = count };
    }

    pub fn deinit(self: *Components) void {
        self.allocator.free(self.of);
        self.* = undefined;
    }
};

/// Copies components into molecules of their own: all of them, component
/// `c` into `outs[c]`, or just `only` into `outs[0]`.
///
/// Atoms keep their relative order, and every atom keeps its bond list in
/// the order it had. A component contains all neighbours of its atoms, so
/// the chirality tags, which are relative to that list, stay valid as they
/// are; so do hydrogen counts, valences and aromaticity.
fn copyComponents(allocator: Allocator, mol: *const Mol, of: []const u32, outs: []Mol, only: ?u32) Allocator.Error!void {
    const n = mol.numAtoms();
    const atom_map = try allocator.alloc(AtomIdx, n);
    defer allocator.free(atom_map);
    const bond_map = try allocator.alloc(BondIdx, mol.numBonds());
    defer allocator.free(bond_map);

    for (mol.atoms.items, 0..) |a, i| {
        if (only) |c| if (of[i] != c) continue;
        atom_map[i] = try outs[if (only == null) of[i] else 0].addAtom(a);
    }
    for (mol.bonds.items, 0..) |b, bi| {
        if (only) |c| if (of[b.begin] != c) continue;
        const out = &outs[if (only == null) of[b.begin] else 0];
        const nb = try out.addBond(atom_map[b.begin], atom_map[b.end], b.order);
        var copy = b;
        copy.begin = atom_map[b.begin];
        copy.end = atom_map[b.end];
        copy.stereo_atoms = if (b.stereo == .none) .{ 0, 0 } else .{ atom_map[b.stereo_atoms[0]], atom_map[b.stereo_atoms[1]] };
        out.bonds.items[nb] = copy;
        bond_map[bi] = nb;
    }
    // `addBond` appended to the bond lists in bond index order, which need
    // not be the order of the lists copied from.
    for (0..n) |i| {
        if (only) |c| if (of[i] != c) continue;
        const out = &outs[if (only == null) of[i] else 0];
        for (mol.bondsOf(@intCast(i)), out.adjacency.items[atom_map[i]].items) |old, *new| new.* = bond_map[old];
    }
    if (mol.coords) |coords| {
        for (outs) |*out| {
            if (out.numAtoms() == 0) continue;
            out.coords = try allocator.alloc(mol_mod.Coord, out.numAtoms());
            out.coords_3d = mol.coords_3d;
        }
        for (coords, 0..) |xyz, i| {
            if (only) |c| if (of[i] != c) continue;
            outs[if (only == null) of[i] else 0].coords.?[atom_map[i]] = xyz;
        }
    }
    // Atom labels go with their atoms.
    for (mol.atom_labels.items) |l| {
        if (only) |c| if (of[l.atom] != c) continue;
        try outs[if (only == null) of[l.atom] else 0].setAtomLabel(atom_map[l.atom], l.text);
    }
    // A stereo group goes with its members: a group whose centres are in
    // several components becomes one group in each, as RDKit's `GetMolFrags`
    // splits it.
    if (mol.stereo_groups.items.len == 0) return;
    const members = try allocator.alloc(AtomIdx, n);
    defer allocator.free(members);
    for (outs, 0..) |*out, k| {
        const c: u32 = if (only) |o| o else @intCast(k);
        for (mol.stereo_groups.items) |g| {
            var count: usize = 0;
            for (g.atoms) |a| {
                if (of[a] != c) continue;
                members[count] = atom_map[a];
                count += 1;
            }
            if (count > 0) try out.addStereoGroup(g.kind, g.id, members[0..count]);
        }
    }
}

/// The atoms marked in `keep`, with the bonds between them, as a molecule
/// owned by `allocator`. `keep` must take whole components, so that the
/// atoms' bond lists, and with them the chirality tags, stay as they are.
fn keepComponents(allocator: Allocator, mol: *const Mol, keep: []const bool) Allocator.Error!Mol {
    const of = try allocator.alloc(u32, mol.numAtoms());
    defer allocator.free(of);
    for (of, keep) |*c, k| c.* = if (k) 0 else 1;
    return copyComponent(allocator, mol, of, 0);
}

/// Removes the bonds marked in `remove` from `mol`, keeping every atom in
/// its place and the remaining bonds of each atom in their order.
///
/// A chirality tag of an atom that loses a bond is adjusted so that the
/// geometry stays: the place of the lost neighbour is taken by the lone
/// pair at the end of the neighbour list. A cis/trans mark that refers to a
/// lost neighbour moves to the other neighbour on that side, or goes if
/// there is none. (RDKit's `removeBond` keeps the tag as it is, relative
/// to the shortened list, and clears such a mark.)
fn removeBonds(allocator: Allocator, mol: *Mol, remove: []const bool) Allocator.Error!void {
    const n = mol.numAtoms();
    for (mol.atoms.items, 0..) |*a, i| {
        if (a.chiral_tag == .none) continue;
        const bonds = mol.bondsOf(@intCast(i));
        var positions: usize = bonds.len + @intFromBool(a.totalHs() > 0);
        var k = bonds.len;
        while (k > 0) {
            k -= 1;
            if (!remove[bonds[k]]) continue;
            if ((positions - 1 - k) % 2 == 1) a.chiral_tag = a.chiral_tag.flipped();
            positions -= 1;
        }
    }
    for (mol.bonds.items, 0..) |*b, bi| {
        if (b.stereo == .none or remove[bi]) continue;
        for ([2]AtomIdx{ b.begin, b.end }, 0..) |end, k| {
            const ref = b.stereo_atoms[k];
            const ref_bond = mol.bondBetween(end, ref) orelse continue;
            if (!remove[ref_bond]) continue;
            var other: ?AtomIdx = null;
            for (mol.bondsOf(end)) |obi| {
                if (obi == bi or remove[obi]) continue;
                other = mol.neighbor(end, obi);
            }
            if (other) |o| {
                b.stereo_atoms[k] = o;
                b.stereo = if (b.stereo == .cis) .trans else .cis;
            } else {
                b.stereo = .none;
                b.stereo_atoms = .{ 0, 0 };
                break;
            }
        }
    }

    var out = Mol.init(allocator);
    errdefer out.deinit();
    for (mol.atoms.items) |a| _ = try out.addAtom(a);
    const bond_map = try allocator.alloc(BondIdx, mol.numBonds());
    defer allocator.free(bond_map);
    for (mol.bonds.items, 0..) |b, bi| {
        if (remove[bi]) continue;
        const nb = try out.addBond(b.begin, b.end, b.order);
        out.bonds.items[nb] = b;
        bond_map[bi] = nb;
    }
    for (0..n) |i| {
        var k: usize = 0;
        for (mol.bondsOf(@intCast(i))) |old| {
            if (remove[old]) continue;
            out.adjacency.items[i].items[k] = bond_map[old];
            k += 1;
        }
    }
    if (mol.coords) |c| {
        out.coords = try allocator.dupe(mol_mod.Coord, c);
        out.coords_3d = mol.coords_3d;
    }
    // An atropisomer end that loses its reference turns to the other
    // substituent.
    atrop.carryMarks(mol, &out, null, &.{});
    nontetrahedral.carryMarks(mol, &out, null, &.{});
    std.mem.swap(std.ArrayList(mol_mod.StereoGroup), &out.stereo_groups, &mol.stereo_groups);
    std.mem.swap(std.ArrayList(Mol.AtomLabel), &out.atom_labels, &mol.atom_labels);
    mol.deinit();
    mol.* = out;
}

fn copyComponent(allocator: Allocator, mol: *const Mol, of: []const u32, c: u32) Allocator.Error!Mol {
    var out = [1]Mol{Mol.init(allocator)};
    errdefer out[0].deinit();
    try copyComponents(allocator, mol, of, &out, c);
    return out[0];
}

/// Splits a molecule into its connected components, each a molecule owned
/// by `allocator`, in the order of their lowest atom (RDKit:
/// `Chem.GetMolFrags(mol, asMols=True)`). Stereo, isotopes, charges, atom
/// maps and coordinates are kept. Free the result with `freeFragments`.
pub fn fragments(allocator: Allocator, mol: *const Mol) Allocator.Error![]Mol {
    var comps = try Components.find(allocator, mol);
    defer comps.deinit();
    const outs = try allocator.alloc(Mol, comps.count);
    for (outs) |*o| o.* = Mol.init(allocator);
    errdefer freeFragments(allocator, outs);
    try copyComponents(allocator, mol, comps.of, outs, null);
    return outs;
}

pub fn freeFragments(allocator: Allocator, frags: []Mol) void {
    for (frags) |*f| f.deinit();
    allocator.free(frags);
}

/// Options of RDKit's `LargestFragmentChooser`, with its defaults.
pub const LargestFragmentOptions = struct {
    /// A fragment with a carbon atom beats any fragment without one.
    prefer_organic: bool = false,
    /// Compare the number of atoms before the weight
    /// (`largestFragmentChooserUseAtomCount`).
    use_atom_count: bool = true,
    /// Leave hydrogen counts out of the number of atoms and of the weight
    /// (`largestFragmentChooserCountHeavyAtomsOnly`). Off by default, as in
    /// RDKit: `[Cl-]` and `[NH4+]` then differ by four atoms.
    heavy_atoms_only: bool = false,
};

/// The largest fragment of a molecule, as a molecule owned by `allocator`
/// (RDKit: `LargestFragmentChooser.choose`).
///
/// Fragments are compared by, in this order: having a carbon atom (with
/// `prefer_organic`), the number of atoms (hydrogens included unless
/// `heavy_atoms_only`), and a weight that is not the molecular weight but
/// RDKit's stand-in for it: 100 per unit of atomic number, plus the isotope
/// label, minus a tenth of the formal charge, plus the hydrogen count. If
/// that leaves a tie, the fragment whose canonical SMILES sorts first wins.
///
/// Deliberate differences from RDKit: the weight is summed exactly (RDKit
/// adds doubles, so two fragments of the same composition can differ in the
/// last bit depending on atom order), and the SMILES compared are zchem's.
pub fn largestFragment(allocator: Allocator, mol: *const Mol, options: LargestFragmentOptions) Allocator.Error!Mol {
    var comps = try Components.find(allocator, mol);
    defer comps.deinit();
    if (comps.count <= 1) return mol.clone(allocator);

    const Stats = struct { organic: bool = false, atoms: u32 = 0, weight_tenths: i64 = 0 };
    const stats = try allocator.alloc(Stats, comps.count);
    defer allocator.free(stats);
    @memset(stats, .{});
    for (mol.atoms.items, comps.of) |a, c| {
        const s = &stats[c];
        const hs: u32 = if (options.heavy_atoms_only) 0 else a.totalHs();
        s.organic = s.organic or a.atomic_num == 6;
        s.atoms += 1 + hs;
        s.weight_tenths += 1000 * @as(i64, a.atomic_num) + 10 * @as(i64, a.isotope) - a.formal_charge + 10 * @as(i64, hs);
    }

    var best: u32 = 0;
    var best_smiles: ?[]u8 = null;
    defer if (best_smiles) |s| allocator.free(s);
    for (stats[1..], 1..) |s, i| {
        const b = stats[best];
        if (options.prefer_organic and s.organic != b.organic) {
            if (!s.organic) continue;
        } else {
            if (options.use_atom_count and s.atoms != b.atoms) {
                if (s.atoms < b.atoms) continue;
            } else if (s.weight_tenths != b.weight_tenths) {
                if (s.weight_tenths < b.weight_tenths) continue;
            } else {
                // Equal SMILES are the same fragment twice, and either will do.
                if (best_smiles == null) best_smiles = try componentSmiles(allocator, mol, comps.of, best);
                const smiles = try componentSmiles(allocator, mol, comps.of, @intCast(i));
                if (std.mem.order(u8, smiles, best_smiles.?) != .lt) {
                    allocator.free(smiles);
                    continue;
                }
                allocator.free(best_smiles.?);
                best_smiles = smiles;
                best = @intCast(i);
                continue;
            }
        }
        best = @intCast(i);
        if (best_smiles) |old| allocator.free(old);
        best_smiles = null;
    }
    return copyComponent(allocator, mol, comps.of, best);
}

fn componentSmiles(allocator: Allocator, mol: *const Mol, of: []const u32, c: u32) Allocator.Error![]u8 {
    var frag = try copyComponent(allocator, mol, of, c);
    defer frag.deinit();
    return smiles_writer.write(allocator, &frag, .{});
}

// ---------------------------------------------------------------------------
// Charges

/// Brings a molecule whose charges, hydrogen counts, isotopes or atom maps
/// were edited back to what a reader would have produced: the tail of the
/// pipeline every reader ends in.
fn reperceive(allocator: Allocator, mol: *Mol) Error!void {
    try hydrogens.removeHs(mol);
    try sanitize_mod.sanitize(allocator, mol, null);
    try stereo.cleanup(allocator, mol);
    // A hydrogen kept to carry a cis/trans mark that clean-up then removed.
    try hydrogens.removeHs(mol);
}

pub const UnchargeOptions = struct {
    /// Where only some of the charged sites are neutralized, choose them by
    /// canonical rank, so that the result does not depend on the atom order
    /// (`canonicalOrder`). That is the case for anions when some have to
    /// stay to balance positive charges that cannot be removed, and for
    /// cations when fewer protons have to go than there are sites. RDKit
    /// only ranks the anions: its result for `[NH3+]CCC[NH2+]C.F[B-](F)(F)F`
    /// depends on which nitrogen is written first.
    canonical_order: bool = true,
    /// Neutralize every site that can be, even if that leaves a net charge:
    /// the carboxylate of a betaine is protonated although its quaternary
    /// nitrogen stays charged (`force`).
    force: bool = false,
    /// Only add and remove protons. Without it carbocations and cations of
    /// the elements left of carbon are neutralized by adding a hydride, and
    /// anions of those elements by removing one: `[BH4-]` becomes `B`
    /// (`protonationOnly`).
    protonation_only: bool = false,
};

/// Neutralizes charges by adding and removing hydrogens: RDKit's
/// `rdMolStandardize.Uncharger`, with the compiled patterns it needs.
/// Create one and use it for any number of molecules.
///
/// The rules, which are RDKit's:
///
/// - Positive atoms with a hydrogen lose it (`[NH3+]` to `N`), unless they
///   sit next to exactly one negative atom (an N-oxide drawn `[NH+][O-]`).
///   Positive atoms without one (quaternary nitrogen, metal ions) cannot be
///   neutralized.
/// - Negative atoms gain a hydrogen, unless they sit next to a positive
///   atom (nitro groups, N-oxides, ylides). Only charges of -1 are touched:
///   oxide and sulfide ions stay as they are.
/// - Oxygens and sulfurs of acid anions are handled as acids even next to a
///   positive atom, leaving one per positive charge of that atom alone:
///   nitrate `[O-][N+](=O)[O-]` becomes `O[N+](=O)[O-]`.
/// - Unless `force` is set, as many negative charges are left as there are
///   positive charges that cannot be removed, so a zwitterion with a
///   quaternary nitrogen stays one, and positive charges are only removed
///   while the molecule has a net positive charge.
///
/// One consequence of how RDKit counts is kept: when the positive charge
/// that cannot be removed *exceeds* the number of anionic sites
/// (`[Fe+3].CC(=O)[O-]`), every anion is neutralized instead of none.
pub const Uncharger = struct {
    queries: [patterns.len]Query,

    const pos_h = 0;
    const pos_noh = 1;
    const neg = 2;
    const neg_acid = 3;
    const patterns = [_][]const u8{
        "[+,+2,+3,+4;!h0;!$(*~[-]),$(*(~[-])~[-])]",
        "[+,+2,+3,+4;h0;!$(*~[-])]",
        "[-!$(*~[+,+2,+3,+4])]",
        // Carboxylate, carbonate, sulfi(a)te and their thio analogues;
        // phosphi(a)te and nitrate; hali(a)te and perhalate; tetrazole.
        "[$([O,S;-][C,S;+0]=[O,S])," ++
            "$([O,S;-][N,P;+](=[O,S])[O,S;-])," ++
            "$([O-][Cl,Br,I;+,+2,+3][O-])," ++
            "$([n-]1nnnc1),$([n-]1ncnn1)]",
    };

    pub fn init(allocator: Allocator) Allocator.Error!Uncharger {
        var self: Uncharger = undefined;
        var done: usize = 0;
        errdefer for (self.queries[0..done]) |*q| q.deinit();
        inline for (patterns, 0..) |pattern, i| {
            self.queries[i] = smarts.parse(allocator, pattern, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidSmarts => unreachable,
            };
            done = i + 1;
        }
        return self;
    }

    pub fn deinit(self: *Uncharger) void {
        for (&self.queries) |*q| q.deinit();
        self.* = undefined;
    }

    /// The neutralized form of the sanitized molecule `mol`, owned by
    /// `allocator`.
    pub fn uncharge(self: *const Uncharger, allocator: Allocator, mol: *const Mol, options: UnchargeOptions) Error!Mol {
        var out = try mol.clone(allocator);
        errdefer out.deinit();
        _ = try self.unchargeInPlace(allocator, &out, options);
        return out;
    }

    /// `uncharge` on the molecule itself; returns whether anything changed.
    /// After an error the molecule is half edited and only good for
    /// `deinit`.
    pub fn unchargeInPlace(self: *const Uncharger, allocator: Allocator, mol: *Mol, options: UnchargeOptions) Error!bool {
        var charged = false;
        for (mol.atoms.items) |a| charged = charged or a.formal_charge != 0;
        if (!charged) return false;

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const scratch = arena.allocator();
        const n = mol.numAtoms();

        // Which atoms each pattern accepts, in atom order: all four are
        // single-atom patterns, so this is the list of their matches.
        var sites: [patterns.len][]AtomIdx = undefined;
        {
            var target = try substructure.Target.init(scratch, mol);
            for (&self.queries, &sites) |*q, *list| {
                var atom_test = try substructure.AtomTest.init(scratch, &target, q);
                var found: std.ArrayList(AtomIdx) = .empty;
                for (mol.atoms.items, 0..) |a, i| {
                    if (a.formal_charge == 0) continue;
                    if (try atom_test.matches(@intCast(i))) try found.append(scratch, @intCast(i));
                }
                list.* = found.items;
            }
        }

        // Hydrogen counts as they change; written back at the end.
        const hs = try scratch.alloc(i32, n);
        for (mol.atoms.items, hs) |a, *h| h.* = a.totalHs();
        const atoms = mol.atoms.items;

        // Positive charge that cannot be removed.
        var fixed_positive: i64 = 0;
        for (sites[pos_noh]) |i| fixed_positive += atoms[i].formal_charge;
        for (sites[pos_h]) |i| {
            if (hDeltaRemovingPos(mol, i, hs[i], options.protonation_only) == 0) fixed_positive += atoms[i].formal_charge;
        }

        // Where not every site is neutralized, which ones are must not
        // depend on the atom order: anions when some have to stay to
        // balance the positive charge that stays, cations when the molecule
        // turns neutral before all of them are done. (RDKit ranks only the
        // anions and takes the cations in atom order.)
        const anions_chosen = fixed_positive > 0 and (sites[neg].len > 0 or sites[neg_acid].len > 0);
        const cations_chosen = !options.force and sites[pos_h].len > 1;
        if (options.canonical_order and (anions_chosen or cations_chosen)) {
            const rank = try canon.rankAtoms(scratch, mol, try mol.ringInfo(), .{});
            const byRank = struct {
                fn lessThan(r: []const u32, a: AtomIdx, b: AtomIdx) bool {
                    return r[a] < r[b];
                }
            }.lessThan;
            for ([_]usize{ neg, neg_acid, pos_h }) |k| std.mem.sort(AtomIdx, sites[k], @as([]const u32, rank), byRank);
        }

        // The negative sites in the order they are neutralized: first those
        // that are not acids, then the acids.
        var neg_sites: std.ArrayList(AtomIdx) = .empty;
        try neg_sites.ensureTotalCapacity(scratch, sites[neg].len + sites[neg_acid].len);
        const is_acid = try scratch.alloc(bool, n);
        @memset(is_acid, false);
        for (sites[neg_acid]) |i| is_acid[i] = true;
        for (sites[neg]) |i| {
            if (!is_acid[i]) neg_sites.appendAssumeCapacity(i);
        }
        // An acid anion next to a positive atom balances it within the
        // group: one per positive charge is left alone (once for nitrate).
        const balanced = try scratch.alloc(i32, n);
        @memset(balanced, 0);
        for (sites[neg_acid]) |i| {
            var skip = false;
            for (mol.bondsOf(i)) |bi| {
                const nbr = mol.neighbor(i, bi);
                const nbr_charge = atoms[nbr].formal_charge;
                if (nbr_charge <= 0) continue;
                if (balanced[nbr] < nbr_charge) {
                    balanced[nbr] += 1;
                    skip = true;
                }
                break;
            }
            if (!skip) neg_sites.appendAssumeCapacity(i);
        }

        var changed = false;

        // Negative charges beyond those needed to balance the positive
        // charge that stays. (A negative count runs through all of them;
        // see the type's comment.)
        var surplus: i64 = @intCast(neg_sites.items.len);
        if (!options.force) surplus -= fixed_positive;
        if (surplus != 0) {
            for (neg_sites.items) |i| {
                const delta = hDeltaRemovingNeg(mol, i, hs[i], options.protonation_only);
                if (delta == 0) continue;
                hs[i] += delta;
                atoms[i].formal_charge += 1;
                changed = true;
                surplus -= 1;
                if (surplus == 0) break;
            }
        }

        var net_charge: i64 = 0;
        for (atoms) |a| net_charge += a.formal_charge;

        // Positive charges, while a net charge remains.
        if (net_charge > 0 or options.force) {
            for (sites[pos_h]) |i| {
                while (atoms[i].formal_charge > 0 and (net_charge > 0 or options.force)) {
                    const delta = hDeltaRemovingPos(mol, i, hs[i], options.protonation_only);
                    if (delta == 0) break;
                    hs[i] += delta;
                    atoms[i].formal_charge -= 1;
                    changed = true;
                    net_charge -= 1;
                }
                if (net_charge == 0 and !options.force) break;
            }
        }
        if (!changed) return false;

        for (atoms, hs, 0..) |*a, h, i| {
            if (h != a.totalHs()) setHydrogens(mol, @intCast(i), @intCast(h));
        }
        try reperceive(allocator, mol);
        return true;
    }
};

/// Hydrogens to add to a negative atom to remove one charge, 0 if that is
/// not possible. Elements left of carbon give up a hydride instead.
fn hDeltaRemovingNeg(mol: *Mol, idx: AtomIdx, hs: i32, protonation_only: bool) i32 {
    const early = element.isEarly(mol.atoms.items[idx].atomic_num);
    if (early and (hs == 0 or protonation_only)) return 0;
    const delta: i32 = if (early) -1 else 1;
    return if (validAfter(mol, idx, 1, hs + delta)) delta else 0;
}

/// The same for a positive atom. Carbon is treated like the elements left
/// of it (RDKit issue 2792): a carbocation takes up a hydride.
fn hDeltaRemovingPos(mol: *Mol, idx: AtomIdx, hs: i32, protonation_only: bool) i32 {
    const atomic_num = mol.atoms.items[idx].atomic_num;
    const carbon_or_early = atomic_num == 6 or element.isEarly(atomic_num);
    if (carbon_or_early and protonation_only) return 0;
    if (!carbon_or_early and hs == 0) return 0;
    const delta: i32 = if (carbon_or_early) 1 else -1;
    return if (validAfter(mol, idx, -1, hs + delta)) delta else 0;
}

/// Whether the atom would still have an allowed valence with its charge
/// changed by `charge_delta` and `hs` hydrogens.
///
/// RDKit does not ask: it turns hexafluorophosphate `F[P-](F)(F)(F)(F)F`
/// into `F[PH](F)(F)(F)(F)F` and a pentacoordinate silicate into a
/// five-valent silane, molecules it then cannot read back. Here such a
/// site counts as one that cannot be neutralized.
fn validAfter(mol: *Mol, idx: AtomIdx, charge_delta: i8, hs: i32) bool {
    const a = &mol.atoms.items[idx];
    const saved = a.*;
    defer a.* = saved;
    a.formal_charge += charge_delta;
    a.explicit_hs = std.math.cast(u8, hs) orelse return false;
    a.no_implicit = true;
    const ev = valence.calcExplicit(mol, idx, true) catch return false;
    _ = valence.calcImplicit(mol, idx, ev, true) catch return false;
    return true;
}

/// Gives an atom `hs` hydrogens: implied by its valence where that comes
/// out right, as an ordinary atom written without brackets would have them,
/// and as an explicit count otherwise.
fn setHydrogens(mol: *Mol, idx: AtomIdx, hs: u8) void {
    const a = &mol.atoms.items[idx];
    a.explicit_hs = 0;
    a.no_implicit = false;
    if (a.radical_electrons == 0) {
        if (valence.updateAtom(mol, idx, false)) |_| {
            if (a.implicit_hs == hs) return;
        } else |_| {}
    }
    a.explicit_hs = hs;
    a.no_implicit = true;
}

// ---------------------------------------------------------------------------
// Parents

pub const ParentOptions = struct {
    /// See `LargestFragmentOptions.prefer_organic` (RDKit:
    /// `CleanupParameters.preferOrganic`).
    prefer_organic: bool = false,
    /// See `UnchargeOptions.canonical_order` (RDKit:
    /// `CleanupParameters.doCanonical`).
    canonical_order: bool = true,
};

/// The fragment parent: the largest fragment. RDKit:
/// `rdMolStandardize.FragmentParent(mol, skipStandardize=True)`; without
/// `skipStandardize` RDKit runs its `cleanup` first: `Standardizer.parent`.
pub fn fragmentParent(allocator: Allocator, mol: *const Mol, options: ParentOptions) Allocator.Error!Mol {
    return largestFragment(allocator, mol, .{ .prefer_organic = options.prefer_organic });
}

/// The charge parent: the largest fragment, neutralized.
///
/// RDKit's `ChargeParent(mol, skipStandardize=True)` is the same two steps
/// followed by `cleanup` (`RemoveHs`, `MetalDisconnector`, `Normalizer`,
/// `Reionizer`, `AssignStereochemistry`). Of that only the hydrogen removal
/// and the stereo clean-up are done here, as part of every `uncharge`. The
/// exact RDKit equivalent is therefore
/// `Uncharger().uncharge(LargestFragmentChooser().choose(mol))`; RDKit's
/// parent itself is `Standardizer.parent(.charge, true)`.
pub fn chargeParent(uncharger: *const Uncharger, allocator: Allocator, mol: *const Mol, options: ParentOptions) Error!Mol {
    var parent = try fragmentParent(allocator, mol, options);
    errdefer parent.deinit();
    _ = try uncharger.unchargeInPlace(allocator, &parent, .{ .canonical_order = options.canonical_order });
    return parent;
}

// ---------------------------------------------------------------------------
// Helpers

/// Removes all stereo: chirality tags and cis/trans marks (RDKit:
/// `Chem.RemoveStereochemistry`, the step of `StereoParent`). A hydrogen
/// atom that was only kept to say which side of a double bond it is on is
/// folded into its neighbour. Enhanced stereo groups go too.
pub fn removeStereo(mol: *Mol) Allocator.Error!void {
    mol.clearStereoGroups();
    for (mol.atoms.items) |*a| {
        a.chiral_tag = .none;
        a.nontet = .none;
    }
    for (mol.bonds.items) |*b| {
        b.stereo = .none;
        b.stereo_atoms = .{ 0, 0 };
        b.dir = .none;
        b.atrop = .none;
    }
    try hydrogens.removeHs(mol);
}

/// Removes all isotope labels (RDKit: `atom.SetIsotope(0)` on every atom,
/// the step of `IsotopeParent`). Deuterium and tritium atoms become
/// ordinary hydrogens and are folded into their neighbours, and stereo that
/// only the labels made real goes.
pub fn removeIsotopes(allocator: Allocator, mol: *Mol) Error!void {
    var changed = false;
    for (mol.atoms.items) |*a| {
        changed = changed or a.isotope != 0;
        a.isotope = 0;
    }
    if (changed) try reperceive(allocator, mol);
}

/// Removes all atom-map numbers (RDKit: `atom.SetAtomMapNum(0)` on every
/// atom). Mapped hydrogen atoms are folded into their neighbours, and
/// stereo that only the map numbers made real goes.
pub fn clearAtomMaps(allocator: Allocator, mol: *Mol) Error!void {
    var changed = false;
    for (mol.atoms.items) |*a| {
        changed = changed or a.atom_map != 0;
        a.atom_map = 0;
    }
    if (changed) try reperceive(allocator, mol);
}

// ---------------------------------------------------------------------------
// Normalizer

/// A named single-reactant reaction SMARTS.
pub const Transform = struct {
    name: []const u8,
    smarts: []const u8,
};

/// RDKit's default normalization transforms
/// (`MolStandardize/TransformCatalog/normalizations.in`), in its order.
pub const default_normalizations = [_]Transform{
    .{ .name = "Nitro to N+(O-)=O", .smarts = "[N,P,As,Sb;X3:1](=[O,S,Se,Te:2])=[O,S,Se,Te:3]>>[*+1:1]([*-1:2])=[*:3]" },
    .{ .name = "Sulfone to S(=O)(=O)", .smarts = "[S+2:1]([O-:2])([O-:3])>>[S+0:1](=[O-0:2])(=[O-0:3])" },
    .{ .name = "Pyridine oxide to n+O-", .smarts = "[nH0+0:1]=[OH0+0:2]>>[n+:1][O-:2]" },
    .{ .name = "Azide to N=N+=N-", .smarts = "[*:1][N:2]=[N:3]#[N:4]>>[*:1][N:2]=[N+:3]=[N-:4]" },
    .{ .name = "Diazo/azo to =N+=N-", .smarts = "[*:1]=[N:2]#[N:3]>>[*:1]=[N+:2]=[N-:3]" },
    .{ .name = "Sulfoxide to -S+(O-)-", .smarts = "[!O:1][S+0;X3:2](=[O:3])[!O:4]>>[*:1][S+1:2]([O-:3])[*:4]" },
    .{ .name = "Phosphate to P(O-)=O", .smarts = "[O,S,Se,Te;-1:1][P+;D4:2][O,S,Se,Te;-1:3]>>[*+0:1]=[P+0;D5:2][*-1:3]" },
    .{ .name = "C/S+N to C/S=N+", .smarts = "[C,S&!$([S+]-[O-]);X3+1:1]([NX3:2])[NX3!H0:3]>>[*+0:1]([N:2])=[N+:3]" },
    .{ .name = "P+N to P=N+", .smarts = "[P;X4+1:1]([NX3:2])[NX3!H0:3]>>[*+0:1]([N:2])=[N+:3]" },
    .{ .name = "Normalize hydrazine-diazonium", .smarts = "[CX4:1][NX3H:2]-[NX3H:3][CX4:4][NX2+:5]#[NX1:6]>>[CX4:1][NH0:2]=[NH+:3][C:4][N+0:5]=[NH:6]" },
    .{ .name = "Recombine 1,3-separated charges", .smarts = "[N,P,As,Sb,O,S,Se,Te;-1:1]-[A+0:2]=[N,P,As,Sb,O,S,Se,Te;+1:3]>>[*-0:1]=[*:2]-[*+0:3]" },
    .{ .name = "Recombine 1,3-separated charges", .smarts = "[n,o,p,s;-1:1]:[a:2]=[N,O,P,S;+1:3]>>[*-0:1]:[*:2]-[*+0:3]" },
    .{ .name = "Recombine 1,3-separated charges", .smarts = "[N,O,P,S;-1:1]-[a+0:2]:[n,o,p,s;+1:3]>>[*-0:1]=[*:2]:[*+0:3]" },
    .{ .name = "Recombine 1,5-separated charges", .smarts = "[N,P,As,Sb,O,S,Se,Te;-1:1]-[A+0:2]=[A:3]-[A:4]=[N,P,As,Sb,O,S,Se,Te;+1:5]>>[*-0:1]=[*:2]-[*:3]=[*:4]-[*+0:5]" },
    .{ .name = "Recombine 1,5-separated charges", .smarts = "[n,o,p,s;-1:1]:[a:2]:[a:3]:[c:4]=[N,O,P,S;+1:5]>>[*-0:1]:[*:2]:[*:3]:[c:4]-[*+0:5]" },
    .{ .name = "Recombine 1,5-separated charges", .smarts = "[N,O,P,S;-1:1]-[c:2]:[a:3]:[a:4]:[n,o,p,s;+1:5]>>[*-0:1]=[c:2]:[*:3]:[*:4]:[*+0:5]" },
    .{ .name = "Normalize 1,3 conjugated cation", .smarts = "[N,O!$(*N);+0!H0:1]-[A:2]=[N!$(*~[N,O,P,S;-1]),O;+1H0:3]>>[*+1:1]=[*:2]-[*+0:3]" },
    .{ .name = "Normalize 1,3 conjugated cation", .smarts = "[n;+0!H0:1]:[c:2]=[N!$(*~[N,O,P,S;-1]),O;+1H0:3]>>[*+1:1]:[*:2]-[*+0:3]" },
    .{ .name = "Normalize 1,5 conjugated cation", .smarts = "[N,O!$(*N);+0!H0:1]-[A:2]=[A:3]-[A:4]=[N!$(*~[N,O,P,S;-1]),O;+1H0:5]>>[*+1:1]=[*:2]-[*:3]=[*:4]-[*+0:5]" },
    .{ .name = "Normalize 1,5 conjugated cation", .smarts = "[n;+0!H0:1]:[a:2]:[a:3]:[c:4]=[N!$(*~[N,O,P,S;-1]),O;+1H0:5]>>[n+1:1]:[*:2]:[*:3]:[*:4]-[*+0:5]" },
    .{ .name = "Charge normalization", .smarts = "[F,Cl,Br,I,At;-1:1]=[O:2]>>[*-0:1][O-:2]" },
    .{ .name = "Charge recombination", .smarts = "[N,P,As,Sb;-1:1]=[C+;v3:2]>>[*+0:1]#[C+0:2]" },
};

/// Rewrites functional groups into a preferred form by applying reaction
/// transforms until none changes the molecule: RDKit's
/// `rdMolStandardize.Normalizer`, with its default transforms unless others
/// are given. Nitro groups and sulfoxides get their charge-separated form,
/// 1,3- and 1,5-separated charges are recombined, conjugated cations are
/// moved to the preferred atom, and so on; see `default_normalizations`.
///
/// The procedure is RDKit's (`Normalizer::normalize`). Each fragment is
/// handled on its own. The transforms are tried in order; the first one
/// that changes the fragment into something not seen before is taken, and
/// the list is started over, at most `max_restarts` times. Applying one
/// transform means running it as a reaction, taking a product and running
/// it again on that, up to 20 times or until it no longer matches. Where a
/// transform fits at several places with different products, the product
/// whose canonical SMILES sorts first is taken. That is zchem's canonical
/// SMILES here and RDKit's there, so the two can settle on different
/// products when the places compete for the same atoms; the choice does not
/// depend on the atom order in either. Products that cannot be kekulized
/// are passed over.
pub const Normalizer = struct {
    allocator: Allocator,
    transforms: []reaction.Reaction,
    /// RDKit: `maxRestarts`.
    max_restarts: u32 = 200,

    pub const InitError = error{
        /// A transform is not a valid reaction SMARTS with one reactant
        /// template and at least one product template.
        InvalidTransform,
    } || Allocator.Error;

    /// A normalizer with RDKit's default transforms.
    pub fn init(allocator: Allocator) Allocator.Error!Normalizer {
        return initWith(allocator, &default_normalizations, null) catch |err| switch (err) {
            error.InvalidTransform => unreachable,
            error.OutOfMemory => error.OutOfMemory,
        };
    }

    /// A normalizer with the given transforms. When one is rejected,
    /// `failed` receives its index.
    pub fn initWith(allocator: Allocator, transforms: []const Transform, failed: ?*usize) InitError!Normalizer {
        var list: std.ArrayList(reaction.Reaction) = .empty;
        errdefer {
            for (list.items) |*r| r.deinit();
            list.deinit(allocator);
        }
        try list.ensureTotalCapacityPrecise(allocator, transforms.len);
        for (transforms, 0..) |t, i| {
            if (failed) |f| f.* = i;
            var rxn = reaction.Reaction.parse(allocator, t.smarts, null) catch |err| switch (err) {
                error.InvalidReaction => return error.InvalidTransform,
                error.OutOfMemory => return error.OutOfMemory,
            };
            if (rxn.numReactants() != 1 or rxn.numProducts() == 0 or rxn.validation.errors > 0) {
                rxn.deinit();
                return error.InvalidTransform;
            }
            list.appendAssumeCapacity(rxn);
        }
        return .{ .allocator = allocator, .transforms = try list.toOwnedSlice(allocator) };
    }

    pub fn deinit(self: *Normalizer) void {
        for (self.transforms) |*r| r.deinit();
        self.allocator.free(self.transforms);
        self.* = undefined;
    }

    /// The normalized form of a sanitized molecule, owned by `allocator`.
    /// A molecule no transform applies to comes back as a copy.
    pub fn normalize(self: *const Normalizer, allocator: Allocator, mol: *const Mol) Error!Mol {
        if (mol.numAtoms() == 0) return mol.clone(allocator);
        const frags = try fragments(allocator, mol);
        defer freeFragments(allocator, frags);
        var changed = false;
        for (frags) |*frag| changed = (try self.normalizeFragment(allocator, frag)) or changed;
        if (!changed) return mol.clone(allocator);

        var out = Mol.init(allocator);
        errdefer out.deinit();
        for (frags) |*frag| try appendMol(&out, frag);
        try reperceive(allocator, &out);
        return out;
    }

    /// RDKit: `Normalizer::normalizeFragment`. Replaces `frag`, which must
    /// be owned by `allocator`, when a transform applies.
    fn normalizeFragment(self: *const Normalizer, allocator: Allocator, frag: *Mol) Error!bool {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        var changed = false;
        for (0..self.max_restarts) |_| {
            const next = (try self.firstNewProduct(allocator, frag, arena.allocator(), &seen)) orelse break;
            frag.deinit();
            frag.* = next;
            changed = true;
        }
        return changed;
    }

    /// The result of the first transform that turns `frag` into something
    /// not in `seen`, which it is then added to.
    fn firstNewProduct(self: *const Normalizer, allocator: Allocator, frag: *Mol, seen_allocator: Allocator, seen: *std.StringHashMapUnmanaged(void)) Error!?Mol {
        var target = try substructure.Target.init(allocator, frag);
        defer target.deinit();
        for (self.transforms) |*rxn| {
            if (!try target.hasMatch(&rxn.reactants[0], .{})) continue;
            var result = (try applyTransform(allocator, rxn, frag)) orelse continue;
            defer allocator.free(result.smiles);
            errdefer result.mol.deinit();
            if (seen.contains(result.smiles)) {
                result.mol.deinit();
                continue;
            }
            try seen.put(seen_allocator, try seen_allocator.dupe(u8, result.smiles), {});
            return result.mol;
        }
        return null;
    }

    const Applied = struct { smiles: []u8, mol: Mol };

    /// RDKit: `Normalizer::applyTransform`: the transform applied until it
    /// no longer matches, or null when it gives no usable product.
    fn applyTransform(allocator: Allocator, rxn: *const reaction.Reaction, mol: *Mol) Error!?Applied {
        var current: ?Applied = null;
        errdefer if (current) |*c| {
            allocator.free(c.smiles);
            c.mol.deinit();
        };
        for (0..20) |_| {
            const input: *Mol = if (current) |*c| &c.mol else mol;
            const next = (try bestProduct(allocator, rxn, input)) orelse break;
            if (current) |*c| {
                allocator.free(c.smiles);
                c.mol.deinit();
            }
            current = next;
        }
        return current;
    }

    /// One application of a transform: of the products it gives, one per
    /// place it fits, the one whose canonical SMILES sorts first. Null when
    /// it does not fit or no product can be kekulized.
    fn bestProduct(allocator: Allocator, rxn: *const reaction.Reaction, input: *Mol) Error!?Applied {
        var sets = rxn.runReactants(allocator, &.{input}, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidReaction, error.ReactantCountMismatch => unreachable,
        };
        defer sets.deinit();
        var best: ?Applied = null;
        errdefer if (best) |*b| {
            allocator.free(b.smiles);
            b.mol.deinit();
        };
        for (0..sets.len()) |i| {
            const product = &sets.get(i)[0];
            // Valences that are too high pass; what cannot be kekulized
            // does not.
            sanitize_mod.sanitizeWith(allocator, product, .{ .clean_up = false, .check_valence = false }, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => continue,
            };
            try stereo.cleanup(allocator, product);
            const smiles = try smiles_writer.write(allocator, product, .{});
            if (best) |*b| {
                if (!std.mem.lessThan(u8, smiles, b.smiles)) {
                    allocator.free(smiles);
                    continue;
                }
                allocator.free(b.smiles);
                b.mol.deinit();
                best = null;
            }
            errdefer allocator.free(smiles);
            best = .{ .smiles = smiles, .mol = try product.clone(allocator) };
        }
        return best;
    }

    /// The normalization step of RDKit's `cleanup`
    /// (`Normalizer::normalizeInPlace`), on the molecule itself; returns
    /// whether anything changed.
    ///
    /// It differs from `normalize` in its procedure: the first transform
    /// that fits is applied at one place only, and the list is started
    /// over, at most `max_restarts` times, without remembering what was
    /// seen. Of several places the one whose product's canonical SMILES
    /// sorts first is taken (RDKit takes its first match, which depends on
    /// the atom order). A transform none of whose products can be
    /// kekulized is passed over; RDKit applies it and keeps a molecule it
    /// cannot sanitize. Fragments are handled one by one, which changes
    /// nothing since every transform is a connected template.
    pub fn normalizeInPlace(self: *const Normalizer, allocator: Allocator, mol: *Mol) Error!bool {
        if (mol.numAtoms() == 0) return false;
        const frags = try fragments(allocator, mol);
        defer freeFragments(allocator, frags);
        var changed = false;
        for (frags) |*frag| {
            for (0..self.max_restarts) |_| {
                const next = (try self.firstApplied(allocator, frag)) orelse break;
                frag.deinit();
                frag.* = next;
                changed = true;
            }
        }
        if (!changed) return false;
        var out = Mol.init(allocator);
        errdefer out.deinit();
        for (frags) |*frag| try appendMol(&out, frag);
        try reperceive(allocator, &out);
        mol.deinit();
        mol.* = out;
        return true;
    }

    fn firstApplied(self: *const Normalizer, allocator: Allocator, frag: *Mol) Error!?Mol {
        var target = try substructure.Target.init(allocator, frag);
        defer target.deinit();
        for (self.transforms) |*rxn| {
            if (!try target.hasMatch(&rxn.reactants[0], .{})) continue;
            const result = (try bestProduct(allocator, rxn, frag)) orelse continue;
            allocator.free(result.smiles);
            return result.mol;
        }
        return null;
    }
};

/// Appends a copy of `src` to `dst`; every atom keeps its bond list in the
/// order it had.
fn appendMol(dst: *Mol, src: *const Mol) Allocator.Error!void {
    const atom_base = dst.numAtoms();
    const bond_base = dst.numBonds();
    for (src.atoms.items) |a| _ = try dst.addAtom(a);
    for (src.bonds.items) |b| {
        const nb = try dst.addBond(atom_base + b.begin, atom_base + b.end, b.order);
        var copy = b;
        copy.begin += atom_base;
        copy.end += atom_base;
        if (b.stereo != .none) copy.stereo_atoms = .{ atom_base + b.stereo_atoms[0], atom_base + b.stereo_atoms[1] };
        dst.bonds.items[nb] = copy;
    }
    for (0..src.numAtoms()) |i| {
        for (src.bondsOf(@intCast(i)), dst.adjacency.items[atom_base + i].items) |old, *new| new.* = bond_base + old;
    }
    for (src.stereo_groups.items) |g| {
        try dst.addStereoGroup(g.kind, g.id, g.atoms);
        for (dst.stereo_groups.items[dst.stereo_groups.items.len - 1].atoms) |*a| a.* += atom_base;
    }
    for (src.atom_labels.items) |l| try dst.setAtomLabel(atom_base + l.atom, l.text);
}

/// The fragments as one molecule, atoms in the order given (the inverse of
/// `fragments`): stereo groups, atom labels and, when every fragment has
/// them in the same dimension, coordinates come along.
pub fn joinFragments(allocator: Allocator, frags: []const Mol) Allocator.Error!Mol {
    var out = Mol.init(allocator);
    errdefer out.deinit();
    for (frags) |*frag| try appendMol(&out, frag);
    const with_coords = frags.len > 0 and for (frags) |*f| {
        if (f.coords == null or f.coords_3d != frags[0].coords_3d) break false;
    } else true;
    if (with_coords and out.numAtoms() > 0) {
        const coords = try allocator.alloc(mol_mod.Coord, out.numAtoms());
        var k: usize = 0;
        for (frags) |*f| {
            @memcpy(coords[k..][0..f.numAtoms()], f.coords.?);
            k += f.numAtoms();
        }
        out.coords = coords;
        out.coords_3d = frags[0].coords_3d;
    }
    return out;
}

fn compileSmarts(allocator: Allocator, pattern: []const u8) error{ OutOfMemory, InvalidPattern }!Query {
    return smarts.parse(allocator, pattern, null) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.InvalidPattern,
    };
}

fn compileBuiltin(allocator: Allocator, pattern: []const u8) Allocator.Error!Query {
    return compileSmarts(allocator, pattern) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.InvalidPattern => unreachable,
    };
}

fn freeQueries(allocator: Allocator, queries: []Query) void {
    for (queries) |*q| q.deinit();
    allocator.free(queries);
}

// ---------------------------------------------------------------------------
// Metal disconnection

/// Options of RDKit's `MetalDisconnectorOptions`, with its defaults.
pub const MetalDisconnectorOptions = struct {
    /// Also cut bonds of Li, Na, Mg and K to carbon, boron and the heavier
    /// non-metals (Grignard reagents, organolithium compounds).
    split_grignards: bool = false,
    /// Also cut bonds of metals to aromatic carbon.
    split_aromatic_c: bool = false,
    /// Give the atoms that lost a bond the charges that go with it
    /// (`adjustCharges`). Without it only the bonds go.
    adjust_charges: bool = true,
    /// RDKit removes dummy atoms that stand for a haptic bond (a Molfile
    /// bond with `ENDPTS`). zchem's readers do not accept such bonds, so a
    /// molecule never has one and the option does nothing.
    remove_haptic_dummies: bool = false,
    /// Where a ligand was bound to several metals, the charge it takes goes
    /// to the metals in order of their canonical rank, and ligands are
    /// handled in that order too, so that the charges do not depend on the
    /// atom order. RDKit goes by atom index (and so does this without the
    /// option): of the four iron atoms of an iron-sulfur cluster, which
    /// end up `[Fe+2]` and which `[Fe+3]` depends on how the cluster is
    /// written.
    canonical_order: bool = true,
};

/// Breaks bonds between metals and organic atoms: RDKit's
/// `rdMolStandardize.MetalDisconnector` (`MolStandardize/Metal.cpp`).
///
/// - Bonds of the alkali, alkaline earth and transition metals, and of Al,
///   Ga, In, Sn, Tl, Pb and Bi, to N, O and F are cut.
/// - Bonds of the transition metals and Al to B, aliphatic C, Si, P, As,
///   Sb, S, Se, Te, Cl, Br, I and At are cut (not those of Hg, Ga, In, Sn,
///   Tl, Pb, Bi; Li, Na, K and Mg only with `split_grignards`).
/// - Every non-metal that lost bonds gets the charge its valence calls for
///   (`[Na]OC` becomes `[Na+].[O-]C`), and each metal a positive charge for
///   the electrons its ligands took, within its allowed valences. A cut
///   dative bond moves no charge.
///
/// The result is sanitized, which RDKit's is not.
pub const MetalDisconnector = struct {
    metal_nof: Query,
    metal_non: Query,
    options: MetalDisconnectorOptions,

    const metal_nof_smarts = "[Li,Na,K,Rb,Cs,Fr,Be,Mg,Ca,Sr,Ba,Ra,Sc,Ti,V,Cr,Mn,Fe,Co," ++
        "Ni,Cu,Zn,Al,Ga,Y,Zr,Nb,Mo,Tc,Ru,Rh,Pd,Ag,Cd,In,Sn,Hf,Ta," ++
        "W,Re,Os,Ir,Pt,Au,Hg,Tl,Pb,Bi]~[#7,#8,F]";
    const metals = "Al,Sc,Ti,V,Cr,Mn,Fe,Co,Ni,Cu,Zn,Y,Zr,Nb,Mo,Tc,Ru,Rh,Pd,Ag,Cd,Hf,Ta,W,Re,Os,Ir,Pt,Au]~";
    const non_metals = "Si,P,As,Sb,S,Se,Te,Cl,Br,I,At]";

    pub fn init(allocator: Allocator, options: MetalDisconnectorOptions) Allocator.Error!MetalDisconnector {
        var nof = try compileBuiltin(allocator, metal_nof_smarts);
        errdefer nof.deinit();
        const pattern = try std.mem.concat(allocator, u8, &.{
            if (options.split_grignards) "[Li,Na,Mg,K," else "[",
            metals,
            if (options.split_aromatic_c) "[B,#6," else "[B,C,",
            non_metals,
        });
        defer allocator.free(pattern);
        const non = try compileBuiltin(allocator, pattern);
        return .{ .metal_nof = nof, .metal_non = non, .options = options };
    }

    pub fn deinit(self: *MetalDisconnector) void {
        self.metal_nof.deinit();
        self.metal_non.deinit();
        self.* = undefined;
    }

    /// The molecule with its metals disconnected, owned by `allocator`.
    pub fn disconnect(self: *const MetalDisconnector, allocator: Allocator, mol: *const Mol) Error!Mol {
        var out = try mol.clone(allocator);
        errdefer out.deinit();
        _ = try self.disconnectInPlace(allocator, &out);
        return out;
    }

    /// `disconnect` on the molecule itself; returns whether a bond was cut.
    pub fn disconnectInPlace(self: *const MetalDisconnector, allocator: Allocator, mol: *Mol) Error!bool {
        const n = mol.numAtoms();
        if (n == 0) return false;
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const scratch = arena.allocator();

        const remove = try scratch.alloc(bool, mol.numBonds());
        @memset(remove, false);
        // Per non-metal: bond orders cut, and the metals it was bound to
        // in increasing index order.
        const cut = try scratch.alloc(i32, n);
        @memset(cut, 0);
        const is_non = try scratch.alloc(bool, n);
        @memset(is_non, false);
        const bound = try scratch.alloc(std.ArrayList(AtomIdx), n);
        for (bound) |*b| b.* = .empty;
        // Per metal: the charge its ligands took (RDKit's
        // `metalChargeExcess`), null for atoms that are not such a metal.
        const excess = try scratch.alloc(?i32, n);
        @memset(excess, null);

        var any = false;
        {
            var target = try substructure.Target.init(scratch, mol);
            for ([_]*const Query{ &self.metal_nof, &self.metal_non }) |q| {
                // RDKit's `SubstructMatch` with its defaults: unique atom
                // sets, at most 1,000.
                const matches = try target.allMatches(scratch, q, .{});
                for (0..matches.len()) |k| {
                    const match = matches.get(k);
                    const metal = match[0];
                    const non = match[1];
                    excess[metal] = 0;
                    const bi = mol.bondBetween(metal, non).?;
                    if (remove[bi]) continue;
                    remove[bi] = true;
                    any = true;
                    cut[non] += switch (mol.bonds.items[bi].order) {
                        .zero, .dative => 0,
                        .single, .aromatic => 1,
                        .double => 2,
                        .triple => 3,
                        .quadruple => 4,
                    };
                    is_non[non] = true;
                    const list = &bound[non];
                    const pos = std.sort.lowerBound(AtomIdx, list.items, metal, orderAtomIdx);
                    if (pos == list.items.len or list.items[pos] != metal) try list.insert(scratch, pos, metal);
                }
            }
        }
        if (!any) return false;

        // Valences as they were before the cut.
        const valence_before = try scratch.alloc(i32, n);
        for (mol.atoms.items, valence_before) |a, *v| v.* = @as(i32, @max(a.explicit_valence, 0)) + @max(a.implicit_hs, 0);

        // The order ligands and metals are taken in.
        const rank = try scratch.alloc(u32, n);
        for (rank, 0..) |*r, i| r.* = @intCast(i);
        if (self.options.canonical_order) {
            var n_metals: usize = 0;
            for (excess) |e| n_metals += @intFromBool(e != null);
            if (n_metals > 1) @memcpy(rank, try canon.rankAtoms(scratch, mol, try mol.ringInfo(), .{}));
        }
        const order = try scratch.alloc(AtomIdx, n);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        std.mem.sort(AtomIdx, order, @as([]const u32, rank), lessByRank);
        for (bound) |*b| std.mem.sort(AtomIdx, b.items, @as([]const u32, rank), lessByRank);

        try removeBonds(allocator, mol, remove);
        if (self.options.adjust_charges) adjustMetalCharges(mol, order, valence_before, cut, is_non, bound, excess);
        try reperceive(allocator, mol);
        return true;
    }

    /// RDKit: `MetalDisconnector::adjust_charges`.
    fn adjustMetalCharges(mol: *Mol, order: []const AtomIdx, valence_before: []const i32, cut: []const i32, is_non: []const bool, bound: []std.ArrayList(AtomIdx), excess: []?i32) void {
        for (order) |i| {
            if (!is_non[i]) continue;
            const a = &mol.atoms.items[i];
            // The original charge is not trusted: the one that fits the
            // element's valences after the cut is taken.
            const rad: i32 = a.radical_electrons;
            var fc: i32 = -cut[i];
            var valence_after: i32 = 0;
            var lone_electrons: i32 = 0;
            const valens = element.valences(a.atomic_num);
            if (valens.len > 0 and valens[0] != -1) {
                for (valens, 0..) |v, k| {
                    valence_after = valence_before[i] + rad - cut[i];
                    if (valence_after > v) {
                        if (k + 1 != valens.len) continue;
                        valence_after = v;
                        break;
                    }
                    fc = valence_after - v;
                    // A radical that turns negative: a carbene-like atom.
                    if (@mod(rad, 2) == 1 and fc < 0) {
                        fc += 1;
                        lone_electrons += 1;
                        a.radical_electrons = if (a.atomic_num < 7) @intCast(rad + 1) else 0;
                    }
                    break;
                }
            }
            const total_degree: i32 = @as(i32, @intCast(mol.degree(i))) + a.totalHs();
            // No negative charge on sp2 carbon.
            if (fc == -1 and valence_after == total_degree + 1) fc = 0;
            a.formal_charge = @intCast(std.math.clamp(fc, -128, 127));
            // A dative bond takes no electrons from the metal ([C-]#[O+]).
            if (cut[i] == 0 or (fc == -1 and a.atomic_num == 6 and valence_after == total_degree + 2)) fc = 0;
            const list = bound[i].items;
            // RDKit sorts with `std::sort`, which keeps the order of ties
            // on lists this short.
            std.sort.insertion(AtomIdx, list, excess, struct {
                fn lessThan(e: []?i32, x: AtomIdx, y: AtomIdx) bool {
                    return e[x].? < e[y].?;
                }
            }.lessThan);
            fc += lone_electrons;
            while (fc < 0) {
                for (list) |m| {
                    const before = fc;
                    fc += 1;
                    if (before >= 0) break;
                    excess[m].? += 1;
                }
            }
            valence.updateAtom(mol, i, false) catch {};
        }
        for (mol.atoms.items, 0..) |*a, i| {
            const taken = excess[i] orelse continue;
            const current: i32 = a.formal_charge;
            const valens = element.valences(a.atomic_num);
            const max_valence = std.mem.max(i8, valens);
            if (max_valence != -1 and current >= max_valence) continue;
            var fc = taken;
            // A positive charge on the metal is trusted and added.
            if (current > 0) fc += current;
            if (valens.len > 0 and valens[0] != -1) {
                for (valens, 0..) |v, k| {
                    if (v == -1) continue;
                    if (fc > v) {
                        if (k + 1 != valens.len) continue;
                        fc = v;
                        break;
                    }
                }
            }
            if (fc > current) a.formal_charge = @intCast(std.math.clamp(fc, -128, 127));
            a.radical_electrons = 0;
            a.explicit_hs = 0;
            a.no_implicit = false;
            valence.updateAtom(mol, @intCast(i), false) catch {};
        }
    }
};

fn lessByRank(rank: []const u32, a: AtomIdx, b: AtomIdx) bool {
    return rank[a] < rank[b];
}

fn orderAtomIdx(a: AtomIdx, b: AtomIdx) std.math.Order {
    return std.math.order(a, b);
}

// ---------------------------------------------------------------------------
// Reionizer

/// An acid and its conjugate base, as SMARTS whose last atom is the one
/// that gains or loses the proton.
pub const AcidBasePair = struct {
    name: []const u8,
    acid: []const u8,
    base: []const u8,
};

/// RDKit's default acid-base pairs
/// (`MolStandardize/AcidBaseCatalog/acid_base_pairs.in`), strongest acid
/// first.
pub const default_acid_base_pairs = [_]AcidBasePair{
    .{ .name = "-OSO3H", .acid = "OS(=O)(=O)[OH]", .base = "OS(=O)(=O)[O-]" },
    .{ .name = "-SO3H", .acid = "[!O]S(=O)(=O)[OH]", .base = "[!O]S(=O)(=O)[O-]" },
    .{ .name = "-OSO2H", .acid = "O[SD3](=O)[OH]", .base = "O[SD3](=O)[O-]" },
    .{ .name = "-SO2H", .acid = "[!O][SD3](=O)[OH]", .base = "[!O][SD3](=O)[O-]" },
    .{ .name = "-OPO3H2", .acid = "OP(=O)([OH])[OH]", .base = "OP(=O)([OH])[O-]" },
    .{ .name = "-PO3H2", .acid = "[!O]P(=O)([OH])[OH]", .base = "[!O]P(=O)([OH])[O-]" },
    .{ .name = "-CO2H", .acid = "C(=O)[OH]", .base = "C(=O)[O-]" },
    .{ .name = "thiophenol", .acid = "c[SH]", .base = "c[S-]" },
    .{ .name = "(-OPO3H)-", .acid = "OP(=O)([O-])[OH]", .base = "OP(=O)([O-])[O-]" },
    .{ .name = "(-PO3H)-", .acid = "[!O]P(=O)([O-])[OH]", .base = "[!O]P(=O)([O-])[O-]" },
    .{ .name = "phthalimide", .acid = "O=C2c1ccccc1C(=O)[NH]2", .base = "O=C2c1ccccc1C(=O)[N-]2" },
    .{ .name = "CO3H (peracetyl)", .acid = "C(=O)O[OH]", .base = "C(=O)O[O-]" },
    .{ .name = "alpha-carbon-hydrogen-nitro group", .acid = "O=N(O)[CH]", .base = "O=N(O)[C-]" },
    .{ .name = "-SO2NH2", .acid = "S(=O)(=O)[NH2]", .base = "S(=O)(=O)[NH-]" },
    .{ .name = "-OBO2H2", .acid = "OB([OH])[OH]", .base = "OB([OH])[O-]" },
    .{ .name = "-BO2H2", .acid = "[!O]B([OH])[OH]", .base = "[!O]B([OH])[O-]" },
    .{ .name = "phenol", .acid = "c[OH]", .base = "c[O-]" },
    .{ .name = "SH (aliphatic)", .acid = "C[SH]", .base = "C[S-]" },
    .{ .name = "(-OBO2H)-", .acid = "OB([O-])[OH]", .base = "OB([O-])[O-]" },
    .{ .name = "(-BO2H)-", .acid = "[!O]B([O-])[OH]", .base = "[!O]B([O-])[O-]" },
    .{ .name = "cyclopentadiene", .acid = "C1=CC=C[CH2]1", .base = "c1ccc[cH-]1" },
    .{ .name = "-CONH2", .acid = "C(=O)[NH2]", .base = "C(=O)[NH-]" },
    .{ .name = "imidazole", .acid = "c1cnc[nH]1", .base = "c1cnc[n-]1" },
    .{ .name = "-OH (aliphatic alcohol)", .acid = "[CX4][OH]", .base = "[CX4][O-]" },
    .{ .name = "alpha-carbon-hydrogen-keto group", .acid = "O=C([!O])[C!H0+0]", .base = "O=C([!O])[C-]" },
    .{ .name = "alpha-carbon-hydrogen-acetyl ester group", .acid = "OC(=O)[C!H0+0]", .base = "OC(=O)[C-]" },
    .{ .name = "sp carbon hydrogen", .acid = "C#[CH]", .base = "C#[C-]" },
    .{ .name = "alpha-carbon-hydrogen-sulfone group", .acid = "CS(=O)(=O)[C!H0+0]", .base = "CS(=O)(=O)[C-]" },
    .{ .name = "alpha-carbon-hydrogen-sulfoxide group", .acid = "C[SD3](=O)[C!H0+0]", .base = "C[SD3](=O)[C-]" },
    .{ .name = "-NH2", .acid = "[CX4][NH2]", .base = "[CX4][NH-]" },
    .{ .name = "benzyl hydrogen", .acid = "c[CX4H2]", .base = "c[CX3H-]" },
    .{ .name = "sp2-carbon hydrogen", .acid = "[CX3]=[CX3!H0+0]", .base = "[CX3]=[CX2-]" },
    .{ .name = "sp3-carbon hydrogen", .acid = "[CX4!H0+0]", .base = "[CX3-]" },
};

/// A charge the reionizer puts on every atom a single-atom SMARTS matches.
pub const ChargeCorrection = struct {
    name: []const u8,
    smarts: []const u8,
    charge: i8,
};

/// RDKit's default charge corrections (`CHARGE_CORRECTIONS`): lone alkali
/// and alkaline earth metal atoms become cations, lone chlorine atoms
/// chloride.
pub const default_charge_corrections = [_]ChargeCorrection{
    .{ .name = "[Li,Na,K]", .smarts = "[Li,Na,K;X0+0]", .charge = 1 },
    .{ .name = "[Mg,Ca]", .smarts = "[Mg,Ca;X0+0]", .charge = 2 },
    .{ .name = "[Cl]", .smarts = "[Cl;X0+0]", .charge = -1 },
};

pub const ReionizeOptions = struct {
    /// Where an acid or base pattern fits at several places, take the
    /// place whose canonical rank is lowest, so that the result does not
    /// depend on the atom order. Without it the first match is taken, as
    /// RDKit does.
    canonical_order: bool = true,
};

/// Moves protons from weaker to stronger acids: RDKit's
/// `rdMolStandardize.Reionizer` (`MolStandardize/Charge.cpp`).
///
/// First the charge corrections are applied; if they made the molecule
/// more positive, as many protonated acids as that took are ionized,
/// strongest first. Then, as long as some ionized acid is weaker than some
/// protonated one, a proton moves from the strongest protonated acid to the
/// weakest ionized one: `C(=O)O.[O-]c1ccccc1`, a carboxylic acid next to a
/// phenolate, becomes `C(=O)[O-].Oc1ccccc1`. The same pair of atoms is
/// never swapped twice.
///
/// The result is sanitized, which RDKit's is not.
pub const Reionizer = struct {
    allocator: Allocator,
    acids: []Query,
    bases: []Query,
    corrections: []Query,
    charges: []i8,

    pub const InitError = error{
        /// An acid, base or correction is not valid SMARTS.
        InvalidPattern,
    } || Allocator.Error;

    /// A reionizer with RDKit's default pairs and corrections.
    pub fn init(allocator: Allocator) Allocator.Error!Reionizer {
        return initWith(allocator, &default_acid_base_pairs, &default_charge_corrections, null) catch |err| switch (err) {
            error.InvalidPattern => unreachable,
            error.OutOfMemory => error.OutOfMemory,
        };
    }

    /// A reionizer with the given pairs, strongest acid first, and
    /// corrections. When one is rejected `failed` receives its index: pairs
    /// first, then corrections.
    pub fn initWith(allocator: Allocator, pairs: []const AcidBasePair, corrections: []const ChargeCorrection, failed: ?*usize) InitError!Reionizer {
        var self: Reionizer = .{
            .allocator = allocator,
            .acids = try allocator.alloc(Query, pairs.len),
            .bases = &.{},
            .corrections = &.{},
            .charges = &.{},
        };
        var n_acids: usize = 0;
        var n_bases: usize = 0;
        var n_corrections: usize = 0;
        errdefer {
            for (self.acids[0..n_acids]) |*q| q.deinit();
            for (self.bases[0..n_bases]) |*q| q.deinit();
            for (self.corrections[0..n_corrections]) |*q| q.deinit();
            allocator.free(self.acids);
            allocator.free(self.bases);
            allocator.free(self.corrections);
            allocator.free(self.charges);
        }
        self.bases = try allocator.alloc(Query, pairs.len);
        self.corrections = try allocator.alloc(Query, corrections.len);
        self.charges = try allocator.alloc(i8, corrections.len);
        for (pairs, 0..) |p, i| {
            if (failed) |f| f.* = i;
            self.acids[i] = try compileSmarts(allocator, p.acid);
            n_acids += 1;
            self.bases[i] = try compileSmarts(allocator, p.base);
            n_bases += 1;
        }
        for (corrections, 0..) |c, i| {
            if (failed) |f| f.* = pairs.len + i;
            self.corrections[i] = try compileSmarts(allocator, c.smarts);
            n_corrections += 1;
            self.charges[i] = c.charge;
        }
        return self;
    }

    pub fn deinit(self: *Reionizer) void {
        freeQueries(self.allocator, self.acids);
        freeQueries(self.allocator, self.bases);
        freeQueries(self.allocator, self.corrections);
        self.allocator.free(self.charges);
        self.* = undefined;
    }

    /// The reionized form of a sanitized molecule, owned by `allocator`.
    pub fn reionize(self: *const Reionizer, allocator: Allocator, mol: *const Mol, options: ReionizeOptions) Error!Mol {
        var out = try mol.clone(allocator);
        errdefer out.deinit();
        _ = try self.reionizeInPlace(allocator, &out, options);
        return out;
    }

    const Site = struct { pos: usize, atom: AtomIdx };

    /// `reionize` on the molecule itself; returns whether anything
    /// changed. RDKit: `Reionizer::reionizeInPlace`.
    pub fn reionizeInPlace(self: *const Reionizer, allocator: Allocator, mol: *Mol, options: ReionizeOptions) Error!bool {
        if (mol.numAtoms() == 0) return false;
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const scratch = arena.allocator();
        const atoms = mol.atoms.items;

        var start_charge: i32 = 0;
        for (atoms) |a| start_charge += a.formal_charge;
        var changed = false;

        for (self.corrections, self.charges) |*q, charge| {
            var target = try substructure.Target.init(scratch, mol);
            var atom_test = try substructure.AtomTest.init(scratch, &target, q);
            const hits = try scratch.alloc(bool, atoms.len);
            for (hits, 0..) |*h, i| h.* = try atom_test.matches(@intCast(i));
            for (atoms, hits) |*a, h| {
                if (!h) continue;
                a.formal_charge = charge;
                changed = true;
            }
        }
        var current_charge: i32 = 0;
        for (atoms) |a| current_charge += a.formal_charge;
        var charge_diff = current_charge - start_charge;

        // Charges that became more positive are balanced by ionizing the
        // strongest acids.
        if (current_charge != 0) {
            while (charge_diff > 0) : (charge_diff -= 1) {
                const site = (try self.findSite(scratch, mol, .acid, options, &.{})) orelse break;
                const p = &atoms[site.atom];
                p.formal_charge -= 1;
                if (p.explicit_hs > 0) p.explicit_hs -= 1;
                valence.updateAtom(mol, site.atom, false) catch {};
                changed = true;
            }
        }

        var moved: std.ArrayList([2]AtomIdx) = .empty;
        while (true) {
            const acid = (try self.findSite(scratch, mol, .acid, options, moved.items)) orelse break;
            const base = (try self.findSite(scratch, mol, .base, options, moved.items)) orelse break;
            if (acid.pos >= base.pos) break;
            // The same atom: moving the proton would change nothing.
            if (acid.atom == base.atom) break;
            const key: [2]AtomIdx = .{ @min(acid.atom, base.atom), @max(acid.atom, base.atom) };
            var seen = false;
            for (moved.items) |k| seen = seen or std.mem.eql(AtomIdx, &k, &key);
            // It is ambiguous where the proton belongs.
            if (seen) break;
            try moved.append(scratch, key);

            const p = &atoms[acid.atom];
            p.formal_charge -= 1;
            if (p.implicit_hs <= 0 and p.explicit_hs > 0) p.explicit_hs -= 1;
            valence.updateAtom(mol, acid.atom, false) catch {};

            const b = &atoms[base.atom];
            // RDKit asks whether the valence before the change is one the
            // element allows, and whether the *acid* atom is an aromatic N
            // or P.
            const total_valence: i32 = @as(i32, @max(b.explicit_valence, 0)) + @max(b.implicit_hs, 0);
            var found = false;
            for (element.valences(b.atomic_num)) |v| found = found or v == total_valence;
            b.formal_charge += 1;
            if (b.no_implicit or ((p.atomic_num == 7 or p.atomic_num == 15) and p.is_aromatic) or !found) b.explicit_hs += 1;
            valence.updateAtom(mol, base.atom, false) catch {};
            changed = true;
        }
        if (changed) try reperceive(allocator, mol);
        return changed;
    }

    /// RDKit: `strongestProtonated` (the first acid in the list that
    /// matches) and `weakestIonized` (the last base that matches), with the
    /// atom that gains or loses the proton.
    ///
    /// Of several places, the one in the lowest symmetry class is taken.
    /// Among equivalent atoms the one that took part in the latest move is
    /// preferred, then the one with the lowest canonical rank: RDKit remembers moves by atom, and when a proton goes back
    /// and forth between two groups, whether it stops depends on which of
    /// two equivalent oxygens it is put on (RDKit's result for a carboxylate
    /// next to dihydrogen phosphate depends on the atom order).
    fn findSite(self: *const Reionizer, scratch: Allocator, mol: *Mol, kind: enum { acid, base }, options: ReionizeOptions, moved: []const [2]AtomIdx) Allocator.Error!?Site {
        var target = try substructure.Target.init(scratch, mol);
        const queries = if (kind == .acid) self.acids else self.bases;
        for (0..queries.len) |k| {
            const pos = if (kind == .acid) k else queries.len - 1 - k;
            const q = &queries[pos];
            if (!options.canonical_order) {
                const match = (try target.firstMatch(scratch, q, .{})) orelse continue;
                return .{ .pos = pos, .atom = match[match.len - 1] };
            }
            // Every mapping: a ring pattern maps onto the same atoms with any
            // of them last, and the last atom is the site.
            const matches = try target.allMatches(scratch, q, .{ .uniquify = false, .max_matches = 10_000 });
            if (matches.len() == 0) continue;
            var atom = matches.get(0)[q.numAtoms() - 1];
            var classes: ?[]u32 = null;
            var ranks: ?[]u32 = null;
            for (1..matches.len()) |i| {
                const other = matches.get(i)[q.numAtoms() - 1];
                if (other == atom) continue;
                if (classes == null) classes = try canon.rankAtoms(scratch, mol, try mol.ringInfo(), .{ .break_ties = false });
                const c = classes.?;
                if (c[other] != c[atom]) {
                    if (c[other] < c[atom]) atom = other;
                    continue;
                }
                const lo = lastMoved(moved, other);
                const la = lastMoved(moved, atom);
                if (lo != la) {
                    if (lo > la) atom = other;
                    continue;
                }
                // Equivalent atoms: the lowest canonical rank. The acid and
                // the base are picked from one canonical numbering, so
                // which acid gives its proton to which base (the same
                // group or another of several equal ones) does not depend
                // on the atom order either.
                if (ranks == null) ranks = try canon.rankAtoms(scratch, mol, try mol.ringInfo(), .{});
                if (ranks.?[other] < ranks.?[atom]) atom = other;
            }
            return .{ .pos = pos, .atom = atom };
        }
        return null;
    }
};

/// 1 + the index of the latest move `atom` took part in, 0 if none.
fn lastMoved(moved: []const [2]AtomIdx, atom: AtomIdx) usize {
    var k = moved.len;
    while (k > 0) : (k -= 1) {
        if (moved[k - 1][0] == atom or moved[k - 1][1] == atom) return k;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Fragment remover

/// RDKit's default salt and solvent fragments
/// (`MolStandardize/FragmentCatalog/fragmentPatterns.in`), in its order. A
/// fragment is removed when it has as many atoms and bonds as a pattern
/// and the pattern matches it.
pub const default_fragment_patterns = [_]Transform{
    .{ .name = "hydrogen", .smarts = "[H]" },
    .{ .name = "fluorine", .smarts = "[F]" },
    .{ .name = "chlorine", .smarts = "[Cl]" },
    .{ .name = "bromine", .smarts = "[Br]" },
    .{ .name = "iodine", .smarts = "[I]" },
    .{ .name = "lithium", .smarts = "[Li]" },
    .{ .name = "sodium", .smarts = "[Na]" },
    .{ .name = "potassium", .smarts = "[K]" },
    .{ .name = "calcium", .smarts = "[Ca]" },
    .{ .name = "magnesium", .smarts = "[Mg]" },
    .{ .name = "aluminium", .smarts = "[Al]" },
    .{ .name = "barium", .smarts = "[Ba]" },
    .{ .name = "bismuth", .smarts = "[Bi]" },
    .{ .name = "silver", .smarts = "[Ag]" },
    .{ .name = "strontium", .smarts = "[Sr]" },
    .{ .name = "zinc", .smarts = "[Zn]" },
    .{ .name = "ammonia/ammonium", .smarts = "[#7]" },
    .{ .name = "water/hydroxide", .smarts = "[#8]" },
    .{ .name = "methyl amine", .smarts = "[#6]-[#7]" },
    .{ .name = "sulfide", .smarts = "S" },
    .{ .name = "nitrate", .smarts = "[#7](=[#8])(-[#8])-[#8]" },
    .{ .name = "phosphate", .smarts = "[P](=[#8])(-[#8])(-[#8])-[#8]" },
    .{ .name = "hexafluorophosphate", .smarts = "[P](-[#9])(-[#9])(-[#9])(-[#9])(-[#9])-[#9]" },
    .{ .name = "sulfate", .smarts = "[S](=[#8])(=[#8])(-[#8])-[#8]" },
    .{ .name = "methyl sulfonate", .smarts = "[#6]-[S](=[#8])(=[#8])(-[#8])" },
    .{ .name = "trifluoromethanesulfonic acid", .smarts = "[#8]-[S](=[#8])(=[#8])-[#6](-[#9])(-[#9])-[#9]" },
    .{ .name = "trifluoroacetic acid", .smarts = "[#9]-[#6](-[#9])(-[#9])-[#6](=[#8])-[#8]" },
    .{ .name = "1,2-dichloroethane", .smarts = "[Cl]-[#6]-[#6]-[Cl]" },
    .{ .name = "1,2-dimethoxyethane", .smarts = "[#6]-[#8]-[#6]-[#6]-[#8]-[#6]" },
    .{ .name = "1,4-dioxane", .smarts = "[#6]-1-[#6]-[#8]-[#6]-[#6]-[#8]-1" },
    .{ .name = "1-methyl-2-pyrrolidinone", .smarts = "[#6]-[#7]-1-[#6]-[#6]-[#6]-[#6]-1=[#8]" },
    .{ .name = "2-butanone", .smarts = "[#6]-[#6]-[#6](-[#6])=[#8]" },
    .{ .name = "acetate/acetic acid", .smarts = "[#8]-[#6](-[#6])=[#8]" },
    .{ .name = "acetone", .smarts = "[#6]-[#6](-[#6])=[#8]" },
    .{ .name = "acetonitrile", .smarts = "[#6]-[#6]#[N]" },
    .{ .name = "benzene", .smarts = "[#6]1[#6][#6][#6][#6][#6]1" },
    .{ .name = "butanol", .smarts = "[#8]-[#6]-[#6]-[#6]-[#6]" },
    .{ .name = "t-butanol", .smarts = "[#8]-[#6](-[#6])(-[#6])-[#6]" },
    .{ .name = "chloroform", .smarts = "[Cl]-[#6](-[Cl])-[Cl]" },
    .{ .name = "cycloheptane", .smarts = "[#6]-1-[#6]-[#6]-[#6]-[#6]-[#6]-[#6]-1" },
    .{ .name = "cyclohexane", .smarts = "[#6]-1-[#6]-[#6]-[#6]-[#6]-[#6]-1" },
    .{ .name = "dichloromethane", .smarts = "[Cl]-[#6]-[Cl]" },
    .{ .name = "diethyl ether", .smarts = "[#6]-[#6]-[#8]-[#6]-[#6]" },
    .{ .name = "diisopropyl ether", .smarts = "[#6]-[#6](-[#6])-[#8]-[#6](-[#6])-[#6]" },
    .{ .name = "dimethyl formamide", .smarts = "[#6]-[#7](-[#6])-[#6]=[#8]" },
    .{ .name = "dimethyl sulfoxide", .smarts = "[#6]-[S](-[#6])=[#8]" },
    .{ .name = "ethanol", .smarts = "[#8]-[#6]-[#6]" },
    .{ .name = "ethyl acetate", .smarts = "[#6]-[#6]-[#8]-[#6](-[#6])=[#8]" },
    .{ .name = "formic acid", .smarts = "[#8]-[#6]=[#8]" },
    .{ .name = "heptane", .smarts = "[#6]-[#6]-[#6]-[#6]-[#6]-[#6]-[#6]" },
    .{ .name = "hexane", .smarts = "[#6]-[#6]-[#6]-[#6]-[#6]-[#6]" },
    .{ .name = "isopropanol", .smarts = "[#8]-[#6](-[#6])-[#6]" },
    .{ .name = "methanol", .smarts = "[#8]-[#6]" },
    .{ .name = "N,N-dimethylacetamide", .smarts = "[#6]-[#7](-[#6])-[#6](-[#6])=[#8]" },
    .{ .name = "pentane", .smarts = "[#6]-[#6]-[#6]-[#6]-[#6]" },
    .{ .name = "propanol", .smarts = "[#8]-[#6]-[#6]-[#6]" },
    .{ .name = "pyridine", .smarts = "[#6]-1=[#6]-[#6]=[#7]-[#6]=[#6]-1" },
    .{ .name = "t-butyl methyl ether", .smarts = "[#6]-[#8]-[#6](-[#6])(-[#6])-[#6]" },
    .{ .name = "tetrahydrofurane", .smarts = "[#6]-1-[#6]-[#6]-[#8]-[#6]-1" },
    .{ .name = "toluene", .smarts = "[#6]-[#6]~1~[#6]~[#6]~[#6]~[#6]~[#6]~1" },
    .{ .name = "xylene", .smarts = "[#6]-[#6]~1~[#6](-[#6])~[#6]~[#6]~[#6]~[#6]~1" },
};

/// Options of RDKit's `FragmentRemover`, with its defaults.
pub const FragmentRemoverOptions = struct {
    /// When a pattern would remove every fragment that is left, keep them
    /// and stop (`leave_last`).
    leave_last: bool = true,
    /// When every fragment matches, return the molecule unchanged
    /// (`skip_if_all_match`); this takes precedence over `leave_last`.
    skip_if_all_match: bool = false,
};

/// Removes salts and solvents by pattern: RDKit's
/// `rdMolStandardize.FragmentRemover` (`MolStandardize/Fragment.cpp`).
/// The patterns are tried in order, each against the fragments still left.
/// Atoms of the fragments that stay are not touched.
pub const FragmentRemover = struct {
    allocator: Allocator,
    queries: []Query,
    options: FragmentRemoverOptions,

    pub const InitError = error{InvalidPattern} || Allocator.Error;

    /// A remover with RDKit's default fragments.
    pub fn init(allocator: Allocator, options: FragmentRemoverOptions) Allocator.Error!FragmentRemover {
        return initWith(allocator, &default_fragment_patterns, options, null) catch |err| switch (err) {
            error.InvalidPattern => unreachable,
            error.OutOfMemory => error.OutOfMemory,
        };
    }

    /// A remover with the given patterns. When one is rejected `failed`
    /// receives its index.
    pub fn initWith(allocator: Allocator, patterns: []const Transform, options: FragmentRemoverOptions, failed: ?*usize) InitError!FragmentRemover {
        const queries = try allocator.alloc(Query, patterns.len);
        var done: usize = 0;
        errdefer {
            for (queries[0..done]) |*q| q.deinit();
            allocator.free(queries);
        }
        for (patterns, queries, 0..) |p, *q, i| {
            if (failed) |f| f.* = i;
            q.* = try compileSmarts(allocator, p.smarts);
            done += 1;
        }
        return .{ .allocator = allocator, .queries = queries, .options = options };
    }

    pub fn deinit(self: *FragmentRemover) void {
        freeQueries(self.allocator, self.queries);
        self.* = undefined;
    }

    /// The molecule without its salt and solvent fragments, owned by
    /// `allocator`.
    pub fn remove(self: *const FragmentRemover, allocator: Allocator, mol: *const Mol) Allocator.Error!Mol {
        var out = try mol.clone(allocator);
        errdefer out.deinit();
        _ = try self.removeInPlace(allocator, &out);
        return out;
    }

    /// `remove` on the molecule itself; returns whether a fragment went.
    pub fn removeInPlace(self: *const FragmentRemover, allocator: Allocator, mol: *Mol) Allocator.Error!bool {
        if (mol.numAtoms() == 0) return false;
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const scratch = arena.allocator();
        const comps = try Components.find(scratch, mol);
        const frags = try fragments(scratch, mol);
        const stats = try scratch.alloc(struct { atoms: u32, bonds: u32 }, frags.len);
        for (frags, stats) |*f, *s| s.* = .{ .atoms = f.numAtoms(), .bonds = f.numBonds() };

        var alive: std.ArrayList(u32) = .empty;
        for (0..frags.len) |c| try alive.append(scratch, @intCast(c));
        var kept: std.ArrayList(u32) = .empty;
        for (self.queries) |*q| {
            if (alive.items.len == 0) break;
            kept.clearRetainingCapacity();
            for (alive.items) |c| {
                const matches = q.numAtoms() == stats[c].atoms and q.numBonds() == stats[c].bonds and
                    try substructure.hasMatch(scratch, &frags[c], q, .{});
                if (!matches) try kept.append(scratch, c);
            }
            // Everything left matches this pattern: leave it all.
            if (self.options.leave_last and !self.options.skip_if_all_match and kept.items.len == 0) break;
            std.mem.swap(std.ArrayList(u32), &alive, &kept);
        }
        if (alive.items.len == frags.len) return false;
        if (alive.items.len == 0) {
            if (self.options.skip_if_all_match) return false;
            const empty = Mol.init(mol.allocator);
            mol.deinit();
            mol.* = empty;
            return true;
        }
        const keep = try scratch.alloc(bool, mol.numAtoms());
        @memset(keep, false);
        for (alive.items) |c| {
            for (comps.of, keep) |o, *k| k.* = k.* or o == c;
        }
        const out = try keepComponents(mol.allocator, mol, keep);
        mol.deinit();
        mol.* = out;
        return true;
    }
};

// ---------------------------------------------------------------------------
// Clean-up and parents

/// Options of RDKit's `CleanupParameters` that the parts implemented here
/// use, with its defaults.
pub const CleanupOptions = struct {
    /// `preferOrganic`, for the fragment parent.
    prefer_organic: bool = false,
    /// `doCanonical`: see `UnchargeOptions.canonical_order` and
    /// `ReionizeOptions.canonical_order`.
    canonical_order: bool = true,
    /// `maxRestarts` of the normalizer.
    max_restarts: u32 = 200,
    /// The tautomer enumerator's options (`maxTautomers`, `maxTransforms`,
    /// `tautomerRemoveSp3Stereo`, ...).
    tautomer: tautomer_mod.Options = .{},
};

pub const ParentKind = enum { fragment, charge, isotope, stereo, tautomer, super };

/// The whole of RDKit's standardization pipeline in one object: the clean-up
/// `rdMolStandardize.Cleanup` runs and the parent functions built on it,
/// with the compiled patterns they need. Create one and use it for any
/// number of molecules.
///
/// `cleanup` is RDKit's composition (`cleanupInPlace`): explicit hydrogens
/// removed, metals disconnected, functional groups normalized (one place at
/// a time; see `Normalizer.normalizeInPlace`), acids reionized, stereo
/// cleaned up. Each parent runs it first unless `skip_standardize` is set,
/// as RDKit's do.
pub const Standardizer = struct {
    allocator: Allocator,
    uncharger: Uncharger,
    normalizer: Normalizer,
    metal_disconnector: MetalDisconnector,
    reionizer: Reionizer,
    tautomer_enumerator: tautomer_mod.TautomerEnumerator,
    options: CleanupOptions,

    pub fn init(allocator: Allocator, options: CleanupOptions) Allocator.Error!Standardizer {
        var uncharger = try Uncharger.init(allocator);
        errdefer uncharger.deinit();
        var normalizer = try Normalizer.init(allocator);
        errdefer normalizer.deinit();
        normalizer.max_restarts = options.max_restarts;
        var metal = try MetalDisconnector.init(allocator, .{ .canonical_order = options.canonical_order });
        errdefer metal.deinit();
        var reionizer = try Reionizer.init(allocator);
        errdefer reionizer.deinit();
        const enumerator = try tautomer_mod.TautomerEnumerator.init(allocator, options.tautomer);
        return .{
            .allocator = allocator,
            .uncharger = uncharger,
            .normalizer = normalizer,
            .metal_disconnector = metal,
            .reionizer = reionizer,
            .tautomer_enumerator = enumerator,
            .options = options,
        };
    }

    pub fn deinit(self: *Standardizer) void {
        self.uncharger.deinit();
        self.normalizer.deinit();
        self.metal_disconnector.deinit();
        self.reionizer.deinit();
        self.tautomer_enumerator.deinit();
        self.* = undefined;
    }

    /// RDKit: `rdMolStandardize.Cleanup`. The result is owned by
    /// `allocator`.
    pub fn cleanup(self: *const Standardizer, allocator: Allocator, mol: *const Mol) Error!Mol {
        var out = try mol.clone(allocator);
        errdefer out.deinit();
        try self.cleanupInPlace(allocator, &out);
        return out;
    }

    /// `cleanup` on the molecule itself. After an error the molecule is
    /// only good for `deinit`.
    pub fn cleanupInPlace(self: *const Standardizer, allocator: Allocator, mol: *Mol) Error!void {
        try hydrogens.removeHs(mol);
        _ = try self.metal_disconnector.disconnectInPlace(allocator, mol);
        _ = try self.normalizer.normalizeInPlace(allocator, mol);
        _ = try self.reionizer.reionizeInPlace(allocator, mol, .{ .canonical_order = self.options.canonical_order });
        try stereo.cleanup(allocator, mol);
    }

    /// One of RDKit's parents (`FragmentParent`, `ChargeParent`, ...),
    /// owned by `allocator`. With `skip_standardize` the clean-up that
    /// RDKit runs first is left out; the steps after it, which include a
    /// clean-up for the charge, tautomer and super parents, are not.
    pub fn parent(self: *const Standardizer, allocator: Allocator, mol: *const Mol, kind: ParentKind, skip_standardize: bool) Error!Mol {
        var out = try mol.clone(allocator);
        errdefer out.deinit();
        try self.parentInPlace(allocator, &out, kind, skip_standardize);
        return out;
    }

    pub fn parentInPlace(self: *const Standardizer, allocator: Allocator, mol: *Mol, kind: ParentKind, skip_standardize: bool) Error!void {
        if (!skip_standardize) try self.cleanupInPlace(allocator, mol);
        switch (kind) {
            .fragment => try self.largestInPlace(allocator, mol),
            .charge => {
                try self.largestInPlace(allocator, mol);
                _ = try self.uncharger.unchargeInPlace(allocator, mol, .{ .canonical_order = self.options.canonical_order });
                try self.cleanupInPlace(allocator, mol);
            },
            .isotope => try removeIsotopes(allocator, mol),
            .stereo => try removeStereo(mol),
            .tautomer => {
                try self.tautomer_enumerator.canonicalizeInPlace(allocator, mol);
                try self.cleanupInPlace(allocator, mol);
            },
            .super => {
                try self.parentInPlace(allocator, mol, .charge, true);
                try self.parentInPlace(allocator, mol, .isotope, true);
                try self.parentInPlace(allocator, mol, .stereo, true);
                try self.parentInPlace(allocator, mol, .tautomer, true);
                try self.cleanupInPlace(allocator, mol);
            },
        }
    }

    fn largestInPlace(self: *const Standardizer, allocator: Allocator, mol: *Mol) Error!void {
        const largest = try largestFragment(allocator, mol, .{ .prefer_organic = self.options.prefer_organic });
        mol.deinit();
        mol.* = largest;
    }

    /// RDKit: `rdMolStandardize.StandardizeSmiles`: the SMILES read, cleaned
    /// up and written as canonical SMILES, owned by `allocator`. RDKit reads
    /// the SMILES without sanitizing it and lets the clean-up's hydrogen
    /// removal sanitize it; zchem reads it the usual way, which comes to
    /// the same.
    pub fn standardizeSmiles(self: *const Standardizer, allocator: Allocator, smiles: []const u8, options: root.ParseOptions) (Error || root.ParseError)![]u8 {
        var mol = try root.parseSmiles(allocator, smiles, options);
        defer mol.deinit();
        try self.cleanupInPlace(allocator, &mol);
        return smiles_writer.write(allocator, &mol, .{});
    }
};

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

fn expectSmiles(expected: []const u8, mol: *Mol) !void {
    const got = try smiles_writer.write(testing.allocator, mol, .{});
    defer testing.allocator.free(got);
    try testing.expectEqualStrings(expected, got);
}

/// zchem's canonical SMILES of `smiles`, to compare with.
fn canonical(smiles: []const u8) ![]u8 {
    var m = try root.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    return smiles_writer.write(testing.allocator, &m, .{});
}

fn expectSame(expected_smiles: []const u8, mol: *Mol) !void {
    const expected = try canonical(expected_smiles);
    defer testing.allocator.free(expected);
    try expectSmiles(expected, mol);
}

test "fragments are split in the order of their first atom" {
    var m = try root.parseSmiles(testing.allocator, "[Na+].CC(=O)[O-].O.[13CH4].[NH4+:7]", .{});
    defer m.deinit();
    const frags = try fragments(testing.allocator, &m);
    defer freeFragments(testing.allocator, frags);
    try testing.expectEqual(@as(usize, 5), frags.len);
    const expected = [_][]const u8{ "[Na+]", "CC(=O)[O-]", "O", "[13CH4]", "[NH4+:7]" };
    for (frags, expected) |*f, e| try expectSame(e, f);

    var empty = Mol.init(testing.allocator);
    defer empty.deinit();
    const no_frags = try fragments(testing.allocator, &empty);
    defer freeFragments(testing.allocator, no_frags);
    try testing.expectEqual(@as(usize, 0), no_frags.len);
}

test "stereo survives fragment extraction" {
    // A centre and a double bond in the second fragment, written so that
    // ring closures and the other fragment's bonds interleave with theirs,
    // and in several atom orders.
    const cases = [_][2][]const u8{
        .{ "[Na+].C[C@H](N)C(=O)[O-]", "C[C@H](N)C(=O)[O-]" },
        .{ "C[C@H](N)C(=O)[O-].[Na+]", "C[C@H](N)C(=O)[O-]" },
        .{ "Cl.F/C=C/C[C@@H]1CCCN1", "F/C=C/C[C@@H]1CCCN1" },
        .{ "Cl.N1CCC[C@H]1C/C=C/F", "F/C=C/C[C@@H]1CCCN1" },
        // Ring-closure digits open in one fragment and close after another
        // fragment's atoms: bond lists are no longer in bond index order.
        .{ "[C@@H]12CCCN1.O1CC1.C2/C=C/F", "F/C=C/C[C@@H]1CCCN1" },
        .{ "F/C=C\\C[C@]1(C)CC[C@@H](O)C1.OC(=O)C(F)(F)F", "F/C=C\\C[C@]1(C)CC[C@@H](O)C1" },
        .{ "OC(=O)C(F)(F)F.C1[C@H](O)CC[C@@]1(C)C/C=C\\F", "F/C=C\\C[C@]1(C)CC[C@@H](O)C1" },
        .{ "[2H][C@](F)(Cl)Br.[2H]O[2H]", "[2H][C@](F)(Cl)Br" },
        .{ "[Cl-].C[N@+]1(CC)CC[C@H](F)C1", "C[N@+]1(CC)CC[C@H](F)C1" },
    };
    for (cases) |case| {
        errdefer std.debug.print("smiles: {s}\n", .{case[0]});
        var m = try root.parseSmiles(testing.allocator, case[0], .{});
        defer m.deinit();
        var largest = try largestFragment(testing.allocator, &m, .{});
        defer largest.deinit();
        try expectSame(case[1], &largest);

        // The pieces put side by side are the molecule again.
        const whole = try smiles_writer.write(testing.allocator, &m, .{});
        defer testing.allocator.free(whole);
        const frags = try fragments(testing.allocator, &m);
        defer freeFragments(testing.allocator, frags);
        var joined: std.ArrayList(u8) = .empty;
        defer joined.deinit(testing.allocator);
        for (frags, 0..) |*f, i| {
            if (i > 0) try joined.append(testing.allocator, '.');
            const s = try smiles_writer.write(testing.allocator, f, .{});
            defer testing.allocator.free(s);
            try joined.appendSlice(testing.allocator, s);
        }
        const rejoined = try canonical(joined.items);
        defer testing.allocator.free(rejoined);
        try testing.expectEqualStrings(whole, rejoined);
    }
}

test "fragments keep their coordinates" {
    var m = try root.parseSmiles(testing.allocator, "[Na+].CO", .{});
    defer m.deinit();
    try m.setCoords(&.{ .{ 9, 9, 9 }, .{ 0, 0, 0 }, .{ 1.4, 0, 0.5 } }, true);
    var largest = try largestFragment(testing.allocator, &m, .{});
    defer largest.deinit();
    try testing.expectEqual(@as(u32, 2), largest.numAtoms());
    try testing.expect(largest.coords_3d);
    try testing.expectEqual(@as(f64, 1.4), largest.coords.?[1][0]);
}

test "largest fragment follows RDKit's order of criteria" {
    const Case = struct { in: []const u8, out: []const u8, options: LargestFragmentOptions = .{} };
    const cases = [_]Case{
        .{ .in = "CC(=O)[O-].[Na+]", .out = "CC(=O)[O-]" },
        .{ .in = "c1ccccc1", .out = "c1ccccc1" },
        // Hydrogens count: ammonium (5 atoms) beats chloride and bromide.
        .{ .in = "[Br-].[NH4+]", .out = "[NH4+]" },
        .{ .in = "[Br-].[NH4+]", .out = "[Br-]", .options = .{ .heavy_atoms_only = true } },
        // Equal count: the heavier one.
        .{ .in = "[Cl-].[Br-]", .out = "[Br-]" },
        .{ .in = "C.[13CH4]", .out = "[13CH4]" },
        // The charge enters the weight with a negative sign.
        .{ .in = "[Fe+2].[Fe+3]", .out = "[Fe+2]" },
        // Weight before count when asked, and organic before everything.
        .{ .in = "CCCC.[Pt]", .out = "CCCC" },
        .{ .in = "CCCC.[Pt]", .out = "[Pt]", .options = .{ .use_atom_count = false } },
        .{ .in = "CCCC.[Pt]", .out = "CCCC", .options = .{ .use_atom_count = false, .prefer_organic = true } },
        .{ .in = "O=S(=O)(O)O.C", .out = "O=S(=O)(O)O" },
        .{ .in = "O=S(=O)(O)O.C", .out = "C", .options = .{ .prefer_organic = true } },
        .{ .in = "C.O=S(=O)(O)O", .out = "C", .options = .{ .prefer_organic = true } },
        .{ .in = "O.O=S(=O)(O)O", .out = "O=S(=O)(O)O", .options = .{ .prefer_organic = true } },
        // Isomers tie on count and weight; the SMILES decides, whichever
        // comes first in the input.
        .{ .in = "CCO.COC", .out = "CCO" },
        .{ .in = "COC.CCO", .out = "CCO" },
        .{ .in = "CCO.CCO", .out = "CCO" },
    };
    for (cases) |case| {
        errdefer std.debug.print("smiles: {s}\n", .{case.in});
        var m = try root.parseSmiles(testing.allocator, case.in, .{});
        defer m.deinit();
        var largest = try largestFragment(testing.allocator, &m, case.options);
        defer largest.deinit();
        try expectSame(case.out, &largest);
    }
}

const UnchargeCase = struct { in: []const u8, out: []const u8 };

fn expectUncharged(uncharger: *const Uncharger, cases: []const UnchargeCase, options: UnchargeOptions) !void {
    for (cases) |case| {
        errdefer std.debug.print("smiles: {s}\n", .{case.in});
        var m = try root.parseSmiles(testing.allocator, case.in, .{});
        defer m.deinit();
        var out = try uncharger.uncharge(testing.allocator, &m, options);
        defer out.deinit();
        try expectSame(case.out, &out);
    }
}

// Expected values are RDKit 2026.09.2's (`Uncharger().uncharge`), except
// where noted.
test "uncharger" {
    var uncharger = try Uncharger.init(testing.allocator);
    defer uncharger.deinit();
    try expectUncharged(&uncharger, &.{
        .{ .in = "CCO", .out = "CCO" },
        .{ .in = "CC(=O)[O-]", .out = "CC(=O)O" },
        .{ .in = "C[NH3+]", .out = "CN" },
        .{ .in = "[NH3+]CC(=O)[O-]", .out = "NCC(=O)O" },
        .{ .in = "[NH3+]CC[O-]", .out = "NCCO" },
        .{ .in = "CC[O-].[NH4+]", .out = "CCO.N" },
        .{ .in = "[NH4+].[NH4+].[O-]C(=O)CCC(=O)[O-]", .out = "N.N.OC(=O)CCC(=O)O" },
        .{ .in = "c1cc[nH+]cc1", .out = "c1ccncc1" },
        .{ .in = "c1cc[n-]c1", .out = "c1cc[nH]c1" },
        .{ .in = "c1nn[n-]n1", .out = "c1nn[nH]n1" },
        .{ .in = "C[N-]C", .out = "CNC" },
        .{ .in = "[OH-]", .out = "O" },
        .{ .in = "[OH3+]", .out = "O" },
        .{ .in = "[Cl-]", .out = "Cl" },
        .{ .in = "[H-]", .out = "[HH]" },
        .{ .in = "[CH3-]", .out = "C" },
        .{ .in = "C[PH+](C)C", .out = "CP(C)C" },
        .{ .in = "Cl[I-]Cl", .out = "Cl[IH]Cl" },
        // Charge-separated groups stay.
        .{ .in = "C[N+](=O)[O-]", .out = "C[N+](=O)[O-]" },
        .{ .in = "C[N+](C)(C)[O-]", .out = "C[N+](C)(C)[O-]" },
        .{ .in = "C[S+](C)[O-]", .out = "C[S+](C)[O-]" },
        .{ .in = "C[NH2+][O-]", .out = "C[NH2+][O-]" },
        .{ .in = "C[NH+]([O-])[O-]", .out = "C[NH+]([O-])[O-]" },
        // Acids next to a positive atom: one anion per positive charge stays.
        .{ .in = "[O-][N+](=O)[O-]", .out = "O[N+](=O)[O-]" },
        .{ .in = "[O-][Cl+3]([O-])([O-])[O-]", .out = "O[Cl+3]([O-])([O-])[O-]" },
        .{ .in = "[O-]S(=O)(=O)[O-]", .out = "OS(=O)(=O)O" },
        .{ .in = "OP(=O)([O-])[O-]", .out = "OP(=O)(O)O" },
        // Only single negative charges are touched.
        .{ .in = "[O-2]", .out = "[O-2]" },
        .{ .in = "[S-2]", .out = "[S-2]" },
        // Cations without a hydrogen stay, and keep their counter-ions.
        .{ .in = "C[N+](C)(C)C", .out = "C[N+](C)(C)C" },
        .{ .in = "C[O+](C)C", .out = "C[O+](C)C" },
        .{ .in = "[H+]", .out = "[H+]" },
        .{ .in = "[Na+].[Cl-]", .out = "[Na+].[Cl-]" },
        .{ .in = "[Ca+2].CC(=O)[O-].CC(=O)[O-]", .out = "[Ca+2].CC(=O)[O-].CC(=O)[O-]" },
        .{ .in = "C[N+](C)(C)CC(=O)[O-]", .out = "C[N+](C)(C)CC(=O)[O-]" },
        .{ .in = "[O-]c1ccccc1[N+](C)(C)C", .out = "[O-]c1ccccc1[N+](C)(C)C" },
        // One anion balances the cation, the other is protonated. Here the
        // two are equivalent, so there is nothing to choose.
        .{ .in = "C[n+]1ccccc1.[O-]C(=O)CC(=O)[O-]", .out = "C[n+]1ccccc1.[O-]C(=O)CC(=O)O" },
        // More fixed positive charge than anions: all anions go (RDKit's
        // counting, kept).
        .{ .in = "[Fe+3].CC(=O)[O-]", .out = "[Fe+3].CC(=O)O" },
        .{ .in = "C[N+](C)(C)CC(C(=O)[O-])C[N+](C)(C)C", .out = "C[N+](C)(C)CC(C(=O)O)C[N+](C)(C)C" },
        // Hydrides: boron and aluminium give one up, carbon takes one.
        .{ .in = "[BH4-]", .out = "B" },
        .{ .in = "[AlH4-]", .out = "[AlH3]" },
        .{ .in = "F[B-](F)(F)F", .out = "F[B-](F)(F)F" },
        .{ .in = "C[CH+]C", .out = "CCC" },
        .{ .in = "C[C-]=O", .out = "CC=O" },
    }, .{});
}

test "uncharger: anions whose neutral form has no valid valence stay" {
    // RDKit returns `F[PH](F)(F)(F)(F)F` and `C[SiH](C)(C)(C)C`, which it
    // cannot read back.
    var uncharger = try Uncharger.init(testing.allocator);
    defer uncharger.deinit();
    try expectUncharged(&uncharger, &.{
        .{ .in = "F[P-](F)(F)(F)(F)F", .out = "F[P-](F)(F)(F)(F)F" },
        .{ .in = "F[As-](F)(F)(F)(F)F", .out = "F[As-](F)(F)(F)(F)F" },
        .{ .in = "C[Si-](C)(C)(C)C", .out = "C[Si-](C)(C)(C)C" },
        .{ .in = "F[P-](F)(F)(F)(F)F.C[NH3+]", .out = "F[P-](F)(F)(F)(F)F.C[NH3+]" },
        .{ .in = "F[P-](F)(F)(F)(F)F.[NH3+]CC(=O)[O-]", .out = "F[P-](F)(F)(F)(F)F.[NH3+]CC(=O)O" },
    }, .{});
    try expectUncharged(&uncharger, &.{
        .{ .in = "F[P-](F)(F)(F)(F)F.C[NH3+]", .out = "F[P-](F)(F)(F)(F)F.CN" },
    }, .{ .force = true });
}

test "uncharger: rings that stop being aromatic" {
    // RDKit's uncharger does not sanitize what it returns: the aromatic
    // flags stay, and the SMILES of its results, `c1cccc1` and `c1cccccc1`,
    // cannot be read. After `SanitizeMol` they are these molecules.
    var uncharger = try Uncharger.init(testing.allocator);
    defer uncharger.deinit();
    try expectUncharged(&uncharger, &.{
        .{ .in = "c1ccc[cH-]1", .out = "C1=CC=CC1" },
        .{ .in = "c1ccc[cH+]cc1", .out = "C1=CC=CCC=C1" },
    }, .{});
}

test "uncharger options" {
    var uncharger = try Uncharger.init(testing.allocator);
    defer uncharger.deinit();
    try expectUncharged(&uncharger, &.{
        .{ .in = "C[N+](C)(C)CC(=O)[O-]", .out = "C[N+](C)(C)CC(=O)O" },
        .{ .in = "[Na+].[Cl-]", .out = "[Na+].Cl" },
        .{ .in = "[O-]c1ccccc1[N+](C)(C)C", .out = "Oc1ccccc1[N+](C)(C)C" },
        .{ .in = "[Ca+2].CC(=O)[O-].CC(=O)[O-]", .out = "[Ca+2].CC(=O)O.CC(=O)O" },
        .{ .in = "C[NH+]([O-])[O-]", .out = "CN([O-])[O-]" },
        .{ .in = "[NH3+]CC(=O)[O-]", .out = "NCC(=O)O" },
    }, .{ .force = true });
    try expectUncharged(&uncharger, &.{
        .{ .in = "[BH4-]", .out = "[BH4-]" },
        .{ .in = "[AlH4-]", .out = "[AlH4-]" },
        .{ .in = "C[CH+]C", .out = "C[CH+]C" },
        .{ .in = "c1ccc[cH+]cc1", .out = "c1ccc[cH+]cc1" },
        .{ .in = "[NH3+]CC(=O)[O-]", .out = "NCC(=O)O" },
        .{ .in = "[CH3-]", .out = "C" },
    }, .{ .protonation_only = true });
}

test "uncharger: the anion that stays does not depend on atom order" {
    var uncharger = try Uncharger.init(testing.allocator);
    defer uncharger.deinit();
    // Two different carboxylates and one quaternary nitrogen: one stays
    // charged. Which one follows from zchem's canonical ranks (here it is
    // the one RDKit keeps too, the one nearer the nitrogen); it must be the
    // same however the molecule is written.
    const spellings = [_][]const u8{
        "C[N+](C)(C)CC(C(=O)[O-])CCC(=O)[O-]",
        "[O-]C(=O)CCC(C(=O)[O-])C[N+](C)(C)C",
        "C(CC(=O)[O-])C(C[N+](C)(C)C)C([O-])=O",
    };
    var first: ?[]u8 = null;
    defer if (first) |f| testing.allocator.free(f);
    for (spellings) |smiles| {
        var m = try root.parseSmiles(testing.allocator, smiles, .{});
        defer m.deinit();
        var out = try uncharger.uncharge(testing.allocator, &m, .{});
        defer out.deinit();
        const got = try smiles_writer.write(testing.allocator, &out, .{});
        if (first) |f| {
            defer testing.allocator.free(got);
            try testing.expectEqualStrings(f, got);
        } else first = got;
        var charges: i32 = 0;
        var negative: u32 = 0;
        for (out.atoms.items) |a| {
            charges += a.formal_charge;
            negative += @intFromBool(a.formal_charge < 0);
        }
        try testing.expectEqual(@as(i32, 0), charges);
        try testing.expectEqual(@as(u32, 1), negative);
    }
    // In input order the first one written is protonated.
    try expectUncharged(&uncharger, &.{
        .{ .in = spellings[0], .out = "C[N+](C)(C)CC(C(=O)O)CCC(=O)[O-]" },
        .{ .in = spellings[1], .out = "C[N+](C)(C)CC(C(=O)[O-])CCC(=O)O" },
    }, .{ .canonical_order = false });
}

test "uncharger: the cation that stays does not depend on atom order" {
    var uncharger = try Uncharger.init(testing.allocator);
    defer uncharger.deinit();
    // Two ammonium groups and a tetrafluoroborate, which keeps its charge:
    // the net charge is gone after one proton.
    const spellings = [_][]const u8{
        "[NH3+]CCC[NH2+]C.F[B-](F)(F)F",
        "C[NH2+]CCC[NH3+].F[B-](F)(F)F",
        "F[B-](F)(F)F.C(C[NH3+])C[NH2+]C",
    };
    var first: ?[]u8 = null;
    defer if (first) |f| testing.allocator.free(f);
    for (spellings) |smiles| {
        var m = try root.parseSmiles(testing.allocator, smiles, .{});
        defer m.deinit();
        var out = try uncharger.uncharge(testing.allocator, &m, .{});
        defer out.deinit();
        const got = try smiles_writer.write(testing.allocator, &out, .{});
        if (first) |f| {
            defer testing.allocator.free(got);
            try testing.expectEqualStrings(f, got);
        } else first = got;
    }
    // In input order, as RDKit does it, the first one written goes.
    try expectUncharged(&uncharger, &.{
        .{ .in = spellings[0], .out = "NCCC[NH2+]C.F[B-](F)(F)F" },
        .{ .in = spellings[1], .out = "CNCCC[NH3+].F[B-](F)(F)F" },
    }, .{ .canonical_order = false });
}

test "uncharger keeps stereo that is still there" {
    var uncharger = try Uncharger.init(testing.allocator);
    defer uncharger.deinit();
    try expectUncharged(&uncharger, &.{
        .{ .in = "[NH3+][C@@H](C)C(=O)[O-]", .out = "N[C@@H](C)C(=O)O" },
        .{ .in = "[O-]C(=O)/C=C/C(=O)[O-]", .out = "OC(=O)/C=C/C(=O)O" },
        .{ .in = "[O-]C(=O)/C=C\\C[NH+]1CCC[C@H]1C", .out = "OC(=O)/C=C\\CN1CCC[C@H]1C" },
        // A protonated amine is a centre, the amine is not.
        .{ .in = "C[N@H+](CC)C(C)C", .out = "CN(CC)C(C)C" },
        // A carbanion centre that gets a second hydrogen is none.
        .{ .in = "C[C@H-]CC", .out = "CCCC" },
        // A phosphine is one, with the lone pair where the hydrogen was.
        .{ .in = "C[P@H+](CC)c1ccccc1", .out = "C[P@](CC)c1ccccc1" },
        .{ .in = "c1ccccc1[P@@H+](CC)C", .out = "C[P@](CC)c1ccccc1" },
    }, .{});
}

test "uncharger leaves the hydrogens as a reader would" {
    var uncharger = try Uncharger.init(testing.allocator);
    defer uncharger.deinit();
    var m = try root.parseSmiles(testing.allocator, "[NH3+]CC(=O)[O-].c1cc[n-]c1", .{});
    defer m.deinit();
    var out = try uncharger.uncharge(testing.allocator, &m, .{});
    defer out.deinit();
    var reference = try root.parseSmiles(testing.allocator, "NCC(=O)O.c1cc[nH]c1", .{});
    defer reference.deinit();
    for (out.atoms.items, reference.atoms.items) |a, r| {
        try testing.expectEqual(r.explicit_hs, a.explicit_hs);
        try testing.expectEqual(r.implicit_hs, a.implicit_hs);
        try testing.expectEqual(r.no_implicit, a.no_implicit);
        try testing.expectEqual(r.formal_charge, a.formal_charge);
    }
    // The input is not touched.
    try expectSame("[NH3+]CC(=O)[O-].c1cc[n-]c1", &m);
}

test "parents" {
    var uncharger = try Uncharger.init(testing.allocator);
    defer uncharger.deinit();
    const Case = struct { in: []const u8, fragment: []const u8, charge: []const u8, options: ParentOptions = .{} };
    const cases = [_]Case{
        .{ .in = "[Na+].CC(=O)[O-]", .fragment = "CC(=O)[O-]", .charge = "CC(=O)O" },
        .{ .in = "Cl.C[C@H]([NH3+])C(=O)[O-]", .fragment = "C[C@H]([NH3+])C(=O)[O-]", .charge = "C[C@H](N)C(=O)O" },
        .{ .in = "[Cl-].C[N+](C)(C)C", .fragment = "C[N+](C)(C)C", .charge = "C[N+](C)(C)C" },
        // Hydrogens count as atoms: ethylamine (10) beats trifluoroacetic
        // acid (8).
        .{ .in = "OC(=O)C(F)(F)F.CCN", .fragment = "CCN", .charge = "CCN" },
        .{ .in = "[O-]C(=O)C(F)(F)F.CC(C)(C)c1ccccc1[NH3+]", .fragment = "CC(C)(C)c1ccccc1[NH3+]", .charge = "CC(C)(C)c1ccccc1N" },
        .{ .in = "[O-]P(=O)(O)OP(=O)(O)O.C[NH3+]", .fragment = "[O-]P(=O)(O)OP(=O)(O)O", .charge = "OP(=O)(O)OP(=O)(O)O" },
        .{
            .in = "[O-]P(=O)(O)OP(=O)(O)O.C[NH3+]",
            .fragment = "C[NH3+]",
            .charge = "CN",
            .options = .{ .prefer_organic = true },
        },
    };
    for (cases) |case| {
        errdefer std.debug.print("smiles: {s}\n", .{case.in});
        var m = try root.parseSmiles(testing.allocator, case.in, .{});
        defer m.deinit();
        var fp = try fragmentParent(testing.allocator, &m, case.options);
        defer fp.deinit();
        try expectSame(case.fragment, &fp);
        var cp = try chargeParent(&uncharger, testing.allocator, &m, case.options);
        defer cp.deinit();
        try expectSame(case.charge, &cp);
    }
}

test "removing stereo, isotopes and atom maps" {
    const a = testing.allocator;
    {
        var m = try root.parseSmiles(a, "C[C@H](N)C(=O)O.F/C=C/F.[H]/C(C)=C/F", .{});
        defer m.deinit();
        try removeStereo(&m);
        try expectSame("CC(N)C(=O)O.FC=CF.CC=CF", &m);
        // The hydrogen that carried the mark is a count again.
        for (m.atoms.items) |atom| try testing.expect(atom.atomic_num != 1);
    }
    {
        var m = try root.parseSmiles(a, "[13CH3][C@H](N)C(=O)O.[2H]O[2H].[2H][C@H](C)F.C[C@H]([13CH3])O", .{});
        defer m.deinit();
        try removeIsotopes(a, &m);
        // The first centre does not depend on the labels; the others do.
        try expectSame("C[C@H](N)C(=O)O.O.CCF.CC(C)O", &m);
        for (m.atoms.items) |atom| try testing.expect(atom.atomic_num != 1);
    }
    {
        var m = try root.parseSmiles(a, "[CH3:1][C@H](N)C(=O)[OH:2].[H:3]C.[CH3:4][C@H]([CH3:5])O", .{});
        defer m.deinit();
        try clearAtomMaps(a, &m);
        try expectSame("C[C@H](N)C(=O)O.C.CC(C)O", &m);
        for (m.atoms.items) |atom| try testing.expect(atom.atomic_num != 1 and atom.atom_map == 0);
    }
    {
        // Nothing to remove: nothing changes.
        var m = try root.parseSmiles(a, "C[C@H](N)C(=O)O", .{});
        defer m.deinit();
        try removeIsotopes(a, &m);
        try clearAtomMaps(a, &m);
        try expectSame("C[C@H](N)C(=O)O", &m);
    }
}

fn expectNormalized(normalizer: *const Normalizer, input: []const u8, expected: []const u8) !void {
    const a = testing.allocator;
    var m = try root.parseSmiles(a, input, .{});
    defer m.deinit();
    var out = try normalizer.normalize(a, &m);
    defer out.deinit();
    errdefer std.debug.print("normalizing {s}\n", .{input});
    try expectSame(expected, &out);
}

test "normalizer: RDKit's default transforms" {
    var normalizer = try Normalizer.init(testing.allocator);
    defer normalizer.deinit();
    const cases = [_][2][]const u8{
        // Sulfoxides are charge separated, sulfones are not.
        .{ "CS(=O)C", "C[S+](C)[O-]" },
        .{ "C[S+2]([O-])([O-])C", "CS(C)(=O)=O" },
        .{ "CS(C)(=O)=O", "CS(C)(=O)=O" },
        .{ "c1ccn(=O)cc1", "[O-][n+]1ccccc1" },
        // The reader already charge-separates these two.
        .{ "CN(=O)=O", "C[N+]([O-])=O" },
        .{ "CN=N#N", "CN=[N+]=[N-]" },
        // Phosphorus with two anionic oxygens, not with one.
        .{ "C[P+](C)([O-])[O-]", "CP(C)(=O)[O-]" },
        .{ "C[P+](C)(C)[O-]", "C[P+](C)(C)[O-]" },
        // Carbocations next to nitrogen.
        .{ "C[C+](N)N", "CC(N)=[NH2+]" },
        // Charges three and five atoms apart are recombined.
        .{ "[O-]C=[NH+]C", "CNC=O" },
        .{ "[O-]C=CC=[NH+]C", "CNC=CC=O" },
        .{ "[O-]c1cccc[n+]1C", "Cn1ccccc1=O" },
        // The second iminium has no anion left to recombine with.
        .{ "[O-]C(C=[NH+]C)=[NH+]C", "CNC(=O)C=[NH+]C" },
        // A conjugated cation moves to the nitrogen that has a hydrogen.
        .{ "CN(C)C=[N+](C)C", "CN(C)C=[N+](C)C" },
        .{ "NC=[N+](C)C", "CN(C)C=[NH2+]" },
        // Nothing to do.
        .{ "CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Oc1ccccc1C(=O)O" },
        .{ "[NH2+]=Cc1ccc[nH]1", "[NH2+]=Cc1ccc[nH]1" },
    };
    for (cases) |c| try expectNormalized(&normalizer, c[0], c[1]);
}

test "normalizer: fragments, stereo, repeated groups" {
    var normalizer = try Normalizer.init(testing.allocator);
    defer normalizer.deinit();
    // Each fragment on its own.
    try expectNormalized(&normalizer, "CC(=O)[O-].CS(=O)C.[Na+]", "CC(=O)[O-].C[S+](C)[O-].[Na+]");
    // The same group twice: the transform is applied until it no longer fits.
    try expectNormalized(&normalizer, "CS(=O)CCS(C)=O", "C[S+]([O-])CC[S+](C)[O-]");
    // Stereo at and next to the group stays.
    try expectNormalized(&normalizer, "C[S@](=O)CC", "CC[S@+](C)[O-]");
    try expectNormalized(&normalizer, "C[C@H](N)CS(C)=O", "C[C@H](N)C[S+](C)[O-]");
    // The double bond moves; the new one has no configuration.
    try expectNormalized(&normalizer, "[O-]/C=C/C=[N+](C)C", "CN(C)C=CC=O");

    // An empty molecule stays empty.
    var empty = Mol.init(testing.allocator);
    defer empty.deinit();
    var out = try normalizer.normalize(testing.allocator, &empty);
    defer out.deinit();
    try testing.expectEqual(@as(u32, 0), out.numAtoms());
}

test "normalizer: own transforms" {
    const a = testing.allocator;
    var normalizer = try Normalizer.initWith(a, &.{
        .{ .name = "thiol to alcohol", .smarts = "[C:1][SH]>>[C:1]O" },
        .{ .name = "enol to ketone", .smarts = "[C:1]=[C:2][OH:3]>>[C:1][C:2]=[O:3]" },
    }, null);
    defer normalizer.deinit();
    try expectNormalized(&normalizer, "SCC=C(S)C", "CC(=O)CCO");

    var failed: usize = 99;
    try testing.expectError(error.InvalidTransform, Normalizer.initWith(a, &.{
        .{ .name = "fine", .smarts = "[C:1][SH]>>[C:1]O" },
        .{ .name = "two reactants", .smarts = "[C:1].[O:2]>>[C:1][O:2]" },
    }, &failed));
    try testing.expectEqual(@as(usize, 1), failed);
    try testing.expectError(error.InvalidTransform, Normalizer.initWith(a, &.{.{ .name = "not a reaction", .smarts = "CC" }}, null));

    // A transform that undoes another one does not loop: a product that
    // was seen before is not taken again.
    var loop = try Normalizer.initWith(a, &.{
        .{ .name = "there", .smarts = "[C:1][OH]>>[C:1]S" },
        .{ .name = "back", .smarts = "[C:1][SH]>>[C:1]O" },
    }, null);
    defer loop.deinit();
    try expectNormalized(&loop, "CCO", "CCO");
}

fn expectOp(input: []const u8, expected: []const u8, out: *Mol) !void {
    errdefer std.debug.print("input: {s}\n", .{input});
    try expectSame(expected, out);
}

// Expected values are RDKit 2026.09.2's (`MetalDisconnector().Disconnect`,
// sanitized).
test "metal disconnector" {
    const a = testing.allocator;
    var md = try MetalDisconnector.init(a, .{});
    defer md.deinit();
    const cases = [_][2][]const u8{
        .{ "[Na]OC(=O)C", "CC(=O)[O-].[Na+]" },
        .{ "CC(=O)O[Zn]OC(C)=O", "CC(=O)[O-].CC(=O)[O-].[Zn+2]" },
        .{ "[Cu]Cl", "[Cl-].[Cu+]" },
        // Aromatic carbon stays bonded; the amide nitrogen and chlorides go.
        .{ "c1ccccc1[Pt](Cl)(Cl)N", "[Cl-].[Cl-].[NH2-].[Pt+3][c]1ccccc1" },
        // Grignard reagents and alkyl lithium stay without split_grignards.
        .{ "C[Mg]Br", "[CH3][Mg][Br]" },
        .{ "CCC[Li]", "[Li][CH2]CC" },
        // Dative bonds move no charge.
        .{ "N->[Pt](<-N)(Cl)Cl", "N.N.[Cl-].[Cl-].[Pt+2]" },
        // Mercury keeps its bonds to S and C.
        .{ "CS[Hg]C", "C[S][Hg][CH3]" },
        .{ "C=C[Al](C)C", "C=C.[AlH+2].[CH3-].[CH3-]" },
        // An acyl: no negative charge on sp2 carbon.
        .{ "CC(=O)[Fe]", "CC=O.[Fe]" },
        .{ "O=[Mo](=O)(O)O", "[Mo+6].[O-2].[O-2].[OH-].[OH-]" },
        .{ "[O-][Na+]", "[Na+].[O-2]" },
        .{ "CCO", "CCO" },
    };
    for (cases) |c| {
        var m = try root.parseSmiles(a, c[0], .{});
        defer m.deinit();
        var out = try md.disconnect(a, &m);
        defer out.deinit();
        try expectOp(c[0], c[1], &out);
    }

    var split = try MetalDisconnector.init(a, .{ .split_grignards = true, .split_aromatic_c = true });
    defer split.deinit();
    const split_cases = [_][2][]const u8{
        .{ "C[Mg]Br", "[Br-].[CH3-].[Mg+2]" },
        .{ "CCC[Li]", "[CH2-]CC.[Li+]" },
        // No negative charge on sp2 carbon: the ring gets back its hydrogen.
        .{ "c1ccccc1[Pt](Cl)(Cl)N", "[Cl-].[Cl-].[NH2-].[Pt+3].c1ccccc1" },
    };
    for (split_cases) |c| {
        var m = try root.parseSmiles(a, c[0], .{});
        defer m.deinit();
        var out = try split.disconnect(a, &m);
        defer out.deinit();
        try expectOp(c[0], c[1], &out);
    }

    var keep = try MetalDisconnector.init(a, .{ .adjust_charges = false });
    defer keep.deinit();
    var m = try root.parseSmiles(a, "[Na]OC(=O)C", .{});
    defer m.deinit();
    var out = try keep.disconnect(a, &m);
    defer out.deinit();
    try expectOp("[Na]OC(=O)C", "CC(=O)O.[Na]", &out);
}

test "metal disconnector keeps stereo" {
    const a = testing.allocator;
    var md = try MetalDisconnector.init(a, .{});
    defer md.deinit();
    // RDKit: `CC[C@H](C)[O-].[Na+] |&1:2|`.
    var m = try root.parseSmiles(a, "C[C@H](O[Na])CC |&1:1|", .{});
    defer m.deinit();
    var out = try md.disconnect(a, &m);
    defer out.deinit();
    try expectSame("C[C@H]([O-])CC.[Na+]", &out);
    try testing.expectEqual(@as(usize, 1), out.stereo_groups.items.len);
    try testing.expectEqual(mol_mod.StereoGroupKind.@"and", out.stereo_groups.items[0].kind);
}

// Expected values are RDKit's (`Reionizer().reionize`, sanitized).
test "reionizer" {
    const a = testing.allocator;
    var reionizer = try Reionizer.init(a);
    defer reionizer.deinit();
    const cases = [_][2][]const u8{
        // The proton goes to the weaker acid.
        .{ "C1=CC=CC=C1C(=O)O.[O-]c1ccccc1", "O=C([O-])c1ccccc1.Oc1ccccc1" },
        .{ "[O-]S(=O)(=O)c1ccccc1.OC(=O)C", "CC(=O)O.O=S(=O)([O-])c1ccccc1" },
        .{ "[O-]c1ccc(C(=O)O)cc1", "O=C([O-])c1ccc(O)cc1" },
        .{ "OC(=O)C[O-]", "O=C([O-])CO" },
        .{ "C[O-].c1ccccc1O", "CO.[O-]c1ccccc1" },
        .{ "OP(=O)(O)O.CC(=O)[O-]", "CC(=O)O.O=P([O-])(O)O" },
        .{ "[NH-]S(=O)(=O)c1ccccc1.OCC(=O)O", "NS(=O)(=O)c1ccccc1.O=C([O-])CO" },
        .{ "[n-]1ccnc1.OC(=O)C", "CC(=O)[O-].c1c[nH]cn1" },
        // Charge corrections, balanced by ionizing the strongest acid.
        .{ "[Na].O=C(O)c1ccccc1", "O=C([O-])c1ccccc1.[Na+]" },
        .{ "[Mg].[Cl].OC(=O)CCC(=O)O", "O=C([O-])CCC(=O)O.[Cl-].[Mg+2]" },
        .{ "[Cl].CN", "CN.[Cl-]" },
        // Nothing to do.
        .{ "C(=O)[O-].C(=O)O", "O=CO.O=C[O-]" },
        .{ "CCO", "CCO" },
    };
    for (cases) |c| {
        var m = try root.parseSmiles(a, c[0], .{});
        defer m.deinit();
        var out = try reionizer.reionize(a, &m, .{});
        defer out.deinit();
        try expectOp(c[0], c[1], &out);
    }
}

test "reionizer: the acid that gives up its proton does not depend on atom order" {
    const a = testing.allocator;
    var reionizer = try Reionizer.init(a);
    defer reionizer.deinit();
    const spellings = [_][]const u8{
        "OC(=O)CCCC(=O)O.[O-]c1ccccc1",
        "[O-]c1ccccc1.OC(=O)CCCC(O)=O",
        "c1ccc([O-])cc1.C(CC(=O)O)CC(=O)O",
    };
    var first: ?[]u8 = null;
    defer if (first) |f| a.free(f);
    for (spellings) |smiles| {
        var m = try root.parseSmiles(a, smiles, .{});
        defer m.deinit();
        var out = try reionizer.reionize(a, &m, .{});
        defer out.deinit();
        try expectOp(smiles, "O=C([O-])CCCC(=O)O.Oc1ccccc1", &out);
        const got = try smiles_writer.write(a, &out, .{});
        if (first) |f| {
            defer a.free(got);
            try testing.expectEqualStrings(f, got);
        } else first = got;
    }
}

test "clean-up of three equal chelates does not depend on atom order" {
    // UW8, titanium tris(citrate): after disconnection three equal citrates
    // swap protons; which acid gives to which base is decided on one
    // canonical numbering.
    const a = testing.allocator;
    var s = try Standardizer.init(a, .{});
    defer s.deinit();
    const smiles = "C(C(=O)O)C1(C(=O)O[Ti]23(O1)(OC(=O)C(O2)(CC(=O)O)CC(=O)O)OC(=O)C(O3)(CC(=O)O)CC(=O)O)CC(=O)O";
    var m = try root.parseSmiles(a, smiles, .{});
    defer m.deinit();
    var first: ?[]u8 = null;
    defer if (first) |f| a.free(f);
    for (0..6) |seed| {
        const shuffled = try smiles_writer.write(a, &m, .{ .shuffle_seed = seed + 1 });
        defer a.free(shuffled);
        var input = try root.parseSmiles(a, shuffled, .{});
        defer input.deinit();
        var out = try s.cleanup(a, &input);
        defer out.deinit();
        const got = try smiles_writer.write(a, &out, .{});
        if (first) |f| {
            defer a.free(got);
            try testing.expectEqualStrings(f, got);
        } else first = got;
    }
}

// Expected values are RDKit's (`FragmentRemover().remove` with
// `leave_last` and `skip_if_all_match` as given).
test "fragment remover" {
    const a = testing.allocator;
    const Case = struct { in: []const u8, out: []const u8, no_leave: []const u8, skip: []const u8 };
    const cases = [_]Case{
        .{ .in = "CN(C)C.Cl", .out = "CN(C)C", .no_leave = "CN(C)C", .skip = "CN(C)C" },
        // Everything matches: the last pattern's fragments stay, or nothing.
        .{ .in = "[Na+].[Cl-]", .out = "[Na+]", .no_leave = "", .skip = "[Na+].[Cl-]" },
        .{ .in = "c1ccccc1.O", .out = "c1ccccc1", .no_leave = "", .skip = "c1ccccc1.O" },
        .{ .in = "C1CCOC1.[H+].CCO", .out = "C1CCOC1", .no_leave = "", .skip = "C1CCOC1.[H+].CCO" },
        .{ .in = "Cl.Cl.Cl", .out = "Cl.Cl.Cl", .no_leave = "", .skip = "Cl.Cl.Cl" },
        // Aromatic pyridine does not match the Kekule pattern.
        .{ .in = "CC(=O)O.c1ccncc1", .out = "c1ccncc1", .no_leave = "c1ccncc1", .skip = "c1ccncc1" },
        .{ .in = "CC(=O)[O-].[Na+].OC(=O)C(F)(F)F", .out = "CC(=O)[O-]", .no_leave = "", .skip = "CC(=O)[O-].[Na+].OC(=O)C(F)(F)F" },
        .{ .in = "C[C@H](N)C(=O)O.Cl", .out = "C[C@H](N)C(=O)O", .no_leave = "C[C@H](N)C(=O)O", .skip = "C[C@H](N)C(=O)O" },
        .{ .in = "Cc1ccccc1.Cc1ccccc1C", .out = "Cc1ccccc1C", .no_leave = "", .skip = "Cc1ccccc1.Cc1ccccc1C" },
    };
    var r1 = try FragmentRemover.init(a, .{});
    defer r1.deinit();
    var r2 = try FragmentRemover.init(a, .{ .leave_last = false });
    defer r2.deinit();
    var r3 = try FragmentRemover.init(a, .{ .skip_if_all_match = true });
    defer r3.deinit();
    for (cases) |c| {
        var m = try root.parseSmiles(a, c.in, .{});
        defer m.deinit();
        for ([_]*const FragmentRemover{ &r1, &r2, &r3 }, [_][]const u8{ c.out, c.no_leave, c.skip }) |r, expected| {
            var out = try r.remove(a, &m);
            defer out.deinit();
            if (expected.len == 0) {
                try testing.expectEqual(@as(u32, 0), out.numAtoms());
            } else try expectOp(c.in, expected, &out);
        }
    }
    var failed: usize = 0;
    try testing.expectError(error.InvalidPattern, FragmentRemover.initWith(a, &.{
        .{ .name = "fine", .smarts = "[Cl]" },
        .{ .name = "broken", .smarts = "[Cl" },
    }, .{}, &failed));
    try testing.expectEqual(@as(usize, 1), failed);
}

// Expected values are RDKit 2026.09.2's (`rdMolStandardize.Cleanup` and the
// parent functions), sanitized. Each row: input, then the results of
// cleanup, the fragment, charge (and with skip_standardize), isotope,
// stereo, tautomer and super parents (and with skip_standardize).
test "cleanup and parents" {
    const a = testing.allocator;
    var s = try Standardizer.init(a, .{});
    defer s.deinit();
    const rows = [_][11][]const u8{
        .{
            "CS(=O)C.[Na]OC(=O)c1ccccc1",           "C[S+](C)[O-].O=C([O-])c1ccccc1.[Na+]", "O=C([O-])c1ccccc1",
            "O=C(O)c1ccccc1",                       "O=C([O-])c1ccccc1.[Na+]",              "C[S+](C)[O-].O=C([O-])c1ccccc1.[Na+]",
            "C[S+](C)[O-].O=C([O-])c1ccccc1.[Na+]", "C[S+](C)[O-].O=C([O-])c1ccccc1.[Na+]", "O=C(O)c1ccccc1",
            "O=C([O-])c1ccccc1.[Na+]",              "",
        },
        .{
            "[O-]c1ccccc1.OC(=O)CCN", "NCCC(=O)[O-].Oc1ccccc1", "Oc1ccccc1",              "Oc1ccccc1",
            "NCCC(=O)O",              "NCCC(=O)[O-].Oc1ccccc1", "NCCC(=O)[O-].Oc1ccccc1", "NCCC(=O)[O-].Oc1ccccc1",
            "Oc1ccccc1",              "NCCC(=O)O",              "",
        },
        .{
            "Oc1ccccn1.[Na+].[Cl-]", "Oc1ccccn1.[Cl-].[Na+]", "Oc1ccccn1",             "Oc1ccccn1",
            "Oc1ccccn1",             "Oc1ccccn1.[Cl-].[Na+]", "Oc1ccccn1.[Cl-].[Na+]", "O=c1cccc[nH]1.[Cl-].[Na+]",
            "O=c1cccc[nH]1",         "O=c1cccc[nH]1",         "",
        },
        .{
            "[2H]C([2H])([2H])[C@H](N)C(=O)O", "[2H]C([2H])([2H])[C@H](N)C(=O)O", "[2H]C([2H])([2H])[C@H](N)C(=O)O",
            "[2H]C([2H])([2H])[C@H](N)C(=O)O", "[2H]C([2H])([2H])[C@H](N)C(=O)O", "C[C@H](N)C(=O)O",
            "[2H]C([2H])([2H])C(N)C(=O)O",     "[2H]C([2H])([2H])C(N)C(=O)O",     "CC(N)C(=O)O",
            "CC(N)C(=O)O",                     "",
        },
        .{
            "CC(O)=CC(=O)[O-].[NH4+]", "CC(O)=CC(=O)[O-].[NH4+]", "CC(O)=CC(=O)[O-]",        "CC(O)=CC(=O)O",
            "CC(O)=CC(=O)O",           "CC(O)=CC(=O)[O-].[NH4+]", "CC(O)=CC(=O)[O-].[NH4+]", "CC(=O)CC(=O)[O-].[NH4+]",
            "CC(=O)CC(=O)O",           "CC(=O)CC(=O)O",           "",
        },
    };
    const kinds = [_]?ParentKind{ null, .fragment, .charge, .charge, .isotope, .stereo, .tautomer, .super, .super };
    const skips = [_]bool{ false, false, false, true, false, false, false, false, true };
    for (rows) |row| {
        var m = try root.parseSmiles(a, row[0], .{});
        defer m.deinit();
        for (kinds, skips, row[1..10]) |kind, skip, expected| {
            errdefer std.debug.print("{s}: {?} skip {}\n", .{ row[0], kind, skip });
            var out = if (kind) |k| try s.parent(a, &m, k, skip) else try s.cleanup(a, &m);
            defer out.deinit();
            try expectSame(expected, &out);
        }
    }
    const smiles = try s.standardizeSmiles(a, "[Na]OC(=O)c1ccccc1", .{});
    defer a.free(smiles);
    const want = try canonical("O=C([O-])c1ccccc1.[Na+]");
    defer a.free(want);
    try testing.expectEqualStrings(want, smiles);
}

test "stereo groups go with their atoms" {
    // RDKit: `C[C@H](O)F |&1:1|`, `C[C@H](O)Cl |&1:1|`, `[Na+]` and
    // `C[C@H](O)C[C@H](N)C(=O)[O-] |o1:1,4|`; the cleaned-up molecule keeps
    // both groups, the stereo parent none.
    const a = testing.allocator;
    var m = try root.parseSmiles(a, "C[C@H](O)F.C[C@@H](O)Cl.[Na+].[O-]C(=O)[C@H](N)C[C@@H](C)O |&1:1,5,o2:12,15|", .{});
    defer m.deinit();
    const frags = try fragments(a, &m);
    defer freeFragments(a, frags);
    const groups = [_]usize{ 1, 1, 0, 1 };
    for (frags, groups) |*f, n| try testing.expectEqual(n, f.stereo_groups.items.len);
    try testing.expectEqual(@as(usize, 2), frags[3].stereo_groups.items[0].atoms.len);

    var s = try Standardizer.init(a, .{});
    defer s.deinit();
    var clean = try s.cleanup(a, &m);
    defer clean.deinit();
    try testing.expectEqual(@as(usize, 2), clean.stereo_groups.items.len);
    var parent = try s.parent(a, &m, .charge, false);
    defer parent.deinit();
    try testing.expectEqual(@as(usize, 1), parent.stereo_groups.items.len);
    try testing.expectEqual(mol_mod.StereoGroupKind.@"or", parent.stereo_groups.items[0].kind);
    var flat = try s.parent(a, &m, .stereo, false);
    defer flat.deinit();
    try testing.expectEqual(@as(usize, 0), flat.stereo_groups.items.len);

    // Through a normalizer transform: `C[C@H](O)C[S+](C)[O-] |&1:1|`.
    var n = try Normalizer.init(a);
    defer n.deinit();
    var sulfoxide = try root.parseSmiles(a, "C[C@H](O)CS(=O)C |&1:1|", .{});
    defer sulfoxide.deinit();
    var normalized = try n.normalize(a, &sulfoxide);
    defer normalized.deinit();
    try testing.expectEqual(@as(usize, 1), normalized.stereo_groups.items.len);
}

test "metal disconnection keeps atom labels" {
    // The labels used to be dropped with the bonds.
    const a = testing.allocator;
    var m = try root.parseSmiles(a, "[Na]OC(C)=O |$Na_p;;X_p;;$|", .{});
    defer m.deinit();
    var d = try MetalDisconnector.init(a, .{});
    defer d.deinit();
    var out = try d.disconnect(a, &m);
    defer out.deinit();
    try testing.expectEqual(@as(u32, 3), out.numBonds());
    try testing.expectEqualStrings("Na_p", out.atomLabel(0).?);
    try testing.expectEqualStrings("X_p", out.atomLabel(2).?);
}

fn expectSameCx(want: []const u8, got: *Mol) !void {
    const a = testing.allocator;
    var w = try root.parseSmiles(a, want, .{});
    defer w.deinit();
    const want_text = try smiles_writer.write(a, &w, .{ .cx = true });
    defer a.free(want_text);
    const got_text = try smiles_writer.write(a, got, .{ .cx = true });
    defer a.free(got_text);
    try testing.expect(std.mem.indexOf(u8, want_text, "|w") != null);
    try testing.expectEqualStrings(want_text, got_text);
}

test "standardization keeps atropisomer marks" {
    const a = testing.allocator;
    // Fragment parent: the components keep their bond lists.
    var salt = try root.parseSmiles(a, "CC(=O)N(CC)c1c(C)cccc1Cl.Cl |wU:6.6|", .{});
    defer salt.deinit();
    var parent = try fragmentParent(a, &salt, .{});
    defer parent.deinit();
    try expectSameCx("CC(=O)N(CC)c1c(C)cccc1Cl |wU:6.6|", &parent);
    // A metal on an end of the axis: the end keeps its other substituent.
    var md = try MetalDisconnector.init(a, .{});
    defer md.deinit();
    for ([_][2][]const u8{
        .{ "CC(=O)N([Na])c1c(C)cccc1Cl |wU:5.5|", "CC(=O)[N-]c1c(C)cccc1Cl.[Na+] |wU:4.4|" },
        .{ "CC(=O)N([Na])c1c(C)cccc1Cl |wD:5.5|", "CC(=O)[N-]c1c(C)cccc1Cl.[Na+] |wD:4.4|" },
    }) |case| {
        var m = try root.parseSmiles(a, case[0], .{});
        defer m.deinit();
        var out = try md.disconnect(a, &m);
        defer out.deinit();
        try expectSameCx(case[1], &out);
    }
    // Stereo removal takes the marks too.
    try removeStereo(&parent);
    try testing.expect(!@import("atrop.zig").hasAny(&parent));
}

test "fragments keep atom labels and join back with their stereo groups" {
    const a = testing.allocator;
    {
        // RDKit's LargestFragmentChooser: `*c1ccccc1 |$_AP1;;;;;;$|`.
        var m = try root.parseSmiles(a, "CC(=O)O.c1ccccc1* |$;;;;;;;;;;_AP1$|", .{});
        defer m.deinit();
        var largest = try largestFragment(a, &m, .{});
        defer largest.deinit();
        const text = try root.writeSmiles(a, &largest, .{ .cx = true });
        defer a.free(text);
        try testing.expectEqualStrings("*c1ccccc1 |$_AP1;;;;;;$|", text);
    }
    for ([_][]const u8{
        "C[C@H](O)C(=O)O.[Na+].[Cl-] |o1:1|",
        "OC(=O)c1ccccc1[C@H](F)Cl.CCCCCCCCO |&1:9|",
        "[C@H](F)(Cl)O.CC.[C@@H](F)(Cl)CC* |o1:0,&1:7,$;;;;;;;;;;;_AP1$|",
    }) |smiles| {
        errdefer std.debug.print("smiles: {s}\n", .{smiles});
        var m = try root.parseSmiles(a, smiles, .{});
        defer m.deinit();
        const whole = try root.writeSmiles(a, &m, .{ .cx = true });
        defer a.free(whole);
        const frags = try fragments(a, &m);
        defer freeFragments(a, frags);
        var joined = try joinFragments(a, frags);
        defer joined.deinit();
        const text = try root.writeSmiles(a, &joined, .{ .cx = true });
        defer a.free(text);
        try testing.expectEqualStrings(whole, text);
    }
}
