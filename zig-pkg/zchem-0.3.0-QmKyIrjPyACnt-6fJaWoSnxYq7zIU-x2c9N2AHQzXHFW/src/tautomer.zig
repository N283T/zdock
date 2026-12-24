//! Tautomer enumeration and the canonical tautomer: a port of RDKit's
//! `TautomerEnumerator` (`MolStandardize/Tautomer.cpp`), with its transform
//! list (`tautomerTransforms.in`, after Sitzmann et al., JCAMD 24:521,
//! 2010) and its scoring (`TautomerScoringFunctions`).
//!
//! - `TautomerEnumerator.enumerate` applies the transforms, each of which
//!   moves a hydrogen from the first atom of its pattern to the last and
//!   swaps the bond orders in between, to every tautomer found until no new
//!   one comes up or a limit is reached.
//! - `TautomerEnumerator.canonicalize` picks the tautomer with the highest
//!   score (`scoreTautomer`): aromatic rings, a list of preferred groups
//!   (C=O, oximes, methyl groups, ...) and few hydrogens on P, S, Se, Te.
//!
//! As in RDKit the tautomers are kept in a table ordered by their canonical
//! SMILES, which is the order they are worked through in. A complete
//! enumeration does not depend on that order; one cut short by
//! `max_tautomers` or `max_transforms` does, and since zchem's canonical
//! SMILES are not RDKit's such a truncated set can differ. Where several
//! tautomers have the best score and the same number of stereo marks, the
//! one whose canonical SMILES sorts first is taken, which again is zchem's
//! SMILES here. See "Tautomers" in `docs/rdkit-differences.md`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const canon = @import("canon.zig");
const kekulize_mod = @import("kekulize.zig");
const query_mod = @import("query.zig");
const sanitize_mod = @import("sanitize.zig");
const smarts = @import("smarts.zig");
const smiles_writer = @import("smiles_writer.zig");
const stereo = @import("stereo.zig");
const substructure = @import("substructure.zig");
const valence = @import("valence.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const BondOrder = mol_mod.BondOrder;
const Query = query_mod.Query;

/// Errors are those of sanitization; a tautomer that cannot be kekulized is
/// passed over and is not one.
pub const Error = sanitize_mod.SanitizeError;

/// A tautomer transform: a SMARTS whose first atom gives up a hydrogen and
/// whose last atom takes one. Without `bonds` every single bond of the
/// pattern becomes double and every double bond single; with it, the bonds
/// of the pattern get these orders in turn (`-`, `=`, `#`, `:`). `charges`
/// are added to the matched atoms' charges in turn (`+`, `0`, `-`).
pub const TransformDef = struct {
    name: []const u8,
    smarts: []const u8,
    bonds: []const u8 = "",
    charges: []const u8 = "",
};

/// RDKit's default tautomer transforms (`tautomerTransforms.in`), in its
/// order.
pub const default_transforms = [_]TransformDef{
    .{ .name = "1,3 (thio)keto/enol f", .smarts = "[CX4!H0R{0-2}]-[C;z{1-2}]=[O,S,Se,Te;X1]" },
    .{ .name = "1,3 (thio)keto/enol r", .smarts = "[O,S,Se,Te;X2!H0]-[#6;z{1-2}]=[C,cz{0-1}R{0-1}]" },
    .{ .name = "1,5 (thio)keto/enol f", .smarts = "[CX4z0,NX3;!H0]-[C]=[C][Cz1H0]=[O,S,Se,Te;X1]" },
    .{ .name = "1,5 (thio)keto/enol r", .smarts = "[O,S,Se,Te;X2!H0]-[Cz1H0]=[C]-[C]=[Cz0,N]" },
    .{ .name = "aliphatic imine f", .smarts = "[CX4R{0-2}!H0]-[Cz1]=[NX2;N!H0,$(N-a)]" },
    .{ .name = "aliphatic imine r", .smarts = "[NX3;NH2,$([NH1]-a)]-[C;z{1-2}]=[CX3]" },
    .{ .name = "special imine f", .smarts = "[Nz0!H0]-[C]=[Cz0X3R0]" },
    .{ .name = "special imine r", .smarts = "[Cz0R0X4!H0]-[c]=[nz0]" },
    .{ .name = "special imine r2", .smarts = "[Cz0R0X4!H0]-[cr6](=[cr6])-[nr6H0z0]", .bonds = "==-" },
    .{ .name = "1,3 aromatic heteroatom H shift f", .smarts = "[#7+0!H0]-[#6R1]=[O,#7X2+0]" },
    .{ .name = "1,3 aromatic heteroatom H shift ", .smarts = "[O,#7+0;!H0]-[#6R1]=[#7+0X2]" },
    .{ .name = "1,3 heteroatom H shift", .smarts = "[#7+0,S,O,Se,Te;!H0]-[#7X2,#6,#15X3H0]=[#7+0,#16,#8,Se,Te]" },
    .{ .name = "1,5 aromatic heteroatom H shift", .smarts = "[#7+0,#16,#8;!H0]-[#6,#7]=[#6]-[#6,#7]=[#7+0,#16,#8;H0]" },
    .{ .name = "1,5 aromatic heteroatom H shift ", .smarts = "[#7+0,#16,#8,Se,Te;!H0]-[#6,nX2]=[#6,nX2]-[#6,#7X2]=[#7X2+0,S,O,Se,Te]" },
    .{ .name = "1,5 aromatic heteroatom H shift r", .smarts = "[#7+0,S,O,Se,Te;!H0]-[#6,#7X2]=[#6,nX2]-[#6,nX2]=[#7+0,#16,#8,Se,Te]" },
    .{
        .name = "1,7 aromatic heteroatom H shift f",
        .smarts = "[#7+0,#8,#16,Se,Te;!H0]-[#6,#7X2]=[#6,#7X2]-[#6,#7X2]=[#6]-[#6,#7X2]=[#7X2+0,S,O,Se,Te,Cz0X3]",
    },
    .{
        .name = "1,7 aromatic heteroatom H shift r",
        .smarts = "[#7+0,S,O,Se,Te,Cz0X4;!H0]-[#6,#7X2]=[#6]-[#6,#7X2]=[#6,#7X2]-[#6,#7X2]=[NX2,S,O,Se,Te]",
    },
    .{
        .name = "1,9 aromatic heteroatom H shift f",
        .smarts = "[#7+0,O;!H0]-[#6,#7X2]=[#6,#7X2]-[#6,#7X2]=[#6,#7X2]-[#6,#7X2]=[#6,#7X2]-[#6,#7X2]=[#7+0,O]",
    },
    .{
        .name = "1,11 aromatic heteroatom H shift f",
        .smarts = "[#7+0,O;!H0]-[#6,nX2]=[#6,nX2]-[#6,nX2]=[#6,nX2]-[#6,nX2]=[#6,nX2]-[#6,nX2]=[#6,nX2]-[#6,nX2]=[#7X2+0,O]",
    },
    .{ .name = "furanone f", .smarts = "[O,S,N;!H0]-[#6z2r5]=,:[#6X3r5;$([#6]([#6;r5])=,:[#6X3r5])]" },
    .{ .name = "furanone r", .smarts = "[#6r5!H0;$([#6]([#6r5])[#6r5])][#6z2r5]=[O,S,N]" },
    .{ .name = "keten/ynol f", .smarts = "[C!H0]=[C]=[O,S,Se,Te;X1]", .bonds = "#-" },
    .{ .name = "keten/ynol r", .smarts = "[O,S,Se,Te;!H0X2]-[C]#[C]", .bonds = "==" },
    .{ .name = "ionic nitro/aci-nitro f", .smarts = "[C!H0]-[N+;$([N][O-])]=[O]" },
    .{ .name = "ionic nitro/aci-nitro r", .smarts = "[O!H0]-[N+;$([N][O-])]=[C]" },
    .{ .name = "oxim/nitroso f", .smarts = "[O!H0]-[Nz1]=[C]" },
    .{ .name = "oxim/nitroso r", .smarts = "[C!H0]-[Nz1]=[O]" },
    .{ .name = "oxim/nitroso via phenol f", .smarts = "[O!H0]-[N]=[C]-[C]=[C]-[C]=[OH0]" },
    .{ .name = "oxim/nitroso via phenol r", .smarts = "[O!H0]-[c]=,:[c][c]=,:[c]-[N]=[OH0]" },
    .{ .name = "cyano/iso-cyanic acid f", .smarts = "[O!H0]-[C]#[N]", .bonds = "==" },
    .{ .name = "cyano/iso-cyanic acid r", .smarts = "[N!H0]=[C]=[O]", .bonds = "#-" },
    .{ .name = "formamidinesulfinic acid f", .smarts = "[O,N;!H0]-[C]=[S,Se,Te;v6]=[O]", .bonds = "=--" },
    .{ .name = "formamidinesulfinic acid r", .smarts = "[O!H0]-[S,Se,Te;v4]-[C]=[O,N]", .bonds = "==-" },
    .{ .name = "isocyanide f", .smarts = "[C-0!H0]#[N+0]", .bonds = "#", .charges = "-+" },
    .{ .name = "isocyanide r", .smarts = "[N+!H0]#[C-]", .bonds = "#", .charges = "-+" },
    .{ .name = "phosphonic acid f", .smarts = "[OH]-[PX3H0]", .bonds = "=" },
    .{ .name = "phosphonic acid r", .smarts = "[PX4H]=[O]", .bonds = "-" },
};

/// A term of the score: `score` for every match of `smarts`.
pub const ScoreTerm = struct {
    name: []const u8,
    smarts: []const u8,
    score: i32,
    /// Atomic numbers the molecule must contain for the term to count
    /// (RDKit's pre-screen; see `scoreTautomer`).
    required_elements: []const u8 = &.{},
    /// A pattern with the same connectivity and any bond orders, tried on
    /// the molecule a tautomer is made from (the other half of the
    /// pre-screen).
    connectivity: []const u8 = "",
};

/// RDKit's default score terms (`getDefaultTautomerScoreSubstructs`).
pub const default_score_terms = [_]ScoreTerm{
    .{
        .name = "benzoquinone",
        .smarts = "[#6]1([#6]=[#6][#6]([#6]=[#6]1)=,:[N,S,O])=,:[N,S,O]",
        .score = 25,
        .required_elements = &.{6},
        .connectivity = "[#6]1(~[#6]~[#6]~[#6](~[#6]~[#6]~1)~[N,S,O])~[N,S,O]",
    },
    .{ .name = "oxim", .smarts = "[#6]=[N][OH]", .score = 4, .required_elements = &.{ 6, 7, 8 }, .connectivity = "[#6]~[#7]~[#8]" },
    .{ .name = "C=O", .smarts = "[#6]=,:[#8]", .score = 2, .required_elements = &.{ 6, 8 }, .connectivity = "[#6]~[#8]" },
    .{ .name = "N=O", .smarts = "[#7]=,:[#8]", .score = 2, .required_elements = &.{ 7, 8 }, .connectivity = "[#7]~[#8]" },
    .{ .name = "P=O", .smarts = "[#15]=,:[#8]", .score = 2, .required_elements = &.{ 15, 8 }, .connectivity = "[#15]~[#8]" },
    .{ .name = "C=hetero", .smarts = "[C]=[!#1;!#6]", .score = 1, .required_elements = &.{6}, .connectivity = "[C]~[!#1;!#6]" },
    .{
        .name = "C(=hetero)-hetero",
        .smarts = "[C](=[!#1;!#6])[!#1;!#6]",
        .score = 2,
        .required_elements = &.{6},
        .connectivity = "[C](~[!#1;!#6])~[!#1;!#6]",
    },
    .{ .name = "aromatic C = exocyclic N", .smarts = "[c]=!@[N]", .score = -1, .required_elements = &.{ 6, 7 }, .connectivity = "[c]~[N]" },
    .{ .name = "methyl", .smarts = "[CX4H3]", .score = 1, .required_elements = &.{6} },
    .{ .name = "guanidine terminal=N", .smarts = "[#7]C(=[NR0])[#7H0]", .score = 1, .required_elements = &.{ 6, 7 }, .connectivity = "[#7]~[#6]~[#7]" },
    .{
        .name = "guanidine endocyclic=N",
        .smarts = "[#7;R][#6;R]([N])=[#7;R]",
        .score = 2,
        .required_elements = &.{ 6, 7 },
        .connectivity = "[#7]~[#6](~[N])~[#7]",
    },
    .{ .name = "aci-nitro", .smarts = "[#6]=[N+]([O-])[OH]", .score = -4, .required_elements = &.{ 6, 7, 8 }, .connectivity = "[#6]~[#7](~[#8])~[#8]" },
};

/// Options of RDKit's `TautomerEnumerator` (`CleanupParameters`), with its
/// defaults.
pub const Options = struct {
    /// Stop once this many tautomers have been found (`maxTautomers`).
    max_tautomers: u32 = 1000,
    /// Stop once transforms have matched this many times, counting one per
    /// tautomer and transform (`maxTransforms`).
    max_transforms: u32 = 1000,
    /// Remove the chirality of every atom that takes part in a transform,
    /// also of sp3 atoms (`tautomerRemoveSp3Stereo`). Without it the marks
    /// of sp3 atoms are kept.
    remove_sp3_stereo: bool = true,
    /// Remove the cis/trans marks of bonds that take part in a transform
    /// (`tautomerRemoveBondStereo`). Without it a double bond that stays
    /// double keeps its mark.
    remove_bond_stereo: bool = true,
    /// RDKit removes isotopic hydrogens recorded as an atom property
    /// (`tautomerRemoveIsotopicHs`). zchem keeps isotopic hydrogens as
    /// atoms, which no transform moves, so the option does nothing.
    remove_isotopic_hs: bool = true,
    /// RDKit can leave the stereo of each tautomer as the transforms left
    /// it (`tautomerReassignStereo` false, which its `canonicalize` uses).
    /// zchem always cleans it up, since tautomers are told apart by
    /// canonical SMILES, which need clean stereo; the option does nothing.
    reassign_stereo: bool = true,
    /// Apply each transform at every mapping of its pattern. RDKit takes
    /// one mapping per set of atoms (the first its search finds), and when
    /// a pattern can map onto the same atoms from either end, which end
    /// gives up the hydrogen then depends on the atom order: RDKit finds 9
    /// tautomers for some spellings of a molecule and 11 for others. With
    /// this off zchem does the same, with its own search order.
    all_mappings: bool = true,
    /// A diagnostic, not RDKit: match the transforms against every Kekule
    /// structure of a tautomer that flipping alternating rings reaches (up
    /// to 64), not only the canonical one. Both toolkits use one Kekule
    /// structure, each its own canonical one, and where the transforms fit
    /// only some of them the two sets differ; with this the set contains
    /// both.
    all_kekule: bool = false,
};

pub const Status = enum {
    completed,
    max_tautomers_reached,
    max_transforms_reached,
};

/// The tautomers of a molecule, in the order of their canonical SMILES.
pub const Result = struct {
    allocator: Allocator,
    tautomers: []Mol,
    /// zchem canonical SMILES of each tautomer.
    smiles: [][]u8,
    status: Status,
    /// Atoms that gave up or took a hydrogen in some transform.
    modified_atoms: []bool,
    /// Bonds whose order some transform changed, or that the perception of
    /// a tautomer changed.
    modified_bonds: []bool,

    pub fn deinit(self: *Result) void {
        for (self.tautomers) |*t| t.deinit();
        for (self.smiles) |s| self.allocator.free(s);
        self.allocator.free(self.tautomers);
        self.allocator.free(self.smiles);
        self.allocator.free(self.modified_atoms);
        self.allocator.free(self.modified_bonds);
        self.* = undefined;
    }

    pub fn len(self: *const Result) usize {
        return self.tautomers.len;
    }
};

const Transform = struct {
    query: Query,
    bonds: []BondOrder,
    charges: []i8,
};

const Term = struct {
    query: Query,
    connectivity: ?Query,
    def: ScoreTerm,
};

pub const TautomerEnumerator = struct {
    allocator: Allocator,
    transforms: []Transform,
    terms: []Term,
    options: Options,

    pub const InitError = error{
        /// A transform is not valid SMARTS, or its bond or charge string
        /// has the wrong length or an unknown character.
        InvalidTransform,
    } || Allocator.Error;

    /// An enumerator with RDKit's default transforms.
    pub fn init(allocator: Allocator, options: Options) Allocator.Error!TautomerEnumerator {
        return initWith(allocator, &default_transforms, options, null) catch |err| switch (err) {
            error.InvalidTransform => unreachable,
            error.OutOfMemory => error.OutOfMemory,
        };
    }

    /// An enumerator with the given transforms. When one is rejected
    /// `failed` receives its index.
    pub fn initWith(allocator: Allocator, defs: []const TransformDef, options: Options, failed: ?*usize) InitError!TautomerEnumerator {
        var transforms: std.ArrayList(Transform) = .empty;
        errdefer {
            for (transforms.items) |*t| freeTransform(allocator, t);
            transforms.deinit(allocator);
        }
        for (defs, 0..) |d, i| {
            if (failed) |f| f.* = i;
            var t = try compileTransform(allocator, d);
            errdefer freeTransform(allocator, &t);
            try transforms.append(allocator, t);
        }
        var terms: std.ArrayList(Term) = .empty;
        errdefer {
            for (terms.items) |*t| freeTerm(t);
            terms.deinit(allocator);
        }
        for (default_score_terms) |d| {
            var q = try compileBuiltin(allocator, d.smarts);
            errdefer q.deinit();
            const conn: ?Query = if (d.connectivity.len > 0) try compileBuiltin(allocator, d.connectivity) else null;
            try terms.append(allocator, .{ .query = q, .connectivity = conn, .def = d });
        }
        return .{
            .allocator = allocator,
            .transforms = try transforms.toOwnedSlice(allocator),
            .terms = try terms.toOwnedSlice(allocator),
            .options = options,
        };
    }

    pub fn deinit(self: *TautomerEnumerator) void {
        for (self.transforms) |*t| freeTransform(self.allocator, t);
        self.allocator.free(self.transforms);
        for (self.terms) |*t| freeTerm(t);
        self.allocator.free(self.terms);
        self.* = undefined;
    }

    // -----------------------------------------------------------------------
    // Enumeration

    const Entry = struct {
        smiles: []u8,
        mol: Mol,
        modified_atoms: usize,
        modified_bonds: usize,
        done: bool = false,

        fn deinit(self: *Entry, allocator: Allocator) void {
            allocator.free(self.smiles);
            self.mol.deinit();
        }
    };

    const State = struct {
        allocator: Allocator,
        entries: std.ArrayList(Entry) = .empty,
        modified_atoms: []bool,
        modified_bonds: []bool,
        n_modified_atoms: usize = 0,
        n_modified_bonds: usize = 0,

        fn deinit(self: *State) void {
            for (self.entries.items) |*e| e.deinit(self.allocator);
            self.entries.deinit(self.allocator);
            self.allocator.free(self.modified_atoms);
            self.allocator.free(self.modified_bonds);
        }

        /// Where `smiles` is or would go.
        fn find(self: *const State, smiles: []const u8) struct { index: usize, found: bool } {
            var lo: usize = 0;
            var hi: usize = self.entries.items.len;
            while (lo < hi) {
                const mid = (lo + hi) / 2;
                switch (std.mem.order(u8, self.entries.items[mid].smiles, smiles)) {
                    .lt => lo = mid + 1,
                    .gt => hi = mid,
                    .eq => return .{ .index = mid, .found = true },
                }
            }
            return .{ .index = lo, .found = false };
        }

        fn markAtom(self: *State, atom: AtomIdx) void {
            if (self.modified_atoms[atom]) return;
            self.modified_atoms[atom] = true;
            self.n_modified_atoms += 1;
        }

        fn markBond(self: *State, bond: BondIdx) void {
            if (self.modified_bonds[bond]) return;
            self.modified_bonds[bond] = true;
            self.n_modified_bonds += 1;
        }
    };

    /// All tautomers of a sanitized molecule, the molecule itself
    /// included (RDKit: `TautomerEnumerator::enumerate`). Every tautomer
    /// keeps the atom and bond order of `mol`.
    pub fn enumerate(self: *const TautomerEnumerator, allocator: Allocator, mol: *const Mol) Error!Result {
        var state: State = .{
            .allocator = allocator,
            .modified_atoms = try allocator.alloc(bool, mol.numAtoms()),
            .modified_bonds = try allocator.alloc(bool, mol.numBonds()),
        };
        defer state.deinit();
        @memset(state.modified_atoms, false);
        @memset(state.modified_bonds, false);
        var status: Status = .completed;

        // The matches of a transform are applied in the canonical order of
        // their atoms: each product loses its stereo at the atoms modified
        // so far, which decides its key, so the order of the table and the
        // point where a truncated enumeration stops.
        var canonical_rank: []u32 = &.{};
        defer allocator.free(canonical_rank);
        {
            var first = try mol.clone(allocator);
            errdefer first.deinit();
            canonical_rank = try canon.rankAtoms(allocator, &first, try first.ringInfo(), .{});
            const smiles = try keyOf(allocator, &first);
            errdefer allocator.free(smiles);
            try state.entries.append(allocator, .{ .smiles = smiles, .mol = first, .modified_atoms = 0, .modified_bonds = 0 });
        }

        // Working memory: `scratch` for what one entry needs (its Kekule
        // forms, targets and matches), `products` for one product at a
        // time. Only the tautomers kept are copied to `allocator`, so that
        // the peak stays one step's worth even when `allocator` is an arena.
        var scratch_arena: std.heap.ArenaAllocator = .init(allocator);
        defer scratch_arena.deinit();
        var product_arena: std.heap.ArenaAllocator = .init(allocator);
        defer product_arena.deinit();

        var completed = false;
        var bail_out = false;
        var n_transforms: usize = 0;
        while (!completed and !bail_out) {
            // The table in the order of its SMILES, entries added on the
            // way included when they sort after the current one (as a
            // `std::map` is walked while it grows).
            var i: usize = 0;
            while (i < state.entries.items.len) {
                if (state.entries.items[i].done) {
                    i += 1;
                    continue;
                }
                _ = scratch_arena.reset(.retain_capacity);
                const scratch = scratch_arena.allocator();
                const key = try scratch.dupe(u8, state.entries.items[i].smiles);
                // The Kekule forms the transforms are matched against: the
                // canonical one, or with `all_kekule` every one.
                const forms = try kekuleForms(scratch, &state.entries.items[i].mol, if (self.options.all_kekule) 64 else 1);
                for (self.transforms) |*t| {
                    if (bail_out) break;
                    var matched = false;
                    for (forms) |*kmol| {
                        var target = try substructure.Target.init(scratch, kmol);
                        defer target.deinit();
                        var matches = try target.allMatches(scratch, &t.query, if (self.options.all_mappings) .{ .uniquify = false, .max_matches = 10_000 } else .{});
                        defer matches.deinit();
                        if (matches.len() == 0) continue;
                        if (!matched) n_transforms += 1;
                        matched = true;
                        const order = try scratch.alloc(usize, matches.len());
                        for (order, 0..) |*o, k| o.* = k;
                        std.mem.sort(usize, order, MatchOrder{ .matches = &matches, .rank = canonical_rank }, MatchOrder.lessThan);
                        for (order) |m| {
                            if (n_transforms >= self.options.max_transforms) {
                                status = .max_transforms_reached;
                                bail_out = true;
                            } else if (state.entries.items.len >= self.options.max_tautomers) {
                                status = .max_tautomers_reached;
                                bail_out = true;
                            }
                            if (bail_out) break;
                            _ = product_arena.reset(.retain_capacity);
                            try self.applyTransform(allocator, product_arena.allocator(), &state, mol, kmol, t, matches.get(m));
                        }
                        if (bail_out) break;
                    }
                }
                const here = state.find(key).index;
                state.entries.items[here].done = true;
                i = here + 1;
            }

            completed = true;
            const max_atoms = state.n_modified_atoms;
            const max_bonds = state.n_modified_bonds;
            i = 0;
            while (i < state.entries.items.len) {
                const e = &state.entries.items[i];
                if (!e.done) completed = false;
                _ = scratch_arena.reset(.retain_capacity);
                if ((e.modified_atoms < max_atoms or e.modified_bonds < max_bonds) and
                    try self.setStereo(scratch_arena.allocator(), mol, &e.mol, &state))
                {
                    var stored = state.entries.orderedRemove(i);
                    stored.modified_atoms = max_atoms;
                    stored.modified_bonds = max_bonds;
                    allocator.free(stored.smiles);
                    stored.smiles = &.{};
                    stored.smiles = keyOf(allocator, &stored.mol) catch |err| {
                        stored.mol.deinit();
                        return err;
                    };
                    const pos = state.find(stored.smiles);
                    if (pos.found) {
                        stored.deinit(allocator);
                    } else {
                        state.entries.insert(allocator, pos.index, stored) catch |err| {
                            stored.deinit(allocator);
                            return err;
                        };
                        i = pos.index;
                    }
                } else i += 1;
            }
            if (bail_out and state.entries.items.len < self.options.max_tautomers and status == .max_tautomers_reached) {
                status = .completed;
                bail_out = false;
            }
        }

        const n = state.entries.items.len;
        const tautomers = try allocator.alloc(Mol, n);
        errdefer allocator.free(tautomers);
        const smiles = try allocator.alloc([]u8, n);
        errdefer allocator.free(smiles);
        for (state.entries.items, tautomers, smiles) |*e, *t, *s| {
            t.* = e.mol;
            s.* = e.smiles;
        }
        state.entries.clearRetainingCapacity();
        const modified_atoms = state.modified_atoms;
        const modified_bonds = state.modified_bonds;
        state.modified_atoms = &.{};
        state.modified_bonds = &.{};
        return .{
            .allocator = allocator,
            .tautomers = tautomers,
            .smiles = smiles,
            .status = status,
            .modified_atoms = modified_atoms,
            .modified_bonds = modified_bonds,
        };
    }

    const MatchOrder = struct {
        matches: *const substructure.MatchList,
        rank: []const u32,
        fn lessThan(ctx: MatchOrder, a: usize, b: usize) bool {
            const ma = ctx.matches.get(a);
            const mb = ctx.matches.get(b);
            for (ma, mb) |x, y| {
                if (ctx.rank[x] != ctx.rank[y]) return ctx.rank[x] < ctx.rank[y];
            }
            return false;
        }
    };

    /// One transform at one match of the tautomer at `index`; the product
    /// goes into the table if it is new. The product is made in `scratch`
    /// and copied to `allocator` (the table's) when it is kept.
    fn applyTransform(self: *const TautomerEnumerator, allocator: Allocator, scratch: Allocator, state: *State, mol: *const Mol, kmol: *const Mol, t: *const Transform, match: []const AtomIdx) Error!void {
        var product = try kmol.clone(scratch);
        defer product.deinit();

        const first_idx = match[0];
        const last_idx = match[match.len - 1];
        state.markAtom(first_idx);
        state.markAtom(last_idx);
        const first = &product.atoms.items[first_idx];
        first.explicit_hs = @intCast(@max(0, @as(i32, first.totalHs()) - 1));
        first.no_implicit = true;
        const last = &product.atoms.items[last_idx];
        last.explicit_hs = last.totalHs() + 1;
        last.no_implicit = true;
        for (t.query.pattern.bonds, 0..) |qb, k| {
            const bi = product.bondBetween(match[qb.begin], match[qb.end]).?;
            const b = &product.bonds.items[bi];
            if (t.bonds.len > 0) {
                b.order = t.bonds[k];
            } else if (b.order == .single) {
                b.order = .double;
            } else if (b.order == .double) {
                b.order = .single;
            }
            state.markBond(bi);
        }
        if (t.charges.len > 0) {
            for (match, t.charges) |a, c| product.atoms.items[a].formal_charge += c;
        }

        // RDKit kekulizes the product again over the bonds that were
        // aromatic, which decides whether the hydrogens can sit where the
        // transform put them; then it perceives aromaticity anew.
        for (product.bonds.items) |*b| {
            if (b.is_aromatic) b.order = .aromatic;
        }
        product.invalidateRings();
        sanitizeCanonically(scratch, &product) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return,
        };
        _ = try self.setStereo(scratch, mol, &product, state);
        const key = try keyOf(scratch, &product);
        const pos = state.find(key);
        if (pos.found) return;
        // Perception may have changed bonds too (`Cc1nc2ccccc2[nH]1`).
        for (mol.bonds.items, product.bonds.items, 0..) |mb, pb, bi| {
            if (mb.order != pb.order) state.markBond(@intCast(bi));
        }
        const smiles = try allocator.dupe(u8, key);
        errdefer allocator.free(smiles);
        var kept = try product.clone(allocator);
        errdefer kept.deinit();
        try state.entries.insert(allocator, pos.index, .{
            .smiles = smiles,
            .mol = kept,
            .modified_atoms = state.n_modified_atoms,
            .modified_bonds = state.n_modified_bonds,
        });
    }

    /// RDKit: `setTautomerStereoAndIsoHs`. Removes the stereo of the atoms
    /// and bonds that tautomerism touches; returns whether a mark changed.
    fn setStereo(self: *const TautomerEnumerator, allocator: Allocator, mol: *const Mol, taut: *Mol, state: *const State) Allocator.Error!bool {
        var modified = false;
        var conjugated: ?[]bool = null;
        defer if (conjugated) |c| allocator.free(c);
        for (state.modified_atoms, 0..) |m, i| {
            if (!m) continue;
            const ta = &taut.atoms.items[i];
            var sp2 = self.options.remove_sp3_stereo;
            if (!sp2) {
                if (conjugated == null) {
                    conjugated = try allocator.alloc(bool, taut.numBonds());
                    stereo.findConjugatedBonds(taut, conjugated.?);
                }
                sp2 = stereo.stericNumber(taut, @intCast(i)) == 3 or
                    (!stereo.isSp3(taut, conjugated.?, @intCast(i)) and stereo.stericNumber(taut, @intCast(i)) == 4);
            }
            if (sp2) {
                modified = modified or ta.chiral_tag != .none;
                ta.chiral_tag = .none;
            } else {
                const tag = mol.atoms.items[i].chiral_tag;
                modified = modified or ta.chiral_tag != tag;
                ta.chiral_tag = tag;
            }
        }
        for (state.modified_bonds, 0..) |m, bi| {
            if (!m) continue;
            const ob = mol.bonds.items[bi];
            const tb = &taut.bonds.items[bi];
            const preservable = ob.order == .double and ob.stereo != .none;
            if (tb.order != .double or self.options.remove_bond_stereo or !preservable) {
                modified = modified or tb.stereo != .none;
                tb.stereo = .none;
                tb.stereo_atoms = .{ 0, 0 };
                for ([2]AtomIdx{ tb.begin, tb.end }) |end| {
                    for (taut.bondsOf(end)) |obi| taut.bonds.items[obi].dir = .none;
                }
            } else {
                modified = modified or tb.stereo != ob.stereo or
                    !std.mem.eql(AtomIdx, &tb.stereo_atoms, &ob.stereo_atoms);
                tb.stereo = ob.stereo;
                tb.stereo_atoms = ob.stereo_atoms;
            }
        }
        try stereo.cleanup(allocator, taut);
        return modified;
    }

    // -----------------------------------------------------------------------
    // Canonical tautomer

    /// The tautomer with the best score: RDKit's `pickCanonical`. Ties are
    /// broken by the number of stereo marks (more is better) and then by
    /// canonical SMILES (first is better). The result is owned by
    /// `allocator`.
    pub fn pickCanonical(self: *const TautomerEnumerator, allocator: Allocator, result: *const Result, relevant: ?[]const bool) Error!Mol {
        std.debug.assert(result.len() > 0);
        var best: usize = 0;
        if (result.len() > 1) {
            var best_score: i32 = std.math.minInt(i32);
            var best_stereo: u32 = 0;
            // Each score's working memory is dropped before the next.
            var scratch_arena: std.heap.ArenaAllocator = .init(allocator);
            defer scratch_arena.deinit();
            for (result.tautomers, 0..) |*t, i| {
                _ = scratch_arena.reset(.retain_capacity);
                const score = try self.scoreWith(scratch_arena.allocator(), t, relevant);
                if (score < best_score) continue;
                const n_stereo = countStereo(t);
                const better = score > best_score or n_stereo > best_stereo or
                    (n_stereo == best_stereo and std.mem.lessThan(u8, result.smiles[i], result.smiles[best]));
                if (better) {
                    best_score = score;
                    best_stereo = n_stereo;
                    best = i;
                }
            }
        }
        var out = try result.tautomers[best].clone(allocator);
        errdefer out.deinit();
        try stereo.cleanup(allocator, &out);
        return out;
    }

    /// The canonical tautomer of a sanitized molecule (RDKit:
    /// `canonicalize`), owned by `allocator`. Atoms keep their order.
    pub fn canonicalize(self: *const TautomerEnumerator, allocator: Allocator, mol: *const Mol) Error!Mol {
        var result = try self.enumerate(allocator, mol);
        defer result.deinit();
        if (result.len() == 0) return mol.clone(allocator);
        const relevant = try self.relevantTerms(allocator, mol);
        defer allocator.free(relevant);
        return self.pickCanonical(allocator, &result, relevant);
    }

    /// `canonicalize` replacing the molecule.
    pub fn canonicalizeInPlace(self: *const TautomerEnumerator, allocator: Allocator, mol: *Mol) Error!void {
        const out = try self.canonicalize(allocator, mol);
        mol.deinit();
        mol.* = out;
    }

    /// RDKit's `scoreTautomer`: rings, substructure terms and hydrogens on
    /// P, S, Se and Te.
    pub fn scoreTautomer(self: *const TautomerEnumerator, allocator: Allocator, mol: *const Mol) Allocator.Error!i32 {
        return self.scoreWith(allocator, mol, null);
    }

    /// Which score terms can count for tautomers of `mol` (RDKit:
    /// `getRelevantSubstructTermIndices`): the elements are there and the
    /// connectivity pattern matches `mol`. Skipping the others changes no
    /// score except where a connectivity pattern asks for an aliphatic atom
    /// that only some tautomers have, which RDKit's `canonicalize` lives
    /// with too.
    fn relevantTerms(self: *const TautomerEnumerator, allocator: Allocator, mol: *const Mol) Allocator.Error![]bool {
        const out = try allocator.alloc(bool, self.terms.len);
        errdefer allocator.free(out);
        var present: [256]bool = @splat(false);
        for (mol.atoms.items) |a| present[a.atomic_num] = true;
        var copy = try mol.clone(allocator);
        defer copy.deinit();
        var target = try substructure.Target.init(allocator, &copy);
        defer target.deinit();
        for (self.terms, out) |*t, *o| {
            o.* = true;
            for (t.def.required_elements) |z| o.* = o.* and present[z];
            if (!o.*) continue;
            if (t.connectivity) |*c| o.* = try target.hasMatch(c, .{});
        }
        return out;
    }

    fn scoreWith(self: *const TautomerEnumerator, allocator: Allocator, mol: *const Mol, relevant: ?[]const bool) Allocator.Error!i32 {
        var copy = try mol.clone(allocator);
        defer copy.deinit();
        const info = try copy.ringInfo();
        var score: i32 = 0;

        // Rings: 100 for an aromatic ring, 150 more if it is all carbon.
        for (info.bond_rings) |ring| {
            var all_aromatic = true;
            var all_carbon = true;
            for (ring) |bi| {
                const b = copy.bonds.items[bi];
                if (!b.is_aromatic) {
                    all_aromatic = false;
                    break;
                }
                if (copy.atoms.items[b.begin].atomic_num != 6 or copy.atoms.items[b.end].atomic_num != 6) all_carbon = false;
            }
            if (all_aromatic) score += if (all_carbon) 250 else 100;
        }

        var target = try substructure.Target.init(allocator, &copy);
        defer target.deinit();
        for (self.terms, 0..) |*t, idx| {
            if (relevant) |r| if (!r[idx]) continue;
            // RDKit counts these by looking at the bonds and atoms rather
            // than with the patterns; the counts are the same except that
            // `[c]=!@[N]` takes aromatic nitrogen too.
            const n: usize = switch (idx) {
                2 => countDoubleOrAromatic(&copy, 6, 8),
                3 => countDoubleOrAromatic(&copy, 7, 8),
                4 => countDoubleOrAromatic(&copy, 15, 8),
                5 => countCarbonDoubleHetero(&copy),
                7 => countAromaticCarbonExocyclicN(&copy, info),
                8 => countMethyls(&copy),
                else => try target.countMatches(&t.query, .{}),
            };
            score += @as(i32, @intCast(n)) * t.def.score;
        }

        for (copy.atoms.items) |a| {
            switch (a.atomic_num) {
                15, 16, 34, 52 => score -= a.totalHs(),
                else => {},
            }
        }
        return score;
    }
};

/// The canonical SMILES tautomers are told apart by, with the enhanced stereo
/// groups when the molecule has any: tautomers that differ only in which
/// centres a group holds are different molecules. (RDKit keys by plain
/// SMILES and keeps whichever of such tautomers it finds first.)
fn keyOf(allocator: Allocator, mol: *Mol) Allocator.Error![]u8 {
    return smiles_writer.write(allocator, mol, .{
        .cx = mol.stereo_groups.items.len > 0,
        .cx_fields = .{ .coords = false, .radicals = false },
    });
}

fn countDoubleOrAromatic(mol: *const Mol, z1: u8, z2: u8) usize {
    var n: usize = 0;
    for (mol.bonds.items) |b| {
        if (b.order != .double and b.order != .aromatic) continue;
        const a1 = mol.atoms.items[b.begin].atomic_num;
        const a2 = mol.atoms.items[b.end].atomic_num;
        if ((a1 == z1 and a2 == z2) or (a1 == z2 and a2 == z1)) n += 1;
    }
    return n;
}

fn countCarbonDoubleHetero(mol: *const Mol) usize {
    var n: usize = 0;
    for (mol.bonds.items) |b| {
        if (b.order != .double) continue;
        const x = mol.atoms.items[b.begin];
        const y = mol.atoms.items[b.end];
        const fits = struct {
            fn f(c: mol_mod.Atom, het: mol_mod.Atom) bool {
                return c.atomic_num == 6 and !c.is_aromatic and het.atomic_num != 1 and het.atomic_num != 6;
            }
        }.f;
        if (fits(x, y) or fits(y, x)) n += 1;
    }
    return n;
}

fn countAromaticCarbonExocyclicN(mol: *const Mol, info: anytype) usize {
    var n: usize = 0;
    for (mol.bonds.items, 0..) |b, bi| {
        if (b.order != .double or info.isBondInRing(@intCast(bi))) continue;
        const x = mol.atoms.items[b.begin];
        const y = mol.atoms.items[b.end];
        if ((x.atomic_num == 6 and x.is_aromatic and y.atomic_num == 7) or
            (y.atomic_num == 6 and y.is_aromatic and x.atomic_num == 7)) n += 1;
    }
    return n;
}

fn countMethyls(mol: *const Mol) usize {
    var n: usize = 0;
    for (mol.atoms.items, 0..) |a, i| {
        if (a.atomic_num != 6) continue;
        if (mol.degree(@intCast(i)) + a.totalHs() != 4 or a.totalHs() != 3) continue;
        n += 1;
    }
    return n;
}

/// RDKit: `detail::countSpecifiedStereo`.
fn countStereo(mol: *const Mol) u32 {
    var n: u32 = 0;
    for (mol.atoms.items) |a| n += @intFromBool(a.chiral_tag != .none);
    for (mol.bonds.items) |b| n += @intFromBool(b.stereo != .none);
    return n;
}

/// The Kekule forms transforms are matched against: bond orders single and
/// double, aromatic flags kept (RDKit: `Kekulize(mol, false, canonical)`).
/// The first is chosen in canonical atom order, so that it does not depend
/// on how the molecule is numbered. With `limit` above 1 more follow, made
/// by flipping the double bonds of rings whose bonds alternate, up to
/// `limit` in all.
fn kekuleForms(allocator: Allocator, mol: *Mol, limit: usize) Error![]Mol {
    var forms: std.ArrayList(Mol) = .empty;
    errdefer {
        for (forms.items) |*f| f.deinit();
        forms.deinit(allocator);
    }
    var first = try canonicalKekule(allocator, mol);
    errdefer first.deinit();
    try forms.append(allocator, first);
    if (limit > 1) {
        const info = try mol.ringInfo();
        var i: usize = 0;
        while (i < forms.items.len and forms.items.len < limit) : (i += 1) {
            for (info.bond_rings) |ring| {
                if (forms.items.len >= limit) break;
                const base = &forms.items[i];
                if (ring.len % 2 != 0) continue;
                var alternates = true;
                for (ring, 0..) |bi, k| {
                    const b = base.bonds.items[bi];
                    const next = base.bonds.items[ring[(k + 1) % ring.len]];
                    if (!b.is_aromatic or (b.order != .single and b.order != .double) or b.order == next.order) {
                        alternates = false;
                        break;
                    }
                }
                if (!alternates) continue;
                var flipped = try base.clone(allocator);
                errdefer flipped.deinit();
                for (ring) |bi| {
                    const b = &flipped.bonds.items[bi];
                    b.order = if (b.order == .single) .double else .single;
                }
                var seen = false;
                for (forms.items) |*f| {
                    var same = true;
                    for (f.bonds.items, flipped.bonds.items) |x, y| same = same and x.order == y.order;
                    seen = seen or same;
                }
                if (seen) {
                    flipped.deinit();
                    continue;
                }
                try forms.append(allocator, flipped);
            }
        }
    }
    return forms.toOwnedSlice(allocator);
}

fn canonicalKekule(allocator: Allocator, mol: *Mol) Error!Mol {
    var out = try mol.clone(allocator);
    errdefer out.deinit();
    var aromatic = false;
    for (mol.bonds.items) |b| aromatic = aromatic or b.order == .aromatic;
    if (!aromatic) return out;

    var perm = try Permuted.init(allocator, mol);
    defer perm.deinit(allocator);
    try kekulize_mod.kekulize(allocator, &perm.mol, try perm.mol.ringInfo());
    for (out.bonds.items) |*b| {
        const pb = perm.mol.bonds.items[perm.mol.bondBetween(perm.new_of[b.begin], perm.new_of[b.end]).?];
        if (b.order == .aromatic) b.order = pb.order;
    }
    return out;
}

/// The sanitization of a product, done in canonical atom order: which
/// Kekule structure the kekulizer finds, and whether it finds one where
/// hydrogens sit in an aromatic system, must not depend on the numbering
/// (RDKit kekulizes in canonical order too). Chirality and cis/trans marks
/// play no part and are left as they are.
fn sanitizeCanonically(allocator: Allocator, mol: *Mol) Error!void {
    var perm = try Permuted.init(allocator, mol);
    defer perm.deinit(allocator);
    try sanitize_mod.sanitizeWith(allocator, &perm.mol, .{ .clean_up = false, .check_valence = false }, null);
    for (mol.atoms.items, 0..) |*a, i| {
        const pa = perm.mol.atoms.items[perm.new_of[i]];
        const tag = a.chiral_tag;
        a.* = pa;
        a.chiral_tag = tag;
    }
    for (mol.bonds.items) |*b| {
        const pb = perm.mol.bonds.items[perm.mol.bondBetween(perm.new_of[b.begin], perm.new_of[b.end]).?];
        b.order = pb.order;
        b.is_aromatic = pb.is_aromatic;
    }
    mol.invalidateRings();
}

/// A copy of a molecule with its atoms in canonical rank order and its bonds
/// sorted by their atoms, without stereo.
const Permuted = struct {
    mol: Mol,
    /// New index of every old atom.
    new_of: []AtomIdx,

    fn init(allocator: Allocator, mol: *Mol) Allocator.Error!Permuted {
        const n = mol.numAtoms();
        const rank = try canon.rankAtoms(allocator, mol, try mol.ringInfo(), .{});
        defer allocator.free(rank);
        const order = try allocator.alloc(AtomIdx, n);
        defer allocator.free(order);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        std.mem.sort(AtomIdx, order, @as([]const u32, rank), struct {
            fn lessThan(r: []const u32, a: AtomIdx, b: AtomIdx) bool {
                return r[a] < r[b];
            }
        }.lessThan);
        const new_of = try allocator.alloc(AtomIdx, n);
        errdefer allocator.free(new_of);
        for (order, 0..) |old, i| new_of[old] = @intCast(i);

        var perm = Mol.init(allocator);
        errdefer perm.deinit();
        for (order) |old| {
            var a = mol.atoms.items[old];
            a.chiral_tag = .none;
            a.nontet = .none;
            _ = try perm.addAtom(a);
        }
        const bond_order = try allocator.alloc(BondIdx, mol.numBonds());
        defer allocator.free(bond_order);
        for (bond_order, 0..) |*b, i| b.* = @intCast(i);
        const ctx: BondKey = .{ .mol = mol, .new_of = new_of };
        std.mem.sort(BondIdx, bond_order, ctx, BondKey.lessThan);
        for (bond_order) |bi| {
            const b = mol.bonds.items[bi];
            // A dative bond keeps its direction.
            const nb = try perm.addBond(new_of[b.begin], new_of[b.end], b.order);
            perm.bonds.items[nb].is_aromatic = b.is_aromatic;
        }
        return .{ .mol = perm, .new_of = new_of };
    }

    fn deinit(self: *Permuted, allocator: Allocator) void {
        self.mol.deinit();
        allocator.free(self.new_of);
    }

    const BondKey = struct {
        mol: *const Mol,
        new_of: []const AtomIdx,
        fn key(c: BondKey, bi: BondIdx) [2]AtomIdx {
            const b = c.mol.bonds.items[bi];
            const x = c.new_of[b.begin];
            const y = c.new_of[b.end];
            return .{ @min(x, y), @max(x, y) };
        }
        fn lessThan(c: BondKey, a: BondIdx, b: BondIdx) bool {
            const ka = c.key(a);
            const kb = c.key(b);
            return ka[0] < kb[0] or (ka[0] == kb[0] and ka[1] < kb[1]);
        }
    };
};

fn compileBuiltin(allocator: Allocator, pattern: []const u8) Allocator.Error!Query {
    return smarts.parse(allocator, pattern, null) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => unreachable,
    };
}

fn compileTransform(allocator: Allocator, d: TransformDef) TautomerEnumerator.InitError!Transform {
    var query = smarts.parse(allocator, d.smarts, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidTransform,
    };
    errdefer query.deinit();
    if (query.numAtoms() < 2) return error.InvalidTransform;
    var bonds: std.ArrayList(BondOrder) = .empty;
    errdefer bonds.deinit(allocator);
    for (d.bonds) |c| {
        try bonds.append(allocator, switch (c) {
            '-' => .single,
            '=' => .double,
            '#' => .triple,
            ':' => .aromatic,
            else => continue,
        });
    }
    if (bonds.items.len != 0 and bonds.items.len != query.numBonds()) return error.InvalidTransform;
    var charges: std.ArrayList(i8) = .empty;
    errdefer charges.deinit(allocator);
    for (d.charges) |c| {
        try charges.append(allocator, switch (c) {
            '+' => 1,
            '0' => 0,
            '-' => -1,
            else => return error.InvalidTransform,
        });
    }
    if (charges.items.len != 0 and charges.items.len != query.numAtoms()) return error.InvalidTransform;
    return .{
        .query = query,
        .bonds = try bonds.toOwnedSlice(allocator),
        .charges = try charges.toOwnedSlice(allocator),
    };
}

fn freeTransform(allocator: Allocator, t: *Transform) void {
    t.query.deinit();
    allocator.free(t.bonds);
    allocator.free(t.charges);
}

fn freeTerm(t: *Term) void {
    t.query.deinit();
    if (t.connectivity) |*c| c.deinit();
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

fn expectCanonical(te: *const TautomerEnumerator, input: []const u8, expected: []const u8) !void {
    const a = testing.allocator;
    errdefer std.debug.print("input: {s}\n", .{input});
    var m = try root.parseSmiles(a, input, .{});
    defer m.deinit();
    var out = try te.canonicalize(a, &m);
    defer out.deinit();
    const got = try smiles_writer.write(a, &out, .{});
    defer a.free(got);
    var e = try root.parseSmiles(a, expected, .{});
    defer e.deinit();
    const want = try smiles_writer.write(a, &e, .{});
    defer a.free(want);
    try testing.expectEqualStrings(want, got);
}

fn expectSet(te: *const TautomerEnumerator, input: []const u8, expected: []const []const u8) !void {
    const a = testing.allocator;
    errdefer std.debug.print("input: {s}\n", .{input});
    var m = try root.parseSmiles(a, input, .{});
    defer m.deinit();
    var result = try te.enumerate(a, &m);
    defer result.deinit();
    var want: std.ArrayList([]u8) = .empty;
    defer {
        for (want.items) |s| a.free(s);
        want.deinit(a);
    }
    for (expected) |s| {
        var e = try root.parseSmiles(a, s, .{});
        defer e.deinit();
        try want.append(a, try smiles_writer.write(a, &e, .{}));
    }
    std.mem.sort([]u8, want.items, {}, struct {
        fn lt(_: void, x: []u8, y: []u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);
    try testing.expectEqual(want.items.len, result.len());
    for (want.items, result.smiles) |w, g| try testing.expectEqualStrings(w, g);
}

// Expected values are RDKit 2026.09.2's (`TautomerEnumerator().Enumerate`
// and `.Canonicalize`).
test "tautomer enumeration" {
    var te = try TautomerEnumerator.init(testing.allocator, .{});
    defer te.deinit();
    // The para H shift needs an aliphatic chain: from phenol only the ortho
    // dienone is reached, from the para dienone all three.
    try expectSet(&te, "Oc1ccccc1", &.{ "O=C1C=CC=CC1", "Oc1ccccc1" });
    try expectSet(&te, "O=C1C=CCC=C1", &.{ "O=C1C=CC=CC1", "O=C1C=CCC=C1", "Oc1ccccc1" });
    try expectSet(&te, "CC(=O)C", &.{ "C=C(C)O", "CC(C)=O" });
    try expectSet(&te, "CC(O)=CC", &.{ "C=C(O)CC", "CC=C(C)O", "CCC(C)=O" });
    try expectSet(&te, "N=C(O)C", &.{ "C=C(N)O", "CC(=N)O", "CC(N)=O" });
    try expectSet(&te, "Oc1ccccn1", &.{ "O=c1cccc[nH]1", "Oc1ccccn1", "O=C1CC=CC=N1" });
    try expectSet(&te, "CCO", &.{"CCO"});
}

test "a truncated enumeration does not depend on atom order" {
    // GG4: with stereo marks, the products made first decide which atoms
    // count as modified for the next ones, hence their keys and the order
    // of the table; the matches are applied in canonical order.
    const a = testing.allocator;
    var te = try TautomerEnumerator.init(a, .{ .max_transforms = 4 });
    defer te.deinit();
    const smiles = "CCC[C@H](NC(=O)[C@@H]1C[C@@H]2CCCC[C@@H]2N1C(=O)[C@@H](NC(=O)[C@@H](NC(=O)C1C=C([N+](=O)[O-])C=N1)C1CCCCC1)C(C)(C)C)[C@@H](O)C(=O)NC1CC1";
    var m = try root.parseSmiles(a, smiles, .{});
    defer m.deinit();
    var first: ?Result = null;
    defer if (first) |*f| f.deinit();
    for (0..6) |seed| {
        const shuffled = try smiles_writer.write(a, &m, .{ .shuffle_seed = seed + 1 });
        defer a.free(shuffled);
        var input = try root.parseSmiles(a, shuffled, .{});
        defer input.deinit();
        var result = try te.enumerate(a, &input);
        if (first) |f| {
            defer result.deinit();
            try testing.expectEqual(f.len(), result.len());
            for (f.smiles, result.smiles) |x, y| try testing.expectEqualStrings(x, y);
        } else first = result;
    }
}

test "canonical tautomer" {
    var te = try TautomerEnumerator.init(testing.allocator, .{});
    defer te.deinit();
    try expectCanonical(&te, "Oc1ccccn1", "O=c1cccc[nH]1");
    try expectCanonical(&te, "CC(O)=CC", "CCC(C)=O");
    try expectCanonical(&te, "Oc1ccccc1", "Oc1ccccc1");
    try expectCanonical(&te, "O=C1C=CCC=C1", "Oc1ccccc1");
    try expectCanonical(&te, "N=C(O)C", "CC(N)=O");
    try expectCanonical(&te, "CCO", "CCO");
    // The same from either tautomer (5ZL's base). RDKit keeps the hydroxy
    // form it is given: its Kekule structure has C=[N+] at the hydroxylated
    // carbon, where no transform fits.
    try expectCanonical(&te, "C[n+]1ccc(OP(=O)(O)O)nc1O", "C[n+]1ccc([nH]c1=O)OP(=O)(O)O");
    try expectCanonical(&te, "C[n+]1ccc(OP(=O)(O)O)[nH]c1=O", "C[n+]1ccc([nH]c1=O)OP(=O)(O)O");
}
