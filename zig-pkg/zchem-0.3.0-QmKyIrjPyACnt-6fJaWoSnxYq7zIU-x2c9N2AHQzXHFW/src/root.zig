//! zchem: cheminformatics toolkit in Zig.
//!
//! Typical use:
//!
//! ```zig
//! var mol = try zchem.parseSmiles(allocator, "c1ccccc1O", .{});
//! defer mol.deinit();
//! const smiles = try zchem.writeSmiles(allocator, &mol, .{});
//! defer allocator.free(smiles);
//!
//! var phenol = try zchem.parseSmarts(allocator, "c[OX2H]", .{});
//! defer phenol.deinit();
//! const found = try zchem.hasSubstructMatch(allocator, &mol, &phenol, .{});
//! const weight = zchem.descriptors.molWeight(&mol);
//! const fp = try zchem.fingerprint.morganBitVector(2048, allocator, &mol, .{});
//! var labels = try zchem.cip.assign(allocator, &mol, .{}); // R/S and E/Z
//! defer labels.deinit();
//! ```
//!
//! Molfiles work the same way through `parseMolfile` and `writeMolfile`; SD
//! files are read with `SdfReader` and written with `SdfWriter`. `buildMol`
//! takes atom and bond tables directly, and `ccd` reads chemical components
//! in the wwPDB dictionary format. `xyz`, `mol2` and `pdb` read and write
//! those formats; `determine_bonds` finds bonds from 3D coordinates.

const std = @import("std");

/// The version of zchem, e.g. "0.1.0".
pub const version = @import("version.zig").string;

pub const element = @import("element.zig");
pub const mol = @import("mol.zig");
pub const smiles_parser = @import("smiles_parser.zig");
pub const smiles_writer = @import("smiles_writer.zig");
pub const valence = @import("valence.zig");
pub const rings = @import("rings.zig");
pub const kekulize = @import("kekulize.zig");
pub const aromaticity = @import("aromaticity.zig");
pub const aromaticity_models = @import("aromaticity_models.zig");
pub const graph = @import("graph.zig");
pub const canon = @import("canon.zig");
pub const stereo = @import("stereo.zig");
pub const cage_locks = @import("cage_locks.zig");
pub const hydrogens = @import("hydrogens.zig");
pub const sanitize_mod = @import("sanitize.zig");
pub const coord_stereo = @import("coord_stereo.zig");
pub const atrop = @import("atrop.zig");
/// Square planar, trigonal bipyramidal and octahedral stereo (`@SP`, `@TB`,
/// `@OH`): permutation tables, reordering, 3D perception.
pub const nontetrahedral = @import("nontetrahedral.zig");
pub const depict = @import("depict.zig");
/// Depictions that follow a reference, and straightening (`depict_align.zig`).
pub const depict_align = @import("depict_align.zig");
pub const molfile = @import("molfile.zig");
pub const sdf = @import("sdf.zig");
/// Query molecules from Mol blocks and back (`molfile_query.zig`).
pub const molfile_query = @import("molfile_query.zig");
pub const generic_groups = @import("generic_groups.zig");
pub const query = @import("query.zig");
pub const smarts = @import("smarts.zig");
pub const smarts_writer = @import("smarts_writer.zig");
pub const query_adjust = @import("query_adjust.zig");
pub const abbreviations = @import("abbreviations.zig");
pub const tautomer_query = @import("tautomer_query.zig");
pub const substructure = @import("substructure.zig");
pub const descriptors = @import("descriptors.zig");
pub const crippen = @import("crippen.zig");
pub const fingerprint = @import("fingerprint.zig");
pub const cip = @import("cip.zig");
pub const builder = @import("builder.zig");
pub const ccd = @import("ccd.zig");
pub const serialize = @import("serialize.zig");
pub const svg = @import("svg.zig");
pub const standardize = @import("standardize.zig");
pub const protonation = @import("protonation.zig");
pub const selfies = @import("selfies.zig");
pub const deepsmiles = @import("deepsmiles.zig");
pub const tautomer = @import("tautomer.zig");
pub const cxsmiles = @import("cxsmiles.zig");
pub const reaction = @import("reaction.zig");
pub const reaction_io = @import("reaction_io.zig");
pub const reaction_mdl = @import("reaction_mdl.zig");
pub const reaction_utils = @import("reaction_utils.zig");
pub const reaction_fingerprint = @import("reaction_fingerprint.zig");
pub const reaction_enumerate = @import("reaction_enumerate.zig");
pub const reaction_template = @import("reaction_template.zig");
pub const reaction_retro = @import("reaction_retro.zig");
pub const reaction_canon = @import("reaction_canon.zig");
pub const scaffold = @import("scaffold.zig");
/// Scaffold networks (RDKit's `rdScaffoldNetwork`).
pub const scaffold_network = @import("scaffold_network.zig");
/// Scaffold trees (Schuffenhauer et al. 2007; ScaffoldGraph's rules).
pub const scaffold_tree = @import("scaffold_tree.zig");
/// Ring systems and Cremer-Pople ring puckering.
pub const ring_analysis = @import("ring_analysis.zig");
/// Functional groups after Ertl (2017), RDKit's `Contrib/IFG`.
pub const functional_groups = @import("functional_groups.zig");
pub const topological = @import("topological.zig");
pub const qed = @import("qed.zig");
pub const gasteiger = @import("gasteiger.zig");
pub const surface = @import("surface.zig");
pub const forcefield = @import("forcefield.zig");
pub const embed = @import("embed.zig");
pub const mordred = @import("mordred.zig");
pub const mcs = @import("mcs.zig");
pub const rascal = @import("rascal.zig");
pub const rascal_cluster = @import("rascal_cluster.zig");
pub const fraggle = @import("fraggle.zig");
pub const substruct_library = @import("substruct_library.zig");
pub const diversity = @import("diversity.zig");
/// Featurization of molecule files into dense matrices (spec strings, NumPy output).
pub const featurize = @import("featurize.zig");
/// Train/validation/test and k-fold splits of datasets.
pub const dataset_split = @import("dataset_split.zig");
/// Duplicates, filters and summaries of molecule datasets.
pub const dataset = @import("dataset.zig");
pub const filter_catalog = @import("filter_catalog.zig");
pub const sascore = @import("sascore.zig");
pub const npscore = @import("npscore.zig");
pub const property_models = @import("property_models.zig");
pub const bottcher = @import("bottcher.zig");
pub const rules = @import("rules.zig");
pub const features = @import("features.zig");
pub const featmap = @import("featmap.zig");
pub const pharm3d = @import("pharm3d.zig");
/// Superposition and RMSD (`align.zig`; `align` is a keyword).
pub const alignment = @import("align.zig");
pub const small_eigen = @import("small_eigen.zig");
pub const descriptors3d = @import("descriptors3d.zig");
pub const descriptors3d_vectors = @import("descriptors3d_vectors.zig");
pub const autocorr2d = @import("autocorr2d.zig");
pub const sasa = @import("sasa.zig");
pub const dclv = @import("dclv.zig");
/// Coordination numbers, EEQ charges and polarizabilities after kallisto.
pub const kallisto = @import("kallisto.zig");
/// Hydrogen-bond strengths and hydration free energy after Jazzy.
pub const jazzy = @import("jazzy.zig");
pub const determine_bonds = @import("determine_bonds.zig");
pub const xyz = @import("xyz.zig");
pub const mol2 = @import("mol2.zig");
pub const pdb = @import("pdb.zig");
pub const sequence = @import("sequence.zig");
pub const xml = @import("xml.zig");
pub const cdxml = @import("cdxml.zig");
pub const mrv = @import("mrv.zig");
pub const mrv_reaction = @import("mrv_reaction.zig");
/// Torsion fingerprints and TFD (`TorsionFingerprints.py`).
pub const tfd = @import("tfd.zig");
/// Conformer ensembles: RMSD and TFD matrices, clustering, Boltzmann
/// weights, torsion scans, rotor search (`conformers.zig`).
pub const conformers = @import("conformers.zig");
/// Open3DAlign (`O3AAlignMolecules.cpp`).
pub const o3a = @import("o3a.zig");
pub const fragment = @import("fragment.zig");
pub const brics = @import("brics.zig");
/// `BRICSBuild`: molecules built from BRICS fragments.
pub const brics_build = @import("brics_build.zig");
/// `Chem.molzip`: join molecules at labelled dummy atoms.
pub const molzip = @import("molzip.zig");
/// `MolEnumerator`: the molecules a V3000 Molfile describes with position
/// variation, link nodes and repeat units.
pub const mol_enumerator = @import("mol_enumerator.zig");
pub const recap = @import("recap.zig");
pub const stereoisomers = @import("stereoisomers.zig");
pub const estate = @import("estate.zig");
pub const bcut = @import("bcut.zig");
pub const fragments = @import("fragments.zig");
pub const spacial_score = @import("spacial_score.zig");
/// Every relevant cycle (RDKit's default ring set, for ring counts).
pub const relevant_cycles = @import("relevant_cycles.zig");
/// Potential stereo atoms of RDKit's new stereo perception
/// (`FindPotentialStereo`), for `SPS` and stereocentre counts.
pub const potential_stereo = @import("potential_stereo.zig");
/// Centroid, canonical orientation, bond length, angle and dihedral setters
/// (RDKit's `MolTransforms`).
pub const mol_transforms = @import("mol_transforms.zig");
/// USR and USRCAT shape descriptors (RDKit's `GetUSR`, `GetUSRCAT`).
pub const usr = @import("usr.zig");
/// Shape encoding on a grid and shape Tanimoto, Tversky and protrusion
/// distances (RDKit's `ShapeHelpers`).
pub const shape = @import("shape.zig");
/// All descriptors of RDKit's `Descriptors.CalcMolDescriptors`.
pub const rdkit_descriptors = @import("descriptor_list.zig");
pub const rgroup = @import("rgroup.zig");
pub const rgroup_decomp = @import("rgroup_decomp.zig");
pub const mmpa = @import("mmpa.zig");
pub const resonance = @import("resonance.zig");
pub const molhash = @import("molhash.zig");
pub const reghash = @import("reghash.zig");
pub const json = @import("json.zig");
/// InChI and InChIKey through the IUPAC library (`zig build -Dinchi=PATH`;
/// `inchi.available` is false without it).
pub const inchi = @import("inchi.zig");
/// Parallel batch processing with results in input order: a worker pool on
/// `std.Io`, per-worker arenas and a chunked line-streaming driver.
pub const parallel = @import("parallel.zig");
/// On-disk fingerprint index for Tanimoto, Dice and Tversky searches
/// (threshold and k-nearest) and substructure screening.
pub const fpindex = @import("fpindex.zig");
/// Molecular formulas with masses, RDBE and composition.
pub const formula = @import("formula.zig");
/// Isotope patterns of formulas (fine structure and centroided).
pub const isotope_pattern = @import("isotope_pattern.zig");
/// Mass spectrometry adducts (`[M+H]+`) applied to formulas.
pub const adduct = @import("adduct.zig");
/// Candidate formulas for an accurate mass, with the Seven Golden Rules.
pub const formula_search = @import("formula_search.zig");
/// Atom and bond values as RDKit's getters report them (hybridization,
/// chirality tag in RDKit's bond order, bond type and legacy E/Z stereo,
/// conjugation, mass), with RDKit's enum numbers.
pub const rdkit_props = @import("rdkit_props.zig");
/// RDKit's legacy CIP ranks and R/S, E/Z labels (`_CIPCode`).
pub const legacy_cip = @import("legacy_cip.zig");

pub const Mol = mol.Mol;
pub const Atom = mol.Atom;
pub const Bond = mol.Bond;
pub const StereoGroup = mol.StereoGroup;
pub const StereoGroupKind = mol.StereoGroupKind;
pub const AtomIdx = mol.AtomIdx;
pub const BondIdx = mol.BondIdx;
pub const Query = query.Query;
pub const MatchOptions = substructure.Options;
pub const MatchList = substructure.MatchList;

pub const ParseError = smiles_parser.ParseError || sanitize_mod.SanitizeError;

/// Why parsing failed, when it did.
pub const Diagnostic = struct {
    /// Byte offset into the SMILES or SMARTS for syntax errors.
    pos: ?usize = null,
    /// Line of the Molfile, starting at 1, for format errors.
    line: ?usize = null,
    /// Offending atom for chemistry errors, indexed as written in the input
    /// with explicit hydrogens already folded away.
    atom: ?AtomIdx = null,
    message: []const u8 = "",
};

pub const ParseOptions = struct {
    /// Check valences and perceive aromaticity and stereo. Without it the
    /// molecule is the bare graph as written.
    sanitize: bool = true,
    /// Fold ordinary explicit hydrogens (`[H]`) into hydrogen counts.
    remove_hs: bool = true,
    /// SMILES only: `.rdkit` reads lone-pair stereocentres with a
    /// ring-closure digit the way RDKit writes them; see
    /// `smiles_parser.Dialect`.
    smiles_dialect: smiles_parser.Dialect = .opensmiles,
    /// SMILES only: read a CXSMILES extension block (`C[C@H](O)F |&1:1|`)
    /// after the SMILES and a space; see `cxsmiles` for what is read. On by
    /// default, as RDKit's `allowCXSMILES`. Without it, text after the
    /// SMILES is an error.
    cx_extensions: bool = true,
    /// SMILES only: refuse extension blocks with features that cannot be
    /// read faithfully (RDKit's `strictCXSMILES`, also on by default).
    /// Without it, such fields are skipped and a malformed block is ignored.
    strict_cx: bool = true,
    /// Accept what sanitization rejects (an atom over its valence, an
    /// aromatic system without a Kekule structure, an aromatic atom outside
    /// a ring) and mark it on the atoms instead; see
    /// `sanitize.Options.lenient`. Syntax errors still fail.
    lenient: bool = false,
    diagnostic: ?*Diagnostic = null,
    /// SMILES only: receives, for every bond of the result, the index
    /// RDKit's `MolFromSmiles` gives the same bond (its bonds as written,
    /// then the ring closures by ring number; explicit hydrogens removed
    /// as here). Chirality tags as RDKit stores them are relative to that
    /// order: see `rdkit_props.chiralTag`. Cleared first; the caller owns
    /// the list, which is filled with the allocator given to the parser.
    rdkit_bond_order: ?*std.ArrayList(u32) = null,
    /// SMILES only: receives, for every atom of the result, the chirality
    /// tag RDKit's `MolFromSmiles` stores on it (`GetChiralTag`), relative
    /// to RDKit's bond order: the tetrahedral marks RDKit keeps, which are
    /// not always the ones zchem keeps ("Cage bridgeheads", redundant ring
    /// marks, nitrogens bound to metals and others in
    /// docs/rdkit-differences.md). Found by running RDKit's legacy clean-up
    /// (`legacy_cip.cleanupLikeRdkit`) on a copy of the molecule with its
    /// marks as read; the molecule returned is the same with or without
    /// this option. Use with `.smiles_dialect = .rdkit` to read lone-pair
    /// centres as RDKit does. Cleared first; the caller owns the list.
    rdkit_chiral_tags: ?*std.ArrayList(rdkit_props.ChiralType) = null,
    /// SMILES only, with `rdkit_chiral_tags`: receives RDKit's
    /// `GetHybridization` of every atom. RDKit perceives it during
    /// sanitization, with the tetrahedral marks as read (a marked
    /// four-coordinate atom is SP3), before its clean-up drops marks;
    /// `rdkit_props.hybridization` of the molecule returned uses zchem's
    /// marks, which differs where a mark zchem drops was on such an atom.
    rdkit_hybridizations: ?*std.ArrayList(rdkit_props.Hybridization) = null,
};

/// Parses a SMILES string, optionally followed by CXSMILES extensions, into
/// a molecule owned by `allocator`. Anything after the extension block (a
/// name) is an error; `cxsmiles.split` takes a line apart.
pub fn parseSmiles(allocator: std.mem.Allocator, smiles: []const u8, options: ParseOptions) ParseError!Mol {
    var text = smiles;
    var block: ?[]const u8 = null;
    var block_pos: usize = 0;
    if (options.cx_extensions) {
        const parts = cxsmiles.split(smiles);
        if (parts.rest.len != 0) {
            if (options.diagnostic) |d| d.* = .{
                .pos = @intFromPtr(parts.rest.ptr) - @intFromPtr(smiles.ptr),
                .message = "text after the SMILES",
            };
            return error.InvalidSmiles;
        }
        text = parts.smiles;
        block = parts.block;
        block_pos = parts.block_pos;
    }
    var pdiag: smiles_parser.Diagnostic = .{};
    var closing_begins: std.ArrayList(BondIdx) = .empty;
    defer closing_begins.deinit(allocator);
    var raw_order: std.ArrayList(u32) = .empty;
    defer raw_order.deinit(allocator);
    var written_marks: std.ArrayList(AtomIdx) = .empty;
    defer written_marks.deinit(allocator);
    var m = smiles_parser.parseRawOptions(allocator, text, .{
        .dialect = options.smiles_dialect,
        .diagnostic = &pdiag,
        .closing_begins = if (block != null) &closing_begins else null,
        .rdkit_bond_order = if (options.rdkit_bond_order != null or options.rdkit_chiral_tags != null) &raw_order else null,
        .written_marks = if (options.rdkit_chiral_tags != null) &written_marks else null,
    }) catch |err| {
        if (options.diagnostic) |d| d.* = .{ .pos = pdiag.pos, .message = pdiag.message };
        return err;
    };
    errdefer m.deinit();
    // For `rdkit_bond_order`: the raw bonds by their atoms, and where each
    // atom of the result came from.
    const wants_rdkit = options.rdkit_bond_order != null or options.rdkit_chiral_tags != null;
    var tracker: ?RdkitBondTracker = if (wants_rdkit) try RdkitBondTracker.init(allocator, &m, raw_order.items) else null;
    defer if (tracker) |*t| t.deinit(allocator);
    const origin: ?[]AtomIdx = if (tracker) |t| t.origin else null;
    var applied: cxsmiles.Applied = .{};
    defer applied.deinit(allocator);
    if (block) |b| {
        applied = cxsmiles.apply(&m, b, .{ .strict = options.strict_cx, .diagnostic = &pdiag, .base = block_pos }) catch |err| {
            if (options.diagnostic) |d| d.* = .{ .pos = pdiag.pos, .message = pdiag.message };
            return err;
        };
    }
    if (!options.sanitize) {
        if (tracker) |*t| {
            if (options.rdkit_chiral_tags) |out| {
                var tags = try RdkitTags.init(allocator, &m, t, false, written_marks.items);
                defer tags.deinit(allocator);
                try tags.finish(allocator, &m, t, out, options.rdkit_hybridizations);
            }
            if (options.rdkit_bond_order) |out| try t.finish(allocator, &m, out);
        }
        return m;
    }

    stereo.assignBondStereoFromDirections(&m);
    if (applied.coords) {
        // As RDKit does: a 3D geometry decides the chirality of every atom,
        // and in a 2D drawing a wedge decides that of its atom.
        var vdiag: valence.Diagnostic = .{};
        valence.update(&m, false, &vdiag) catch |err| {
            if (options.diagnostic) |d| d.* = .{ .atom = vdiag.atom, .message = builder.sanitizeMessage(err) };
            return err;
        };
        if (m.coords_3d) {
            coord_stereo.assignChiralTagsFrom3D(&m, applied.wedges);
        } else if (applied.wedges) |w| {
            try coord_stereo.assignChiralTagsFromWedges(allocator, &m, w);
        }
        if (applied.wedges) |w| coord_stereo.assignAtropisomers(&m, w);
    } else if (applied.plain_wedges) |w| {
        cxsmiles.applyAtropWedgesNoCoords(&m, w, closing_begins.items);
    }
    if (applied.wedges) |w| cxsmiles.applyWavyBonds(&m, w);
    if (options.remove_hs) _ = try hydrogens.removeHsTracked(&m, origin);
    var sdiag: sanitize_mod.Diagnostic = .{};
    sanitize_mod.sanitizeWith(allocator, &m, .{ .lenient = options.lenient }, &sdiag) catch |err| {
        if (options.diagnostic) |d| d.* = .{
            .atom = sdiag.atom,
            .message = switch (err) {
                error.InvalidValence => "atom has more bonds than its valence allows",
                error.CannotKekulize => "aromatic system cannot be kekulized",
                error.AromaticOutsideRing => "aromatic atom or bond outside a ring",
                error.OutOfMemory => "out of memory",
            },
        };
        return err;
    };
    // RDKit's marks, from the marks as read.
    var rdkit_tags: ?RdkitTags = if (options.rdkit_chiral_tags != null) try RdkitTags.init(allocator, &m, &tracker.?, true, written_marks.items) else null;
    defer if (rdkit_tags) |*r| r.deinit(allocator);
    try stereo.cleanup(allocator, &m);
    // A hydrogen kept to carry a cis/trans mark that clean-up then removed.
    if (options.remove_hs) _ = try hydrogens.removeHsTracked(&m, origin);
    if (tracker) |*t| {
        if (rdkit_tags) |*r| try r.finish(allocator, &m, t, options.rdkit_chiral_tags.?, options.rdkit_hybridizations);
        if (options.rdkit_bond_order) |out| try t.finish(allocator, &m, out);
    }
    return m;
}

/// RDKit's chirality tags for `ParseOptions.rdkit_chiral_tags`, by the
/// atom's index in the raw SMILES graph.
const RdkitTags = struct {
    /// Raw atom index to RDKit's tag, for the atoms present when taken.
    by_raw: std.AutoHashMapUnmanaged(AtomIdx, rdkit_props.ChiralType),
    /// Raw atom index to RDKit's hybridization (from the marks as read).
    hyb_by_raw: std.AutoHashMapUnmanaged(AtomIdx, rdkit_props.Hybridization),

    /// Takes the tags of `m` as RDKit would leave them: with `clean`, after
    /// RDKit's legacy clean-up on a copy (the molecule is sanitized and its
    /// marks are as read), otherwise as they are.
    /// `written` lists the raw atoms written with a tetrahedral mark.
    fn init(allocator: std.mem.Allocator, m: *const Mol, tracker: *const RdkitBondTracker, clean: bool, written: []const AtomIdx) std.mem.Allocator.Error!RdkitTags {
        var copy = try m.clone(allocator);
        defer copy.deinit();
        var hyb_by_raw: std.AutoHashMapUnmanaged(AtomIdx, rdkit_props.Hybridization) = .empty;
        errdefer hyb_by_raw.deinit(allocator);
        {
            // RDKit's hybridization sees every mark as written, also those
            // zchem's reader drops as unreadable (two hydrogens, five
            // places): a stand-in mark for those, on a second copy.
            var marked = try copy.clone(allocator);
            defer marked.deinit();
            for (marked.atoms.items, 0..) |*a, i| {
                if (a.chiral_tag == .none and a.nontet.shape == .none and
                    std.mem.indexOfScalar(AtomIdx, written, tracker.origin[i]) != null) a.chiral_tag = .ccw;
            }
            const hyb = try rdkit_props.hybridizations(allocator, &marked);
            defer allocator.free(hyb);
            for (hyb, 0..) |h, i| try hyb_by_raw.put(allocator, tracker.origin[i], h);
        }
        if (clean) try legacy_cip.cleanupLikeRdkit(allocator, &copy);
        var order: std.ArrayList(u32) = .empty;
        defer order.deinit(allocator);
        try tracker.finish(allocator, &copy, &order);
        var by_raw: std.AutoHashMapUnmanaged(AtomIdx, rdkit_props.ChiralType) = .empty;
        errdefer by_raw.deinit(allocator);
        for (0..copy.numAtoms()) |i| {
            const tag = rdkit_props.chiralTag(&copy, @intCast(i), order.items);
            if (tag != .unspecified) try by_raw.put(allocator, tracker.origin[i], tag);
        }
        return .{ .by_raw = by_raw, .hyb_by_raw = hyb_by_raw };
    }

    fn deinit(self: *RdkitTags, allocator: std.mem.Allocator) void {
        self.by_raw.deinit(allocator);
        self.hyb_by_raw.deinit(allocator);
    }

    /// One tag per atom of `m`, the parsed molecule.
    fn finish(self: *const RdkitTags, allocator: std.mem.Allocator, m: *const Mol, tracker: *const RdkitBondTracker, out: *std.ArrayList(rdkit_props.ChiralType), hyb_out: ?*std.ArrayList(rdkit_props.Hybridization)) std.mem.Allocator.Error!void {
        if (hyb_out) |h| {
            h.clearRetainingCapacity();
            try h.resize(allocator, m.numAtoms());
            for (h.items, 0..) |*x, i| x.* = self.hyb_by_raw.get(tracker.origin[i]) orelse .unspecified;
        }
        out.clearRetainingCapacity();
        try out.resize(allocator, m.numAtoms());
        for (out.items, 0..) |*o, i| {
            const own = rdkit_props.chiralTag(m, @intCast(i), null);
            o.* = switch (own) {
                .square_planar, .trigonal_bipyramidal, .octahedral => own,
                else => self.by_raw.get(tracker.origin[i]) orelse .unspecified,
            };
        }
    }
};

/// Carries RDKit's bond numbering of the raw SMILES graph through the
/// removal of hydrogens in `parseSmiles` (RDKit's `RemoveHs` keeps the
/// relative order of the bonds that stay, as `hydrogens.removeHs` does).
const RdkitBondTracker = struct {
    /// Raw atom pair (smaller index first) to RDKit's raw bond index.
    raw: std.AutoHashMapUnmanaged([2]AtomIdx, u32),
    origin: []AtomIdx,

    fn init(allocator: std.mem.Allocator, m: *const Mol, raw_order: []const u32) std.mem.Allocator.Error!RdkitBondTracker {
        var raw: std.AutoHashMapUnmanaged([2]AtomIdx, u32) = .empty;
        errdefer raw.deinit(allocator);
        try raw.ensureTotalCapacity(allocator, m.numBonds());
        for (m.bonds.items, raw_order) |b, r| raw.putAssumeCapacity(.{ @min(b.begin, b.end), @max(b.begin, b.end) }, r);
        const origin = try allocator.alloc(AtomIdx, m.numAtoms());
        for (origin, 0..) |*o, i| o.* = @intCast(i);
        return .{ .raw = raw, .origin = origin };
    }

    fn deinit(self: *RdkitBondTracker, allocator: std.mem.Allocator) void {
        self.raw.deinit(allocator);
        allocator.free(self.origin);
    }

    /// Ranks the bonds of `m` by their raw RDKit index. The parsing
    /// pipeline only removes atoms, so every bond is found; one that is
    /// not would go last.
    fn finish(self: *const RdkitBondTracker, allocator: std.mem.Allocator, m: *const Mol, out: *std.ArrayList(u32)) std.mem.Allocator.Error!void {
        const n = m.numBonds();
        const keys = try allocator.alloc(u64, n);
        defer allocator.free(keys);
        for (m.bonds.items, keys, 0..) |b, *k, i| {
            const x = self.origin[b.begin];
            const y = self.origin[b.end];
            const r: u64 = self.raw.get(.{ @min(x, y), @max(x, y) }) orelse std.math.maxInt(u32);
            k.* = (r << 32) | i;
        }
        std.mem.sort(u64, keys, {}, std.sort.asc(u64));
        out.clearRetainingCapacity();
        try out.resize(allocator, n);
        for (keys, 0..) |k, rank| out.items[@as(u32, @truncate(k))] = @intCast(rank);
    }
};

pub const WriteOptions = smiles_writer.Options;

/// Writes a molecule as SMILES, canonical by default. The caller owns the
/// returned string.
pub fn writeSmiles(allocator: std.mem.Allocator, m: *Mol, options: WriteOptions) std.mem.Allocator.Error![]u8 {
    return smiles_writer.write(allocator, m, options);
}

pub const SmilesOutput = smiles_writer.Output;

/// `writeSmiles`, also returning the order in which the atoms were written
/// (RDKit's `_smilesAtomOutputOrder`). The caller owns the result.
pub fn writeSmilesWithOrder(allocator: std.mem.Allocator, m: *Mol, options: WriteOptions) std.mem.Allocator.Error!SmilesOutput {
    return smiles_writer.writeWithOrder(allocator, m, options);
}

/// Writes a query as SMARTS that reads back as a query matching the same
/// atoms (RDKit's `MolToSmarts` on a query). The caller owns the string.
pub fn writeSmarts(allocator: std.mem.Allocator, q: *const Query) std.mem.Allocator.Error![]u8 {
    return smarts_writer.write(allocator, q);
}

/// Writes a molecule as SMARTS (RDKit's `MolToSmarts`): the query the
/// molecule makes as a pattern, see `queryFromMol`.
pub fn molToSmarts(allocator: std.mem.Allocator, m: *const Mol) std.mem.Allocator.Error![]u8 {
    return smarts_writer.writeMol(allocator, m);
}

pub const SmartsOptions = struct {
    diagnostic: ?*Diagnostic = null,
};

/// Parses a SMARTS string into a substructure query owned by `allocator`.
pub fn parseSmarts(allocator: std.mem.Allocator, pattern: []const u8, options: SmartsOptions) smarts.ParseError!Query {
    var diag: smarts.Diagnostic = .{};
    return smarts.parse(allocator, pattern, &diag) catch |err| {
        if (options.diagnostic) |d| d.* = .{ .pos = diag.pos, .message = diag.message };
        return err;
    };
}

/// Turns a molecule into a query the way RDKit treats a molecule passed as
/// a substructure pattern; see `query.fromMol` for what is compared.
pub fn queryFromMol(allocator: std.mem.Allocator, m: *const Mol) std.mem.Allocator.Error!Query {
    return query.fromMol(allocator, m);
}

/// Whether the query occurs in the sanitized molecule. To run several
/// queries against one molecule, build a `substructure.Target` once.
pub fn hasSubstructMatch(allocator: std.mem.Allocator, m: *Mol, q: *const Query, options: MatchOptions) std.mem.Allocator.Error!bool {
    return substructure.hasMatch(allocator, m, q, options);
}

/// Target atoms of one match, indexed by query atom, or null when there is
/// none. The caller owns the slice.
pub fn getSubstructMatch(allocator: std.mem.Allocator, m: *Mol, q: *const Query, options: MatchOptions) std.mem.Allocator.Error!?[]AtomIdx {
    return substructure.firstMatch(allocator, m, q, options);
}

/// All matches, at most `options.max_matches`; unique atom sets by default.
pub fn getSubstructMatches(allocator: std.mem.Allocator, m: *Mol, q: *const Query, options: MatchOptions) std.mem.Allocator.Error!MatchList {
    return substructure.allMatches(allocator, m, q, options);
}

/// Number of matches, at most `options.max_matches`.
pub fn countSubstructMatches(allocator: std.mem.Allocator, m: *Mol, q: *const Query, options: MatchOptions) std.mem.Allocator.Error!usize {
    return substructure.countMatches(allocator, m, q, options);
}

pub const MolfileParseError = molfile.Error;

/// Parses an MDL Molfile (V2000 or V3000) into a molecule owned by
/// `allocator`. Coordinates are kept on the molecule; chirality is read from
/// wedge bonds (2D) or from the geometry (3D), cis/trans from the atom
/// positions.
pub fn parseMolfile(allocator: std.mem.Allocator, text: []const u8, options: ParseOptions) MolfileParseError!Mol {
    var mdiag: molfile.Diagnostic = .{};
    return molfile.parse(allocator, text, .{
        .sanitize = options.sanitize,
        .remove_hs = options.remove_hs,
        .lenient = options.lenient,
        .diagnostic = &mdiag,
    }) catch |err| {
        if (options.diagnostic) |d| d.* = .{ .line = mdiag.line, .atom = mdiag.atom, .message = mdiag.message };
        return err;
    };
}

pub const MolfileWriteOptions = molfile.WriteOptions;
pub const MolfileWriteError = molfile.WriteError;

/// Writes a molecule as an MDL Molfile; see `molfile.write` for what is and
/// is not preserved. The caller owns the returned text.
pub fn writeMolfile(allocator: std.mem.Allocator, m: *Mol, options: MolfileWriteOptions) MolfileWriteError![]u8 {
    return molfile.write(allocator, m, options);
}

pub const DepictOptions = depict.Options;
pub const DepictReport = depict.Report;

/// Generates a 2D depiction and stores it as the molecule's coordinates,
/// replacing any it had; see `depict` for the layout. `writeMolfile` does
/// this on its own for a molecule without coordinates.
pub fn compute2DCoords(allocator: std.mem.Allocator, m: *Mol, options: DepictOptions) std.mem.Allocator.Error!DepictReport {
    return depict.compute2DCoords(allocator, m, options);
}

pub const AtomSpec = builder.AtomSpec;
pub const BondSpec = builder.BondSpec;
pub const BuildOptions = builder.Options;
pub const BuildError = builder.Error;

/// Builds a molecule owned by `allocator` from an atom and a bond table,
/// with stereo read from 3D coordinates when `options.coords` has them; see
/// `builder` for the options.
pub fn buildMol(allocator: std.mem.Allocator, atoms: []const AtomSpec, bonds: []const BondSpec, options: BuildOptions) BuildError!Mol {
    return builder.build(allocator, atoms, bonds, options);
}

pub const SdfReader = sdf.Reader;
pub const SdfWriter = sdf.Writer;
pub const SdfRecord = sdf.Record;
pub const SdfField = sdf.Field;

test {
    std.testing.refAllDecls(@This());
    _ = @import("tests.zig");
}
