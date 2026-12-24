//! Help texts of the command line tool.
//!
//! `zchem --help` prints `overview`: one line per command of `commands`,
//! grouped by `Group`, and the rules every command follows. `zchem COMMAND
//! --help` (and `zchem help COMMAND`) prints the command's synopsis and
//! `text` (`writeCommand`). A command whose `text` is null prints its own
//! help (the commands in `src/cli_*.zig` with sub-commands or a shared
//! help page); its entry only gives the overview line.
//!
//! Adding a command is one entry here plus its dispatch line in `main.zig`.

const std = @import("std");
const Io = std.Io;

pub const Group = enum {
    io,
    canonical,
    search,
    descriptors,
    fingerprints,
    standardization,
    fragmentation,
    reactions,
    three_d,
    drawing,
    graphs,
    datasets,

    fn title(group: Group) []const u8 {
        return switch (group) {
            .io => "Reading and writing",
            .canonical => "Canonical forms, identifiers and encodings",
            .search => "Substructure and similarity search",
            .descriptors => "Descriptors, properties and filters",
            .fingerprints => "Fingerprints, similarity and diversity",
            .standardization => "Standardization and enumeration",
            .fragmentation => "Scaffolds, fragmentation and building",
            .reactions => "Reactions",
            .three_d => "3D: conformers, force fields, shape and alignment",
            .drawing => "Drawing",
            .graphs => "Graphs, rings and aromaticity",
            .datasets => "Datasets and machine learning",
        };
    }
};

pub const Entry = struct {
    name: []const u8,
    group: Group,
    /// The usage line(s), each starting with "zchem".
    synopsis: []const u8,
    /// One line for the overview.
    summary: []const u8,
    /// Description and options; null when the command prints its own help.
    text: ?[]const u8 = null,
};

/// The entry of `name`, if it has one.
pub fn find(name: []const u8) ?*const Entry {
    for (&commands) |*e| {
        if (std.mem.eql(u8, e.name, name)) return e;
    }
    return null;
}

/// Options `main.zig` handles for every command that reads SMILES lines;
/// which ones a command takes is decided there.
pub const Common = struct {
    dialect: bool = true,
    threads: bool = false,
    lenient: bool = false,
    output: bool = false,
};

/// Writes the help of `entry`: its synopsis, its text and the common
/// options it takes.
pub fn writeCommand(out: *Io.Writer, entry: *const Entry, common: Common) Io.Writer.Error!void {
    try out.writeAll("Usage:\n");
    var lines = std.mem.splitScalar(u8, entry.synopsis, '\n');
    while (lines.next()) |line| try out.print("  {s}\n", .{line});
    try out.writeAll("\n");
    if (entry.text) |text| try out.writeAll(text) else try out.print("{s}\n", .{entry.summary});
    if (common.dialect or common.threads or common.lenient or common.output) {
        try out.writeAll("\nCommon options (see zchem --help):\n");
        if (common.dialect) try out.writeAll("  --smiles-dialect D  opensmiles (default) or rdkit\n");
        if (common.threads) try out.writeAll("  --threads N         Process lines on N threads (0: one per CPU; default 1)\n");
        if (common.lenient) try out.writeAll("  --lenient           Keep molecules sanitization rejects (over valence,\n" ++
            "                      no Kekule structure, aromatic outside a ring) as\n" ++
            "                      written instead of reporting them\n");
        if (common.output) try out.writeAll("  -o, --output FILE   Write to FILE instead of standard output\n");
    }
}

/// Writes `zchem --help`.
pub fn writeOverview(out: *Io.Writer) Io.Writer.Error!void {
    try out.writeAll(overview_head);
    for (std.enums.values(Group)) |group| {
        try out.print("\n{s}:\n", .{group.title()});
        for (&commands) |*e| {
            if (e.group != group) continue;
            if (e.name.len < 15) {
                try out.print("  {s}", .{e.name});
                try out.splatByteAll(' ', 15 - e.name.len);
                try out.print("{s}\n", .{e.summary});
            } else {
                try out.print("  {s}\n                 {s}\n", .{ e.name, e.summary });
            }
        }
    }
    try out.writeAll(overview_rules);
}

const overview_head =
    \\zchem - cheminformatics toolkit
    \\
    \\Usage:
    \\  zchem COMMAND [options] [FILE]
    \\  zchem COMMAND --help    (or zchem help COMMAND): the command's options
    \\  zchem --version         the version
    \\
;

const overview_rules =
    \\
    \\Every command reads one SMILES per line. Text after the first whitespace
    \\on a line (a name or other columns) is the name, except a CXSMILES
    \\block |...| right after the whitespace, which belongs to the molecule
    \\(coordinates, enhanced stereo groups, radicals, coordinate and
    \\zero-order bonds, wedges). A command that writes a line per molecule
    \\carries the name as the last column of that line:
    \\  - a SMILES line (canon, standardize, scaffold, smarts, abbreviate,
    \\    selfies, deepsmiles, protonate, react) copies the rest of the input
    \\    line as it is, separating whitespace included;
    \\  - a table with a header line has a last column "name" on every row,
    \\    empty when the line has no name;
    \\  - any other line ends in a tab and the name when there is one.
    \\match and pick write input lines as they are; convert and embed write
    \\the name as the record title.
    \\
    \\A line that cannot be read is reported on standard error and the exit
    \\status is 2. Where the output has one line per input line, the line is
    \\still written, with empty fields, so that outputs stay aligned with the
    \\input. Writers of records (convert, embed, depict, SD output) and
    \\commands that write any number of lines per molecule (react, mmpa,
    \\protonate --sites, rings, ifg, ...) leave the molecule out. A usage
    \\error (unknown option, bad value) has exit status 1, and so has output
    \\that cannot be written (a full disk, a closed standard output) and an
    \\output file (-o) that is one of the input files. When the reader of a
    \\pipe goes away (zchem ... | head), the command stops quietly with exit
    \\status 141, as if killed by SIGPIPE.
    \\FILE defaults to standard input ("-").
    \\
    \\Option for every command that reads SMILES (their help lists it):
    \\  --smiles-dialect D  opensmiles (default) or rdkit. Use rdkit for
    \\                      SMILES written by RDKit: it reads a stereocentre
    \\                      with three neighbours, a lone pair and exactly one
    \\                      ring-closure digit (C[S@+]1CCCC1C) with the
    \\                      configuration RDKit means, the opposite of the
    \\                      OpenSMILES reading.
    \\
    \\Option for the commands that process lines one by one (their help lists
    \\it):
    \\  --threads N         Process lines on N threads (0: one per CPU;
    \\                      default 1). The output, standard error and exit
    \\                      status are the same for any N.
    \\Commands that need all molecules at once (pick, cluster, mcs, rgd,
    \\network) cannot split the lines over threads and have no --threads;
    \\index build, sublib build, rascal-cluster and the dataset commands have
    \\their own.
    \\scaffold-tree --tree and ifg --table take it and fold the molecules into
    \\their summary in input order; convert, depict, rascal, fraggle, formula
    \\and adducts take it with the limits their help gives. Commands without
    \\--threads in their help run on one thread.
    \\
    \\Option for depict, embed, uff, mmff, addhs, orient, setgeom and align
    \\(convert, conformers and the other writers of files have it too):
    \\  -o, --output FILE   Write to FILE instead of standard output
    \\
    \\See zchem COMMAND --help for the synopsis, description and options of
    \\a command.
    \\
;

const canon_options =
    \\  --no-isomeric   Leave out isotopes and stereochemistry
    \\  --no-canonical  Keep the input atom order
    \\  --no-sanitize   Skip valence, aromaticity and stereo perception
    \\  --shuffle SEED  Write atoms in a pseudo-random order (for testing)
    \\  --cx            Write CXSMILES: coordinates, radicals and enhanced
    \\                  stereo groups in a |...| block after the SMILES
    \\  --kekule        Kekule form: no aromatic atoms (kekuleSmiles); a
    \\                  molecule without one (--lenient) stays aromatic,
    \\                  with a warning on standard error
    \\  --all-bonds-explicit, --all-hs-explicit
    \\                  Write every bond symbol / every hydrogen count
    \\  --rooted-at N   Start at atom N (0-based)
    \\  --atoms-field   Write only the atoms listed in the first field after
    \\                  the SMILES, comma-separated (MolFragmentToSmiles)
    \\                  A line whose --rooted-at or --atoms-field index is no
    \\                  atom fails (exit status 2)
    \\  --atom-order    Follow the SMILES by a tab and the input index of each
    \\                  atom written, in output order
    \\--shuffle is RDKit's doRandom: a random traversal, the same for a seed.
    \\
;

const fp_sim_options =
    \\  --radius N      Radius of the Morgan atom environments (default 2)
    \\  --size N        Number of bits (default 2048; at least 5 with count
    \\                  simulation, the default of atompair and torsion)
    \\  --features      Feature Morgan (FCFP): start from donor, acceptor,
    \\                  aromatic, halogen, basic and acidic atom features
    \\  --chirality     Include R/S and E/Z (RDKit's includeChirality, which
    \\                  hashes RDKit's legacy CIP labels); also for atompair
    \\                  and torsion
    \\
;

const rdkit_path_options =
    \\  --min-path N, --max-path N
    \\                  rdkit: smallest and largest subgraph, in bonds (RDKit's
    \\                  minPath and maxPath; default 1 and 7, at most 16)
    \\  --bits-per-feature N
    \\                  rdkit: bits set per subgraph (numBitsPerFeature,
    \\                  default 2, at most 1024)
    \\  --no-hs         rdkit: leave out bonds to hydrogen atoms of the
    \\                  graph (useHs=False)
    \\  --no-bond-types rdkit: hash connectivity only (useBondOrder=False)
    \\
;

const fp_type_option =
    \\  --type TYPE     morgan   circular environments, ECFP-like (default)
    \\                  pattern  substructure screening fingerprint
    \\                  rdkit    hashed subgraphs of 1 to 7 bonds
    \\                  maccs    MACCS keys, always 167 bits
    \\                  atompair atom pairs with their topological distance
    \\                  torsion  topological torsions, paths of four atoms
    \\                  layered  subgraphs hashed in six layers of detail
    \\                  erg      extended reduced graph: 315 numbers, written
    \\                           comma-separated (no --size or --format)
    \\                  gobbi    2D pharmacophores of Gobbi and Poppinger
    \\                  pharm2d  2D pharmacophores of RDKit's BaseFeatures.fdef,
    \\                           distance bins 0-1, 2-4, 5-7
    \\                           The two pharmacophore types are sparse: bit ids
    \\                           as RDKit numbers them (--format bits, the
    \\                           default for them, or counts)
    \\                  mhfp     MinHash of ring and atom-environment SMILES:
    \\                           2048 numbers, written comma-separated
    \\                  secfp    the same SMILES hashed into bits
    \\                  mqn      42 Molecular Quantum Numbers, comma-separated
    \\                  map4     MinHashed atom pairs of circular substructures
    \\                  e3fp, gobbi3d, pharm3d, electroshape, atompair3d
    \\                           fingerprints of the conformers of an SD file (see
    \\                           zchem fp --type e3fp --help)
    \\                  Each follows the RDKit fingerprint of the same name.
    \\  --no-count-simulation
    \\                  For atompair and torsion bits: one bit per feature
    \\                  instead of RDKit's default of four, set at 1, 2, 4
    \\                  and 8 occurrences
    \\  --bond-order    For gobbi and pharm2d: distances in sums of 1 / bond
    \\                  order (aromatic 1.5), cut to whole numbers (RDKit's
    \\                  includeBondOrder)
    \\
;

const tautomer_options =
    \\  --max-tautomers N   Stop after N tautomers (default 1000)
    \\  --max-transforms N  Stop after N matching transforms (default 1000)
    \\  --keep-sp3-stereo   Keep the chirality of sp3 atoms that take part
    \\  --keep-bond-stereo  Keep the cis/trans mark of a double bond that
    \\                      stays double
    \\  --unique-matches    Apply a transform at one mapping per set of
    \\                      atoms, as RDKit does (the result can then
    \\                      depend on the atom order); also for
    \\                      standardize --tautomer and --parent
    \\  --all-kekule        Match the transforms against every Kekule
    \\                      structure (alternating rings flipped), not only
    \\                      the canonical one: a diagnostic, not RDKit
    \\
;

pub const commands = [_]Entry{
    // Reading and writing
    .{
        .name = "convert",
        .group = .io,
        .synopsis = "zchem convert [options] [FILE]",
        .summary = "Convert between SMILES, SD/Mol, XYZ, Mol2, PDB, JSON, ...",
        .text =
        \\Convert between SMILES, SD/Mol, XYZ, Mol2, PDB and JSON (RDKit's
        \\MolInterchange) files.
        \\
        \\Options:
        \\  --in FORMAT     Input format: smi, sdf (a Mol file is a one-record SD
        \\                  file), xyz, mol2 or pdb, or inchi (one InChI per line,
        \\                  then a name; needs -Dinchi), cdxml or mrv (documents),
        \\                  seq, fasta or helm (peptide and nucleic acid
        \\                  sequences). Default: from the extension of FILE, else smi
        \\  --out FORMAT    Output format, as for --in (cdxml is read only; mrv
        \\                  writes one file with a document per molecule; seq, fasta and helm
        \\                  need molecules read from those). Default: from the
        \\                  extension of the output file, else smi
        \\  --flavor N      Alphabet of seq and fasta: 0 protein, 1 protein with
        \\                  lower case D amino acids, 2-5 RNA, 6-9 DNA (default 0)
        \\  --charge N      Net charge of each XYZ molecule, for its bond orders
        \\                  (default 0; 'auto' for as few charges as possible)
        \\  --keep-hs       Keep hydrogen atoms as atoms (to write XYZ, Mol2 or
        \\                  PDB files with every hydrogen)
        \\  -o, --output F  Write to F instead of standard output
        \\  --v3000         Write V3000 Molfiles even where V2000 would do
        \\  --no-coords     Do not draw molecules that have no coordinates
        \\  --no-isomeric, --no-canonical, --no-sanitize, --cx   As for canon
        \\  --threads N     Process lines on N threads (0: one per CPU; default
        \\                  1) when the input is SMILES, InChI or SELFIES and the
        \\                  output is not JSON; other conversions run on one
        \\                  thread. The output is the same for any N
        \\
        \\SMILES lines are "SMILES NAME"; the name becomes the Molfile title and
        \\back. SD data fields are kept from SD to SD and dropped otherwise.
        \\Enhanced stereo groups travel both ways (CXSMILES with --cx on output,
        \\V3000 collections in SD files, which a molecule with groups forces).
        \\So do link nodes, position variation and repeat units from SD files
        \\and CXSMILES (LN:, m: and Sg:n fields with --cx on SMILES output).
        \\Molecules read from SMILES have no coordinates unless CXSMILES gives
        \\them; for SD output the others are
        \\drawn in 2D, with wedge bonds for their stereocentres. Stereo that the
        \\drawing cannot show is reported on standard error. With --no-coords
        \\all atoms are written at the origin, without stereo. PDB output
        \\takes at most 99,999 atoms and coordinates from -999.999 to 9999.999
        \\(the fixed columns of the format). Records that fail
        \\are reported on standard error and left out; the exit status is 2 if
        \\any failed.
        \\
        ,
    },
    .{
        .name = "ccd",
        .group = .io,
        .synopsis = "zchem ccd [options] [FILE]",
        .summary = "SMILES of the components of a wwPDB CCD file",
        .text =
        \\Write the SMILES of every component of a file in the wwPDB Chemical
        \\Component Dictionary format, built from its atom and bond tables,
        \\followed by a tab and the component id.
        \\
        \\Options:
        \\  --coords SRC    Coordinates to read stereo from: ideal, model, none,
        \\                  or best (default: ideal, else model, else none)
        \\  --keep-invalid  Write a component that fails the valence checks as
        \\                  its bare graph (no aromaticity, no stereo) instead
        \\                  of an empty SMILES; --lenient (below) keeps both
        \\  --no-isomeric, --no-canonical   As for canon
        \\
        \\The input is CIF text. Decompress a .gz file first:
        \\gzip -dc components.cif.gz | zchem ccd
        \\Components that fail are reported on standard error and written with
        \\an empty SMILES.
        \\
        ,
    },
    .{ .name = "sdf", .group = .io, .synopsis = "zchem sdf fields|to-table|from-table|split [options] [FILE]", .summary = "SD file data fields, tables to and from SD files, splitting" },
    .{
        .name = "smarts",
        .group = .io,
        .synopsis = "zchem smarts [--smarts] [--adjust PARAMS] [FILE]",
        .summary = "Write molecules as SMARTS, or adjusted queries",
        .text =
        \\Write each molecule as SMARTS (RDKit's MolToSmarts: element, charge,
        \\isotope, bond order). --adjust PARAMS writes the query of RDKit's
        \\AdjustQueryProperties instead: "default" or name=value pairs with
        \\RDKit's names separated by commas (adjustDegree=0,adjustRingCount=1,
        \\adjustRingCountFlags=IGNORERINGS|IGNOREDUMMIES). --smarts reads SMARTS
        \\patterns instead of SMILES and writes each back as zchem reads it.
        \\--from-mol FILE.mol writes the query of a Mol block with MDL query
        \\features as SMARTS. A Marvin (.mrv) or ChemDraw (.cdxml) document is
        \\read as well: its query bonds and atoms are the query, one SMARTS
        \\for each molecule of a CDXML file, one for a Marvin file.
        \\
        ,
    },
    // Canonical forms, identifiers and encodings
    .{
        .name = "canon",
        .group = .canonical,
        .synopsis = "zchem canon [options] [FILE]",
        .summary = "Canonical SMILES (and CXSMILES)",
        .text = "Read SMILES, one per line, and write canonical SMILES.\n\nOptions:\n" ++ canon_options,
    },
    .{
        .name = "cip",
        .group = .canonical,
        .synopsis = "zchem cip [FILE]",
        .summary = "CIP stereo descriptors (R/S, r/s, E/Z)",
        .text =
        \\Write the CIP stereo descriptors of each molecule, followed by a tab,
        \\the input SMILES and the name: ATOM:LABEL for centres and
        \\BEGIN-END:LABEL for double bonds, separated by spaces, atoms numbered
        \\from 0 in input order. Labels are R, S, r, s, E, Z, e (seqTrans), z
        \\(seqCis) and ? where none could be determined.
        \\
        ,
    },
    .{
        .name = "molhash",
        .group = .canonical,
        .synopsis = "zchem molhash [options] [FILE]",
        .summary = "Molecular hashes (RDKit's rdMolHash)",
        .text =
        \\Write molecular hashes (RDKit's rdMolHash functions) of each molecule
        \\as tab-separated columns after the input SMILES.
        \\
        \\Options:
        \\  --function NAME[,NAME...]
        \\                  default all; names as in RDKit, e.g.
        \\                  HetAtomTautomer, Mesomer, ExtendedMurcko
        \\  --cx            Add the enhanced stereo groups
        \\  --header        Name the columns
        \\
        ,
    },
    .{
        .name = "reghash",
        .group = .canonical,
        .synopsis = "zchem reghash [--v2] [--layers] [FILE]",
        .summary = "Registration hash (RDKit's RegistrationHash)",
        .text =
        \\Write the registration hash (RDKit's RegistrationHash) of each
        \\molecule: three SHA1 columns after the input SMILES (all layers,
        \\stereo-insensitive, tautomer-insensitive).
        \\
        \\Options:
        \\  --layers        Write the seven layers instead
        \\  --v2            Use the second version of the tautomer hash
        \\
        ,
    },
    .{
        .name = "inchi",
        .group = .canonical,
        .synopsis = "zchem inchi [--key] [--aux] [--warnings] [--options \"...\"] [FILE]",
        .summary = "InChI, InChIKey and AuxInfo (needs -Dinchi)",
        .text =
        \\Write the InChI of each molecule (standard InChI unless --options
        \\gives library options such as "-FixedH -RecMet"). Needs zchem built
        \\with -Dinchi=PATH.
        \\
        \\Options:
        \\  --key           Add a tab and the InChIKey
        \\  --aux           Add a tab and the AuxInfo
        \\  --warnings      Report the library's warnings on standard error
        \\  --options "..." InChI library options
        \\
        ,
    },
    .{ .name = "selfies", .group = .canonical, .synopsis = "zchem selfies [--decode] [--raw] [FILE]", .summary = "SELFIES encoding and decoding" },
    .{ .name = "deepsmiles", .group = .canonical, .synopsis = "zchem deepsmiles [--decode] [--raw] [--no-rings] [--no-branches] [FILE]", .summary = "DeepSMILES encoding and decoding" },
    // Substructure and similarity search
    .{
        .name = "match",
        .group = .search,
        .synopsis = "zchem match [options] SMARTS [FILE]\nzchem match [options] -f PATTERNS [FILE]\nzchem match --query-mol FILE.mol [options] [FILE]",
        .summary = "Lines whose molecule contains a SMARTS pattern",
        .text =
        \\Print the lines whose molecule contains the SMARTS pattern.
        \\
        \\Options:
        \\  -c, --count         Print every line, preceded by its number of matches
        \\                      and a tab, instead of selecting lines
        \\  -v, --invert-match  Print the lines that do not match
        \\  -f, --file PATTERNS Read patterns from a file, one per line (text after
        \\                      whitespace, blank lines and lines starting with
        \\                      '#' are ignored). A line is selected if any pattern
        \\                      matches; --count prints one column per pattern
        \\  --smiles            Patterns are SMILES, used as queries the way RDKit
        \\                      uses a molecule (element, charge and bond order)
        \\  --tautomer          Patterns are SMILES matched with any of their
        \\                      tautomers (RDKit's TautomerQuery)
        \\  --chirality         Stereo written in the pattern must match
        \\  --no-uniquify       Count every mapping, not every set of atoms
        \\  --max-matches N     Stop counting at N matches (default 1000)
        \\  --timing            Report the time spent matching on standard error
        \\  --query-mol FILE    The query is a Mol block with MDL query features
        \\                      (see zchem match --query-mol FILE --help)
        \\  -h, --help          Show this help
        \\
        \\FILE defaults to standard input ("-"). match skips lines that fail to
        \\parse (with --count the count is left empty). The exit status is 2 if
        \\any line or pattern failed.
        \\
        ,
    },
    .{
        .name = "mcs",
        .group = .search,
        .synopsis = "zchem mcs [options] [FILE]",
        .summary = "Maximum common substructure of all molecules (RDKit's FindMCS)",
        .text =
        \\Find the maximum common substructure of all molecules of the file and
        \\write it as one line: SMARTS, number of atoms and number of bonds,
        \\separated by tabs.
        \\
        \\Options (they follow RDKit's rdFMCS.FindMCS):
        \\  --atom-compare C    elements (default), any, or isotopes
        \\  --bond-compare C    order (default; aromatic matches single),
        \\                      order-exact, or any
        \\  --ring-matches-ring-only
        \\                      Ring atoms and bonds match only ring atoms and
        \\                      bonds, chain only chain
        \\  --complete-rings-only
        \\                      Ring bonds match only ring bonds, and no ring may
        \\                      be left partly in the substructure
        \\  --maximize-atoms    Largest means most atoms, then most bonds
        \\                      (default: most bonds, then most atoms)
        \\  --threshold F       Fraction of the molecules that must contain the
        \\                      substructure (default 1)
        \\  --max-steps N       Stop after N search steps; the result is then
        \\                      followed by a tab and "canceled"
        \\  --timing            Report the time spent searching on standard error
        \\
        \\Lines that fail to parse are reported and left out. When nothing is
        \\shared the SMARTS is empty and both counts are 0.
        \\
        ,
    },
    .{ .name = "index", .group = .search, .synopsis = "zchem index COMMAND [options] FILE.zfp", .summary = "Fingerprint index files: build, info, search, dump" },
    .{ .name = "sublib", .group = .search, .synopsis = "zchem sublib build|search ...", .summary = "Substructure library (RDKit's SubstructLibrary): build, search" },
    .{ .name = "rascal", .group = .search, .synopsis = "zchem rascal [options] FILE.smi", .summary = "Maximum common edge subgraph of pairs of molecules (RASCAL)" },
    .{ .name = "rascal-cluster", .group = .search, .synopsis = "zchem rascal-cluster [options] FILE.smi", .summary = "Clusters by maximum common edge subgraphs (RASCAL)" },
    .{ .name = "fraggle", .group = .search, .synopsis = "zchem fraggle [options] FILE.smi", .summary = "Fraggle similarity of pairs of molecules" },
    // Descriptors, properties and filters
    .{
        .name = "desc",
        .group = .descriptors,
        .synopsis = "zchem desc [--rdkit] [FILE]",
        .summary = "Table of molecular descriptors (or RDKit's 217)",
        .text =
        \\Write a tab-separated table of molecular descriptors, with a header
        \\line: the input SMILES followed by one column per descriptor.
        \\
        \\Options:
        \\  --rdkit         The columns are the 217 descriptors of RDKit's
        \\                  Descriptors.CalcMolDescriptors under RDKit's names
        \\                  (a NaN is an empty cell)
        \\
        ,
    },
    .{
        .name = "mordred",
        .group = .descriptors,
        .synopsis = "zchem mordred [--names] [--3d] [FILE]",
        .summary = "mordred's 1,613 2D (and 213 3D) descriptors",
        .text =
        \\Write a tab-separated table of mordred's 2D descriptors: a header line
        \\(smiles and the mordred names), then the input SMILES and one column
        \\per descriptor. A descriptor mordred reports as missing (or NaN) is an
        \\empty cell.
        \\
        \\Options:
        \\  --names         Print the names, one per line, and exit
        \\  --3d            Read an SD file with 3D coordinates and hydrogen
        \\                  atoms and add mordred's 213 3D descriptors
        \\                  (ignore_3D=False order), with the record name as
        \\                  the last column
        \\
        ,
    },
    .{
        .name = "rules",
        .group = .descriptors,
        .synopsis = "zchem rules [FILE]\nzchem rules --all [FILE]",
        .summary = "Drug-likeness rules (Lipinski, Veber, ...); --all: more rules",
        .text =
        \\Write a table with a header line: the input SMILES and the verdict of
        \\each drug-likeness rule (lipinski, veber, ghose, egan, muegge,
        \\lead_like, rule_of_three), pass or fail followed by a colon and the
        \\failed criteria separated by commas, if any.
        \\
        \\Options:
        \\  --all           More rules; see zchem npscore --help
        \\
        ,
    },
    .{
        .name = "sascore",
        .group = .descriptors,
        .synopsis = "zchem sascore [FILE]",
        .summary = "Synthetic accessibility score",
        .text =
        \\Write a table with a header line: the input SMILES and the synthetic
        \\accessibility score (1 easy to 10 hard; Ertl and Schuffenhauer, as
        \\RDKit's sascorer).
        \\
        ,
    },
    .{ .name = "npscore", .group = .descriptors, .synopsis = "zchem npscore [FILE]", .summary = "Natural-product-likeness score" },
    .{ .name = "esol", .group = .descriptors, .synopsis = "zchem esol [--mp-column N] [FILE]", .summary = "Aqueous solubility (ESOL)" },
    .{ .name = "complexity", .group = .descriptors, .synopsis = "zchem complexity [FILE]", .summary = "Complexity: Bertz CT, Boettcher, SPS, Fsp3, ..." },
    .{ .name = "efficiency", .group = .descriptors, .synopsis = "zchem efficiency --pic50-column N [--header] [FILE.tsv]", .summary = "Ligand efficiency metrics from a pIC50 column" },
    .{
        .name = "filter",
        .group = .descriptors,
        .synopsis = "zchem filter [--catalog NAMES] [FILE]",
        .summary = "Structural alerts of filter catalogs (PAINS, BRENK, ...)",
        .text =
        \\Write the names of the filter catalog entries (PAINS, BRENK, NIH, ZINC,
        \\ChEMBL structural alerts) each molecule matches, separated by vertical
        \\bars, then a tab and the input SMILES.
        \\
        \\Options:
        \\  --catalog NAMES pains, pains_a, pains_b, pains_c, brenk, nih, zinc,
        \\                  chembl (all seven sets), one ChEMBL set
        \\                  (chembl_glaxo, chembl_dundee, chembl_bms,
        \\                  chembl_surechembl, chembl_mlsmr,
        \\                  chembl_inpharmatica, chembl_lint) or all, several
        \\                  separated by commas; default all
        \\
        ,
    },
    .{
        .name = "features",
        .group = .descriptors,
        .synopsis = "zchem features [--fdef FILE] [--family NAME] [FILE]",
        .summary = "Chemical features (donors, acceptors, ...; RDKit's fdef)",
        .text =
        \\Write the chemical features of each molecule (RDKit's
        \\BaseFeatures.fdef, or the definitions of --fdef FILE) as
        \\FAMILY/TYPE:ATOMS, atoms numbered from 0 and separated by commas,
        \\features separated by vertical bars (then @X,Y,Z when the molecule
        \\has coordinates), a tab and the input SMILES.
        \\
        \\Options:
        \\  --fdef FILE     Feature definitions instead of BaseFeatures.fdef
        \\  --family NAME   Keep one family
        \\
        ,
    },
    .{ .name = "formula", .group = .descriptors, .synopsis = "zchem formula|isotopes|adducts|formula-search ...", .summary = "Molecular formulas, compositions and masses" },
    .{ .name = "isotopes", .group = .descriptors, .synopsis = "zchem isotopes [options] INPUT", .summary = "Isotope patterns (see zchem formula --help)" },
    .{ .name = "adducts", .group = .descriptors, .synopsis = "zchem adducts [--mode pos|neg] INPUT...", .summary = "Adduct m/z values (see zchem formula --help)" },
    .{ .name = "formula-search", .group = .descriptors, .synopsis = "zchem formula-search --mass M [options]", .summary = "Formulas that fit a mass (see zchem formula --help)" },
    .{ .name = "ifg", .group = .descriptors, .synopsis = "zchem ifg [--table] [FILE.smi]", .summary = "Functional groups (Ertl 2017)" },
    // Fingerprints, similarity and diversity
    .{
        .name = "fp",
        .group = .fingerprints,
        .synopsis = "zchem fp [options] [FILE]",
        .summary = "Fingerprints (Morgan, pattern, RDKit, MACCS, atom pairs, ...)",
        .text = "Write a fingerprint of each molecule (Morgan by default).\n\nOptions:\n" ++ fp_sim_options ++ fp_type_option ++
            \\  --no-bond-types, --no-ring-membership, --only-nonzero, --redundant,
            \\  --from-atoms-field, --count-simulation
            \\                  Morgan generator options of RDKit (useBondTypes=False,
            \\                  includeRingMembership=False, onlyNonzeroInvariants,
            \\                  includeRedundantEnvironments, fromAtoms from the first
            \\                  field after the SMILES, countSimulation); also
            \\                  --from-atoms-field and --ignore-atoms-field (the
            \\                  next field) for atompair and torsion, and
            \\                  --from-atoms-field, --ignore-atoms-field and
            \\                  --count-simulation for rdkit (subgraphs with a
            \\                  bond at a listed atom, once per listed atom)
            \\
        ++ rdkit_path_options ++
            \\  --additional T  Write RDKit's additional output table T (bitinfo,
            \\                  atomtobits, atomcounts; bitpaths and atomsperbit
            \\                  for torsion and rdkit) instead of the fingerprint
            \\  --minhash M     map4: mhfp (default) or tmap, the MinHash of the
            \\                  map4 package (TMAP's)
            \\  --shingles      map4: write the shingles instead of the MinHash,
            \\                  separated by the byte 0x1f
            \\  --format FMT    hex     bit vector as hexadecimal, bit 0 first (default)
            \\                  bits    comma-separated list of the bits that are set
            \\                  counts  unfolded count fingerprint as CODE:COUNT,...
            \\                          (morgan, rdkit, atompair and torsion)
            \\
        ,
    },
    .{
        .name = "sim",
        .group = .fingerprints,
        .synopsis = "zchem sim [options] QUERY_SMILES [FILE]",
        .summary = "Similarity of each molecule to a query",
        .text =
        \\Write the similarity of each molecule to QUERY_SMILES, by the
        \\fingerprint of --type (Morgan by default), followed by a tab and the
        \\input SMILES.
        \\
        \\Options:
        \\
        ++ fp_sim_options ++
            \\--type and --no-count-simulation as for fp, for the types with a bit
            \\vector: morgan, pattern, rdkit, maccs, atompair, torsion, layered,
            \\secfp; with --counts morgan, rdkit, atompair and torsion:
            \\
        ++ fp_type_option ++ rdkit_path_options ++
            \\  --dice          Dice instead of Tanimoto similarity
            \\  --tversky A,B   Tversky similarity with weights A for the query and B
            \\                  for the molecule
            \\  --metric NAME   tanimoto (default), dice, cosine, sokal, russel,
            \\                  kulczynski, mcconnaughey or braun-blanquet (RDKit's
            \\                  DataStructs); counts: tanimoto and dice
            \\  --digits N      Decimals written (default 4)
            \\  --counts        Compare unfolded count fingerprints instead of bits
            \\                  (morgan, rdkit, atompair, torsion)
            \\
        ,
    },
    .{
        .name = "pick",
        .group = .fingerprints,
        .synopsis = "zchem pick --n N [options] [FILE]",
        .summary = "Diverse subset (MaxMin on Morgan fingerprints)",
        .text =
        \\Pick N diverse molecules (MaxMin on Morgan fingerprints and
        \\1 - Tanimoto) and write the line number and the input line of each,
        \\in pick order.
        \\
        \\Options:
        \\  --n N           Number of molecules to pick
        \\  --seed S        Seed of the random first pick (default 0)
        \\  --first L1,L2   The first picks, as line numbers
        \\  --radius, --size, --features, --chirality  As for fp
        \\
        ,
    },
    .{
        .name = "cluster",
        .group = .fingerprints,
        .synopsis = "zchem cluster --cutoff X [options] [FILE]",
        .summary = "Butina clustering on Morgan fingerprints",
        .text =
        \\Butina clustering of the molecules by 1 - Tanimoto of their Morgan
        \\fingerprints: one line per cluster with the line numbers of its
        \\members, the centroid first.
        \\
        \\Options:
        \\  --cutoff X      The largest distance of neighbours
        \\  --reordering    Update neighbour counts after each cluster
        \\  --radius N      Radius of the Morgan atom environments (default 2)
        \\  --size N        Number of bits (default 2048)
        \\  --features      Feature Morgan (FCFP): start from donor, acceptor,
        \\                  aromatic, halogen, basic and acidic atom features
        \\  --chirality     Include R/S and E/Z (RDKit's includeChirality)
        \\
        ,
    },
    // Standardization and enumeration
    .{
        .name = "standardize",
        .group = .standardization,
        .synopsis = "zchem standardize [options] [FILE]",
        .summary = "Standardized forms (RDKit's rdMolStandardize)",
        .text =
        \\Write the canonical SMILES of a standardized form of each molecule:
        \\its largest fragment, its neutral form, or both.
        \\
        \\Options, applied in this order:
        \\  --fragments         Write the fragments as separate molecules, in
        \\                      input order, joined by "."; the options below
        \\                      then apply to each fragment on its own. With
        \\                      --cx the fragments are written together as one
        \\                      canonical CXSMILES (in canonical order)
        \\  --cleanup           RDKit's Cleanup: hydrogens removed, metals
        \\                      disconnected, normalized (one place at a
        \\                      time), reionized, stereo cleaned up
        \\  --disconnect-metals Cut bonds between metals and N, O, F, and
        \\                      between transition metals and other non-metals;
        \\                      the atoms get the charges that go with it
        \\  --split-grignards   With --disconnect-metals: also Li, Na, K, Mg to
        \\                      carbon and the heavier non-metals
        \\  --split-aromatic-c  With --disconnect-metals: also metal to aromatic
        \\                      carbon
        \\  --no-adjust-charges With --disconnect-metals: cut bonds only
        \\  --normalize         Rewrite functional groups into a preferred form
        \\                      with RDKit's normalization transforms: nitro
        \\                      groups and sulfoxides charge separated, charges
        \\                      three or five atoms apart recombined, ...
        \\  --reionize          Move protons to the weaker acids: a carboxylic
        \\                      acid next to a phenolate gives its proton to
        \\                      the phenolate
        \\  --remove-fragments  Remove salt and solvent fragments by pattern
        \\                      (RDKit's list); the last fragments stay
        \\  --no-leave-last     With --remove-fragments: remove them all
        \\  --skip-if-all-match With --remove-fragments: if every fragment
        \\                      matches, keep the molecule as it is
        \\  --largest-fragment  Keep the largest fragment: most atoms (hydrogens
        \\                      included), then heaviest, then first by SMILES
        \\  --prefer-organic    With --largest-fragment or --parent: a fragment
        \\                      with carbon beats any fragment without
        \\  --uncharge          Neutralize charges by adding and removing
        \\                      hydrogens where that is possible
        \\  --force             With --uncharge: neutralize every site that can
        \\                      be, even if a net charge remains
        \\  --protonation-only  With --uncharge: move protons only, no hydrides
        \\  --no-canonical-order
        \\                      Where only some sites are changed (uncharger,
        \\                      reionizer, charges of disconnected metals),
        \\                      choose them by input order, as RDKit does,
        \\                      instead of canonical rank
        \\  --parent KIND       RDKit's parents, each after a --cleanup:
        \\                      fragment  the largest fragment
        \\                      charge    the largest fragment, uncharged,
        \\                                cleaned up again
        \\                      isotope   without isotope labels
        \\                      stereo    without stereo
        \\                      tautomer  the canonical tautomer, cleaned up
        \\                      super     all of these
        \\  --skip-standardize  With --parent: no clean-up first
        \\  --tautomer          The canonical tautomer (RDKit's
        \\                      TautomerEnumerator.Canonicalize)
        \\  --max-tautomers N, --max-transforms N
        \\                      Limits of the tautomer enumeration (1000)
        \\  --unique-matches    With --tautomer and --parent: as for tautomers
        \\  --no-isotopes       Remove isotope labels
        \\  --no-stereo         Remove stereochemistry
        \\  --no-atom-maps      Remove atom-map numbers
        \\  --cx                Write CXSMILES (enhanced stereo groups, ...)
        \\
        \\These follow RDKit's rdMolStandardize (Cleanup, MetalDisconnector,
        \\Normalizer, Reionizer, FragmentRemover, LargestFragmentChooser,
        \\Uncharger, TautomerEnumerator and the parent functions).
        \\A molecule that cannot be standardized is reported on standard error
        \\and written with an empty SMILES.
        \\
        ,
    },
    .{
        .name = "tautomers",
        .group = .standardization,
        .synopsis = "zchem tautomers [options] [FILE]",
        .summary = "Tautomer enumeration",
        .text =
        \\Write the tautomers of each molecule as canonical SMILES separated by
        \\spaces, in the order of those SMILES, then a tab and how the
        \\enumeration ended: completed, max_tautomers_reached or
        \\max_transforms_reached.
        \\
        \\Options:
        \\
        ++ tautomer_options,
    },
    .{
        .name = "stereoisomers",
        .group = .standardization,
        .synopsis = "zchem stereoisomers [options] [FILE]",
        .summary = "Stereoisomer enumeration",
        .text =
        \\Write the stereoisomers of each molecule (its unassigned centres,
        \\double bonds and OR/AND groups enumerated) as canonical SMILES
        \\separated by spaces, sorted.
        \\
        \\Options:
        \\  --all-centres   Also enumerate assigned ones
        \\  --not-unique    Keep duplicates
        \\  --max-isomers N Stop after N (default 1024, 0 for no limit)
        \\
        ,
    },
    .{
        .name = "resonance",
        .group = .standardization,
        .synopsis = "zchem resonance [options] [FILE]",
        .summary = "Resonance structures (RDKit's ResonanceMolSupplier)",
        .text =
        \\Write the resonance structures of each molecule (RDKit's
        \\ResonanceMolSupplier) as canonical SMILES separated by spaces, most
        \\important first.
        \\
        \\Options (RDKit's flags of the same names):
        \\  --allow-incomplete-octets, --allow-charge-separation,
        \\  --unconstrained-cations, --unconstrained-anions
        \\  --max-structs N     At most N structures (default 1000)
        \\  --max-steps N       Stop the search of a molecule after N steps
        \\                      (default 16777216, a few seconds) and write
        \\                      what was found, with a message on standard
        \\                      error; RDKit has no such limit
        \\
        ,
    },
    .{ .name = "protonate", .group = .standardization, .synopsis = "zchem protonate [options] [FILE]", .summary = "Protonation states at a pH range (Dimorphite-DL)" },
    .{
        .name = "abbreviate",
        .group = .standardization,
        .synopsis = "zchem abbreviate [--linkers] [--label] [--max-coverage X] [FILE]",
        .summary = "Condense groups into abbreviations (OMe, CO2H, ...)",
        .text =
        \\Write each molecule with RDKit's default abbreviations (OMe, CO2H,
        \\tBu, ...) condensed into labelled dummy atoms, as CXSMILES
        \\(*c1ccccc1 |$OMe;...$|).
        \\
        \\Options:
        \\  --linkers       Linker abbreviations instead: PEG3, Hept, ...
        \\  --label         Write the groups instead, LABEL:ATOMS separated by
        \\                  vertical bars
        \\  --max-coverage X  Largest fraction of the atoms one group may cover
        \\                  (default 0.4)
        \\
        ,
    },
    // Scaffolds, fragmentation and building
    .{
        .name = "scaffold",
        .group = .fragmentation,
        .synopsis = "zchem scaffold [--generic] [FILE]",
        .summary = "Murcko scaffolds",
        .text =
        \\Write the Murcko scaffold (ring systems and the linkers between them,
        \\exocyclic double bonds kept) of each molecule. A molecule without
        \\rings has an empty scaffold.
        \\
        \\Options:
        \\  --generic       Make every atom carbon and every bond single
        \\
        ,
    },
    .{ .name = "scaffold-tree", .group = .fragmentation, .synopsis = "zchem scaffold-tree [--tree] [--rule7] [FILE.smi]", .summary = "Scaffold trees (Schuffenhauer et al.)" },
    .{
        .name = "network",
        .group = .fragmentation,
        .synopsis = "zchem network [options] [FILE]",
        .summary = "Scaffold network of all molecules",
        .text =
        \\Build the scaffold network of all the molecules of the input (RDKit's
        \\CreateScaffoldNetwork) and write a line per node (node, index, SMILES,
        \\count, number of molecules) and per edge (edge, begin, end, Fragment,
        \\Generic, GenericBond, RemoveAttachment or Initialize), tab-separated.
        \\A molecule with a fragment that cannot be sanitized (RDKit throws for
        \\the whole input) is reported with its line number and left out.
        \\
        \\Options:
        \\  --brics         Cut at BRICS bonds
        \\  --breaker SMARTS  Other bond-breaking reactions
        \\  --no-generic, --generic-bonds, --no-prune, --no-with-attachments,
        \\  --no-without-attachments, --all-fragments, --keep-isotopes,
        \\  --keep-chirality, --keep-fragments, --no-mol-counts, --names
        \\                  Switch the matching ScaffoldNetworkParams
        \\
        ,
    },
    .{
        .name = "brics",
        .group = .fragmentation,
        .synopsis = "zchem brics [options] [FILE]",
        .summary = "BRICS fragments",
        .text =
        \\Write the BRICS fragments of each molecule (dummy atoms labelled with
        \\their environment, [16*]c1ccccc1) as canonical SMILES separated by
        \\spaces, sorted.
        \\
        \\Options:
        \\  --all-nodes     Also write the molecule and every intermediate
        \\                  fragment
        \\  --single-pass   Only cut one bond at a time
        \\  --min-size N    Skip cuts that leave fragments of fewer than N atoms
        \\  --break         Instead write the molecule with every BRICS bond
        \\                  cut, as one SMILES
        \\
        ,
    },
    .{
        .name = "recap",
        .group = .fragmentation,
        .synopsis = "zchem recap [--all] [--min-size N] [FILE]",
        .summary = "RECAP fragments",
        .text =
        \\Write the RECAP fragments of each molecule (the leaves of the
        \\hierarchy) as canonical SMILES separated by spaces, sorted; nothing
        \\when no bond is cut.
        \\
        \\Options:
        \\  --all           Every fragment, not only the leaves
        \\  --min-size N    Smallest fragment size
        \\
        ,
    },
    .{
        .name = "mmpa",
        .group = .fragmentation,
        .synopsis = "zchem mmpa [options] [FILE]",
        .summary = "Matched molecular pair fragmentation (RDKit's FragmentMol)",
        .text =
        \\Matched molecular pair fragmentation (RDKit's FragmentMol): one line
        \\per way of cutting one to three acyclic single bonds, core and side
        \\chains with [*:n] attachment points, tab-separated, then the name. The
        \\core is empty for a single cut. Dummy atoms of the input keep their map
        \\numbers; the attachment points are then numbered above the largest.
        \\
        \\Options:
        \\  --min-cuts N        Fewest bonds cut (default 1)
        \\  --max-cuts N        Most bonds cut (default 3)
        \\  --max-cut-bonds N   No fragmentation if more bonds can be cut
        \\                      (default 20)
        \\  --pattern SMARTS    Two-atom pattern of the bonds to cut (default
        \\                      RDKit's [#6+0;!$(*=,#[!#6])]!@!=!#[*])
        \\
        ,
    },
    .{
        .name = "replace",
        .group = .fragmentation,
        .synopsis = "zchem replace MODE [options] QUERY [FILE]",
        .summary = "Replace cores, side chains or substructures",
        .text =
        \\Replace part of each molecule (RDKit's ChemTransforms): MODE core
        \\removes what QUERY matches and leaves its side chains with numbered
        \\dummies ([1*]), sidechains keeps the match with dummies for the side
        \\chains, delete removes every match, substructs puts --with SMILES in
        \\place of each match (one product per match, separated by spaces).
        \\
        \\Options (QUERY is SMARTS unless --smiles):
        \\  --smiles            QUERY is SMILES, used as RDKit uses a molecule
        \\  --chirality         Stereo written in QUERY must match
        \\  --keep-dummies      core: atoms matched by dummies of QUERY stay
        \\  --label-by-index    core: label dummies with the query atom index
        \\  --require-dummy-match
        \\                      core: no result unless every side chain hangs
        \\                      on a dummy atom of QUERY
        \\  --only-frags        delete: only fragments that are a whole match
        \\  --with SMILES       substructs: the replacement
        \\  --connection N      substructs: replacement atom that takes the
        \\                      bonds (default 0)
        \\  --all               substructs: replace all matches in one product
        \\
        ,
    },
    .{
        .name = "rgd",
        .group = .fragmentation,
        .synopsis = "zchem rgd [options] CORE [FILE]",
        .summary = "R-group decomposition around a core",
        .text =
        \\R-group decomposition of the molecules of the file around CORE
        \\(SMILES, or SMARTS with --smarts; [*:1] marks attachment points): a
        \\header line, then for each molecule its core and R groups as SMILES,
        \\tab-separated, followed by the name. Unmatched molecules get empty
        \\fields.
        \\
        \\Options:
        \\  --smarts            CORE is SMARTS
        \\  --only-match-at-rgroups
        \\                      Substituents only at the labelled attachment
        \\                      points of CORE
        \\  --keep-hydrogen-rgroups
        \\                      Keep user labels that are hydrogen everywhere
        \\
        ,
    },
    .{ .name = "brics-build", .group = .fragmentation, .synopsis = "zchem brics-build [options] [FILE]", .summary = "Build molecules from BRICS fragments" },
    .{ .name = "molzip", .group = .fragmentation, .synopsis = "zchem molzip [options] [FILE]", .summary = "Join fragments at labelled dummies (zchem brics-build --help)" },
    .{ .name = "enumerate", .group = .fragmentation, .synopsis = "zchem enumerate [options] [FILE]", .summary = "Molecules of V3000 variation records (zchem brics-build --help)" },
    // Reactions
    .{
        .name = "react",
        .group = .reactions,
        .synopsis = "zchem react [options] REACTION_SMARTS [FILE]",
        .summary = "Apply a reaction SMARTS to the molecules of each line",
        .text =
        \\Apply a reaction to the molecules of each line and write the products,
        \\one line per product set.
        \\
        \\Options:
        \\  --no-sanitize     Write the products as the reaction leaves them: no
        \\                    valence check, no aromaticity or stereo perception,
        \\                    atoms in the order they were built
        \\  --unique          Write each distinct product set of a line once
        \\  --max-products N  Stop after N matches per reactant and N product
        \\                    sets per line (default 1000)
        \\  --check           Only read the reaction: write the number of its
        \\                    templates and of the errors and warnings RDKit's
        \\                    Validate would count; exit status 1 on errors
        \\
        \\REACTION_SMARTS is "reactants>>products" or "reactants>agents>products"
        \\with atom maps, as RDKit reads it. A reaction with N reactant templates
        \\reads N SMILES per line, separated by blanks or tabs, in the order of
        \\the templates; the rest of the line is copied after every product set.
        \\Each combination of matches gives one product set, written as the
        \\canonical SMILES of its products joined by "."; symmetric matches give
        \\the same set more than once unless --unique is given. A line whose
        \\molecules do not all match writes nothing. A product set with a product
        \\that cannot be sanitized is reported on standard error and left out.
        \\
        ,
    },
    .{ .name = "rxn", .group = .reactions, .synopsis = "zchem rxn COMMAND [options] [FILE...]", .summary = "Reactions: convert, roles, fingerprints, templates (rdchiral), ..." },
    // 3D
    .{
        .name = "embed",
        .group = .three_d,
        .synopsis = "zchem embed [options] [FILE]",
        .summary = "3D conformers (distance geometry, then UFF or MMFF)",
        .text =
        \\Generate a 3D conformer of each molecule, with explicit hydrogens, and
        \\write them as an SD file: distance geometry, then a UFF optimization.
        \\
        \\Options:
        \\  --seed N          Seed of the random numbers (default 42). The same
        \\                    seed gives the same coordinates
        \\  --no-optimize     Write the result of distance geometry as it is
        \\  --conformers N    Generate N conformers and write the one with the
        \\                    lowest UFF energy (default 1, at most 100000)
        \\  --max-iters N     Iterations of the UFF optimization (default 1000)
        \\  --force-field NAME
        \\                    uff (default), mmff94 or mmff94s: the force field
        \\                    of the optimization and of the energies (fields
        \\                    MMFF_ENERGY and MMFF_CONVERGED with --all); a
        \\                    molecule MMFF has no types for is not optimized
        \\  --max-attempts N  Attempts per fragment (default: ten per atom,
        \\                    between 30 and 200)
        \\  --all             With --conformers N: write every conformer, lowest
        \\                    UFF energy first, each with the fields CONFORMER,
        \\                    UFF_ENERGY and UFF_CONVERGED
        \\  --prune-rms T     With --all: leave out a conformer whose heavy-atom
        \\                    RMSD to one of lower energy is below T Angstrom
        \\                    (symmetry-aware)
        \\  --verbose         Report the attempts and the final energy of every
        \\                    molecule on standard error
        \\  --torsions NAME   zchem (default: chairs and staggered chains),
        \\                    etkdg_v3 or sr_etkdg_v3 (RDKit's experimental
        \\                    torsion preferences and basic-knowledge terms)
        \\  --exp-torsions    Write the torsions the ETKDG patterns assign
        \\                    (BOND:PATTERN:A1-A2-A3-A4, hydrogens as atoms; the
        \\                    etkdg_v3 tables unless --torsions says otherwise)
        \\                    and the input line instead of conformers
        \\  --core REF.sdf    Keep the atoms that correspond to the first record
        \\                    of REF.sdf at its coordinates (the reference as a
        \\                    substructure, else the largest common substructure
        \\                    with whole rings); field CORE_RMSD
        \\  --core-smarts P   With --core: the atoms matched by P in both
        \\  --distance I,J,MIN,MAX
        \\                    Keep atoms I and J (zero-based; hydrogens follow
        \\                    the input's atoms) MIN to MAX Angstrom apart;
        \\                    repeatable
        \\  --bounds-matrix   Write the distance bounds (TITLE I J LOWER UPPER
        \\                    KIND per pair, hydrogens as atoms) instead
        \\
        \\The record title is the text after the SMILES. A molecule for which no
        \\conformer with the stereo of the SMILES is found is reported on standard
        \\error and left out; the exit status is then 2.
        \\
        ,
    },
    .{ .name = "conformers", .group = .three_d, .synopsis = "zchem conformers cluster|boltzmann|constrain FILE.sdf [options]", .summary = "Conformer sets: clustering, Boltzmann weights, constraints" },
    .{ .name = "torsion-scan", .group = .three_d, .synopsis = "zchem torsion-scan --atoms I,J,K,L [options] FILE.sdf", .summary = "Energy profile of a torsion (see zchem conformers --help)" },
    .{ .name = "rotor-search", .group = .three_d, .synopsis = "zchem rotor-search [options] FILE.smi", .summary = "Systematic rotor search (see zchem conformers --help)" },
    .{
        .name = "uff",
        .group = .three_d,
        .synopsis = "zchem uff [options] [FILE.sdf]",
        .summary = "UFF energies and optimization",
        .text =
        \\Read an SD file with 3D coordinates and explicit hydrogens and write
        \\the UFF energy of each record in kcal/mol, in total and by kind of
        \\term, with the atom types (a type followed by "?" has no parameters),
        \\as a tab-separated table with a header line.
        \\
        \\Options:
        \\  --optimize        Write the records with their geometry optimized as
        \\                    an SD file, with the fields UFF_ENERGY and
        \\                    UFF_CONVERGED, instead of the table. UFF_CONVERGED
        \\                    is 0 when --max-iters were not enough, and when
        \\                    the minimization failed (no descent direction,
        \\                    as with atoms piled on one point, or a NaN
        \\                    energy), which a message reports
        \\  --max-iters N     Iterations of the optimization (default 200)
        \\
        ,
    },
    .{
        .name = "mmff",
        .group = .three_d,
        .synopsis = "zchem mmff [options] [FILE.sdf]",
        .summary = "MMFF94 energies, types, charges and optimization",
        .text =
        \\Read an SD file with 3D coordinates and explicit hydrogens and write
        \\the MMFF94 (or MMFF94s) energy of each record in kcal/mol: energies
        \\by kind of term, numeric MMFF atom types (0 where there is none) and
        \\MMFF partial charges, as a tab-separated table with a header line.
        \\
        \\Options:
        \\  --variant NAME    mmff94 (default) or mmff94s
        \\  --dielectric-model constant|distance
        \\                    Electrostatics with a constant (default) or a
        \\                    distance-dependent dielectric
        \\  --dielectric X    Dielectric constant (default 1)
        \\  --interfragment   Non-bonded terms between fragments too
        \\  --optimize        Write the records with their geometry optimized as
        \\                    an SD file, with the fields MMFF_ENERGY and
        \\                    MMFF_CONVERGED, instead of the table. MMFF_CONVERGED
        \\                    is 0 when --max-iters were not enough, and when
        \\                    the minimization failed (no descent direction,
        \\                    as with atoms piled on one point, or a NaN
        \\                    energy), which a message reports
        \\  --max-iters N     Iterations of the optimization (default 200)
        \\
        ,
    },
    .{
        .name = "addhs",
        .group = .three_d,
        .synopsis = "zchem addhs [FILE.sdf]",
        .summary = "Add hydrogens with coordinates to an SD file",
        .text =
        \\Read an SD file and write it with every hydrogen as an atom, placed
        \\from the coordinates of its neighbours (RDKit's AddHs with addCoords).
        \\
        ,
    },
    .{
        .name = "orient",
        .group = .three_d,
        .synopsis = "zchem orient [--with-hs] [FILE.sdf]",
        .summary = "Records in the frame of their principal axes",
        .text =
        \\Write the records of an SD file in the frame of their principal axes
        \\(CanonicalizeConformer), centroid at the origin.
        \\
        \\Options:
        \\  --with-hs       Count hydrogens
        \\
        ,
    },
    .{
        .name = "setgeom",
        .group = .three_d,
        .synopsis = "zchem setgeom OPTIONS [FILE.sdf]",
        .summary = "Set bond lengths, angles and dihedrals",
        .text =
        \\Set bond lengths and angles or dihedrals (degrees) of the records of an
        \\SD file, atoms numbered from 0. The far side of the bond moves, as in
        \\RDKit. A record whose atoms of an angle are on one line, or whose end
        \\atom of a dihedral lies on its axis, fails (Collinear) and is not
        \\written.
        \\
        \\Options (repeatable):
        \\  --length I J A
        \\  --angle I J K DEG
        \\  --dihedral I J K L DEG
        \\
        ,
    },
    .{
        .name = "align",
        .group = .three_d,
        .synopsis = "zchem align --o3a|--crippen [options] REF.sdf PROBE.sdf",
        .summary = "Open3DAlign of probe records onto reference records",
        .text =
        \\Open3DAlign, record i of PROBE onto record i of REF; hydrogens as
        \\atoms; the aligned probes are written as an SD file with the fields
        \\O3A_SCORE and O3A_RMSD.
        \\
        \\Options:
        \\  --o3a             MMFF94 atom types and charges (RDKit's GetO3A)
        \\  --crippen         Crippen logP contributions (GetCrippenO3A)
        \\  --reflect         Allow the probe's mirror image
        \\  --accuracy N      0 (default) to 3, faster and coarser
        \\  --local           Refine the superposition the records already have
        \\  --table           Write score, RMSD, the matched atoms (PROBE:REF,
        \\                    0-based) and the probe's name instead
        \\
        ,
    },
    .{
        .name = "rms",
        .group = .three_d,
        .synopsis = "zchem rms [options] REF.sdf PROBE.sdf",
        .summary = "RMSD between records (RDKit's GetBestRMS)",
        .text =
        \\Read two SD files and write the RMSD between their records, record by
        \\record, after superposition and minimized over the ways the probe maps
        \\onto the reference (RDKit's GetBestRMS), followed by a tab and the
        \\probe's title.
        \\
        \\Options:
        \\  --heavy           Leave hydrogens out (as RDKit after RemoveHs)
        \\  --no-symmetry     Pair atom i with atom i instead of trying every map
        \\  --no-align        Compare the coordinates as they are (CalcRMS)
        \\  --max-matches N   Maps tried at most (default 1000000)
        \\
        ,
    },
    .{
        .name = "tfd",
        .group = .three_d,
        .synopsis = "zchem tfd [options] REF.sdf [PROBE.sdf]",
        .summary = "Torsion fingerprint deviation",
        .text =
        \\Torsion fingerprint deviation (RDKit's TorsionFingerprints): with two
        \\SD files, the TFD between their records pair by pair, then a tab and
        \\the probe's name; with one, the records are conformers of one molecule
        \\and line i lists the TFD of record i + 1 to records 1 to i
        \\(GetTFDMatrix).
        \\
        \\Options:
        \\  --no-weights      Every torsion counts alike
        \\  --max-dev spec    Normalize each torsion by its own largest
        \\                    deviation (default: equal, 180 degrees)
        \\  --symm-radius N   Radius of the invariants that make neighbours
        \\                    equivalent (default 2)
        \\  --keep-colinear   Measure torsions across triple bonds instead of
        \\                    leaving those bonds out
        \\  --details         With two files: add the torsions, the weights
        \\                    and the angles of both records (tfd.writeDetails)
        \\
        ,
    },
    .{
        .name = "shape",
        .group = .three_d,
        .synopsis = "zchem shape [options] REF.sdf PROBE.sdf",
        .summary = "Shape distance between records on a grid",
        .text =
        \\Read two SD files and write the shape distance between their records
        \\as placed, pair by pair, on a 3D grid (RDKit's ShapeTanimotoDist).
        \\
        \\Options:
        \\  --metric M      tanimoto (default), tversky (similarity, --alpha,
        \\                  --beta) or protrude
        \\  --spacing, --bits, --vdw-scale, --step, --max-layers, --with-hs,
        \\  --no-reorder    As RDKit's arguments
        \\  --orient        Put each molecule on its principal axes first
        \\
        \\A pair whose grid would have more than 2^27 points (a tiny spacing,
        \\or molecules far apart) fails with GridTooLarge.
        \\
        ,
    },
    .{
        .name = "usr",
        .group = .three_d,
        .synopsis = "zchem usr [--cat] [FILE.sdf]",
        .summary = "USR and USRCAT shape descriptors",
        .text =
        \\Read an SD file with 3D coordinates and write the USR shape descriptor
        \\of each record (12 numbers, tab-separated, then the title). Hydrogens
        \\count when they are atoms.
        \\
        \\Options:
        \\  --cat           Write USRCAT (60 numbers)
        \\  --classes       Write the atoms of each USRCAT feature class instead
        \\                  (one column per class, atom numbers from 0 separated
        \\                  by commas)
        \\
        ,
    },
    .{
        .name = "usrscore",
        .group = .three_d,
        .synopsis = "zchem usrscore A.tsv B.tsv",
        .summary = "USR similarity of two tables written by usr",
        .text =
        \\Read two tables written by usr and write the USR similarity of each
        \\pair of lines. A pair that cannot be compared (no numbers, an empty
        \\line, USR against USRCAT) is reported on standard error and written
        \\as an empty line. When one file has more lines than the other, that
        \\is reported and the command stops at the end of the shorter one.
        \\The exit status is then 2.
        \\
        ,
    },
    .{
        .name = "desc3d",
        .group = .three_d,
        .synopsis = "zchem desc3d [--no-masses] [FILE.sdf]",
        .summary = "3D shape descriptors (PMI, NPR, radius of gyration, ...)",
        .text =
        \\Read an SD file with 3D coordinates and write RDKit's 3D shape
        \\descriptors of each record (PMI1-3, NPR1-2, radius of gyration,
        \\inertial shape factor, eccentricity, asphericity, spherocity index,
        \\PBF) as a tab-separated table with a header line. Hydrogens count
        \\when they are atoms.
        \\
        \\Options:
        \\  --no-masses     Weigh every atom 1
        \\
        ,
    },
    .{ .name = "desc3d-vec", .group = .three_d, .synopsis = "zchem desc3d-vec --type T [options] [FILE]", .summary = "RDKit's 3D descriptor vectors (WHIM, RDF, MoRSE, GETAWAY, ...)" },
    .{ .name = "sasa", .group = .three_d, .synopsis = "zchem sasa [--probe R] [--per-atom] [FILE.sdf]", .summary = "Solvent accessible surface area (see zchem desc3d-vec --help)" },
    .{ .name = "dclv", .group = .three_d, .synopsis = "zchem dclv [--probe R] [FILE.sdf]", .summary = "Double cubic lattice volume (see zchem desc3d-vec --help)" },
    .{ .name = "jazzy", .group = .three_d, .synopsis = "zchem jazzy [--atoms] [--strengths] [FILE.sdf]", .summary = "Hydrogen-bond strengths and hydration free energy (Jazzy)" },
    .{ .name = "pharm3d", .group = .three_d, .synopsis = "zchem pharm3d match|embed --features LIST [options] FILE", .summary = "3D pharmacophore search in conformers, embedding onto one" },
    .{ .name = "featmap", .group = .three_d, .synopsis = "zchem featmap score|write --ref REF.sdf [options] [FILE.sdf]", .summary = "Feature map scores (see zchem pharm3d --help)" },
    // Drawing
    .{
        .name = "depict",
        .group = .drawing,
        .synopsis = "zchem depict [options] [FILE]",
        .summary = "Draw molecules (or a reaction) as SVG",
        .text =
        \\Draw each molecule as SVG, one <svg> element after another.
        \\
        \\Options:
        \\  --highlight SMARTS  Mark the atoms the pattern matches
        \\  --bond-length N     Length of a bond in pixels (default 36)
        \\  --background COLOR  Fill behind the drawing (default: transparent)
        \\  --no-color          One colour, taken from the surrounding text
        \\  --methyl            Label terminal carbon atoms
        \\  --align-to TEMPLATE Draw molecules that contain the template (a SMILES, or
        \\                      a SMARTS: the first match sets the layout) with it
        \\                      in one orientation, at the same coordinates
        \\  --straighten        Rotate drawings so bonds lie on multiples of 30 degrees
        \\  --molfile           Write the depictions as an SD file, not as drawings
        \\  --indices           Write atom indices (--bond-indices: bond indices)
        \\  --stereo            Write CIP labels (R/S, E/Z) and enhanced stereo groups
        \\  --wavy              Wavy bond on unspecified stereocentres
        \\  --no-maps           Do not write atom map numbers
        \\  --legend            Write the name after the SMILES under the drawing
        \\  --size WxH          Fixed image size in pixels; the drawing is fitted to it
        \\  --grid COLS         One image with COLS molecules per row (--cell WxH:
        \\                      size of a cell, default 260x220)
        \\  --weights NAME      Circles with the size of per-atom crippen (logP
        \\                      contributions) or gasteiger (charges), red positive
        \\  --reaction TEXT     Draw a reaction (reactants>agents>products, SMILES
        \\                      or SMARTS whose atoms are valid SMILES); no input is
        \\                      read. --maps writes the atom maps
        \\
        \\--threads draws the molecules on several threads, except with --grid
        \\or a SMARTS --align-to template, where a molecule depends on the ones
        \\before it: those run on one thread.
        \\
        ,
    },
    // Graphs, rings and aromaticity
    .{ .name = "graph", .group = .graphs, .synopsis = "zchem graph distances|paths|rings|symmetry|automorphisms|atoms ...", .summary = "Distances, paths, rings, symmetry classes, automorphisms, RDKit's atom values" },
    .{ .name = "aromaticity", .group = .graphs, .synopsis = "zchem aromaticity --model M [FILE.smi]", .summary = "Aromaticity under another model (see zchem graph --help)" },
    .{ .name = "rings", .group = .graphs, .synopsis = "zchem rings [--pucker] [FILE]", .summary = "Ring systems and puckering (zchem scaffold-tree --help)" },
    // Datasets and machine learning
    .{ .name = "featurize", .group = .datasets, .synopsis = "zchem featurize --spec SPEC -o OUT [options] [FILE]", .summary = "Feature matrices for machine learning" },
    .{ .name = "split", .group = .datasets, .synopsis = "zchem split --method M (-o PREFIX | --assign FILE) [options] [FILE]", .summary = "Training, validation and test sets, or folds" },
    .{ .name = "dataset", .group = .datasets, .synopsis = "zchem dataset dedupe|filter|sort|sample|stats [options] [FILE]", .summary = "Dataset tools: deduplicate, filter, sort, sample, statistics" },
};

test "every command has one entry" {
    for (commands, 0..) |a, i| {
        for (commands[i + 1 ..]) |b| try std.testing.expect(!std.mem.eql(u8, a.name, b.name));
        try std.testing.expect(std.mem.startsWith(u8, a.synopsis, "zchem "));
    }
}
