/*
 * zchem: C interface.
 *
 * Molecules and queries are opaque handles owned by the caller and released
 * with zchem_mol_free / zchem_query_free. Strings and buffers the library
 * returns are allocated with malloc and released with zchem_free (or free).
 * A function that can fail returns NULL or a negative number;
 * zchem_last_error() then describes the failure of the calling thread's
 * last call.
 *
 * Threads: different handles can be used from different threads at the
 * same time. One handle must not be used by two threads at once, not even
 * through functions taking it as const: a molecule caches its ring
 * information on first use.
 */
#ifndef ZCHEM_H
#define ZCHEM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct zchem_mol zchem_mol;
typedef struct zchem_query zchem_query;
typedef struct zchem_reaction zchem_reaction;

/* Library version, e.g. "0.1.0". */
const char *zchem_version(void);
/* Message for the last failed call on this thread; "" if there was none.
 * Valid until the thread's next call into the library. */
const char *zchem_last_error(void);
/* Releases anything the library returned as a pointer other than a handle. */
void zchem_free(void *ptr);

/* --- molecules --------------------------------------------------------- */

/* Reads SMILES, checks valences and perceives aromaticity and stereo. */
zchem_mol *zchem_mol_from_smiles(const char *smiles, size_t len);
/* Like zchem_mol_from_smiles for SMILES written by RDKit: lone-pair
 * stereocentres with a ring-closure digit are read as RDKit means them. */
zchem_mol *zchem_mol_from_rdkit_smiles(const char *smiles, size_t len);
/* Reads an MDL Molfile (V2000 or V3000); coordinates are kept. */
zchem_mol *zchem_mol_from_molblock(const char *text, size_t len);
/* Flags of the readers that take them. ZCHEM_READ_LENIENT keeps what the
 * valence and aromaticity checks reject, as written, and marks the atoms
 * (zchem_mol_warnings): an atom over its valence gets no hydrogens, an
 * aromatic system without a Kekule structure stays aromatic, an aromatic
 * atom that can be in no aromatic system is read as aliphatic. Syntax errors
 * fail either way, and a molecule the checks accept comes out the same.
 * ZCHEM_READ_RDKIT_SMILES is the dialect of zchem_mol_from_rdkit_smiles. */
#define ZCHEM_READ_LENIENT 2
#define ZCHEM_READ_RDKIT_SMILES 4
zchem_mol *zchem_mol_from_smiles_flags(const char *smiles, size_t len, int flags);
zchem_mol *zchem_mol_from_molblock_flags(const char *text, size_t len, int flags);
/* A component of the wwPDB Chemical Component Dictionary (or a file in its
 * format) from the text of one data block, built from its atom and bond
 * tables as zchem ccd does. flags: ZCHEM_READ_LENIENT. */
zchem_mol *zchem_mol_from_ccd(const char *text, size_t len, int flags);
/* Bits of what lenient reading accepted; 0 when nothing (and always after a
 * strict reading). */
enum {
    ZCHEM_WARN_OVER_VALENCE = 1,
    ZCHEM_WARN_NOT_KEKULIZED = 2,
    ZCHEM_WARN_AROMATIC_OUTSIDE_RING = 4
};
/* The warnings of every atom together. */
int zchem_mol_warnings(const zchem_mol *mol);
/* The warnings of one atom; -1 when the index is out of range. */
int zchem_mol_atom_warnings(const zchem_mol *mol, uint32_t index);
/* Reads what zchem_mol_to_bytes wrote. Not for untrusted input: the bytes
 * are checked for consistency, not for chemistry. */
zchem_mol *zchem_mol_from_bytes(const uint8_t *bytes, size_t len);
zchem_mol *zchem_mol_clone(const zchem_mol *mol);
void zchem_mol_free(zchem_mol *mol);

enum {
    ZCHEM_SMILES_DEFAULT = 0,      /* canonical, with stereo and isotopes */
    ZCHEM_SMILES_NOT_CANONICAL = 1, /* atoms in their own order */
    ZCHEM_SMILES_NOT_ISOMERIC = 2,  /* without stereo and isotopes */
    ZCHEM_SMILES_CX = 4,            /* append a CXSMILES block with enhanced stereo groups */
    ZCHEM_SMILES_CX_COORDS = 8      /* ... and with radicals and the molecule's coordinates */
};
/* NUL-terminated SMILES. zchem_mol_from_smiles reads the CXSMILES block
 * back (coordinates, enhanced stereo). */
char *zchem_mol_to_smiles(zchem_mol *mol, int flags);

enum {
    ZCHEM_MOLBLOCK_DEFAULT = 0,
    ZCHEM_MOLBLOCK_V3000 = 1,     /* V3000 even where V2000 would do */
    ZCHEM_MOLBLOCK_NO_COORDS = 2  /* do not draw a molecule without coordinates */
};
/* NUL-terminated Molfile. A molecule without coordinates is drawn in 2D. */
char *zchem_mol_to_molblock(zchem_mol *mol, int flags);
/* Compact binary form for storage; *len receives its size. */
uint8_t *zchem_mol_to_bytes(const zchem_mol *mol, size_t *len);

uint32_t zchem_mol_num_atoms(const zchem_mol *mol);
uint32_t zchem_mol_num_bonds(const zchem_mol *mol);

typedef struct zchem_atom {
    uint8_t atomic_num;
    int8_t formal_charge;
    uint16_t isotope;          /* mass number, 0 if unspecified */
    uint8_t hydrogens;         /* hydrogens that are not atoms of the graph */
    uint8_t radical_electrons;
    uint8_t is_aromatic;
    uint8_t degree;            /* bonds to atoms of the graph */
    uint32_t atom_map;
} zchem_atom;

typedef struct zchem_bond {
    uint32_t begin;
    uint32_t end;
    uint8_t order;             /* ZCHEM_BOND_* */
    uint8_t is_aromatic;
} zchem_bond;

enum {
    ZCHEM_BOND_ZERO = 0,
    ZCHEM_BOND_SINGLE = 1,
    ZCHEM_BOND_DOUBLE = 2,
    ZCHEM_BOND_TRIPLE = 3,
    ZCHEM_BOND_QUADRUPLE = 4,
    ZCHEM_BOND_AROMATIC = 5,
    ZCHEM_BOND_DATIVE = 6      /* from begin (donor) to end */
};

/* 0 on success, -1 if the index is out of range. */
int zchem_mol_atom(const zchem_mol *mol, uint32_t index, zchem_atom *out);
int zchem_mol_bond(const zchem_mol *mol, uint32_t index, zchem_bond *out);
/* Copies x, y, z of every atom into out (3 * num_atoms doubles). Returns 3
 * for a 3D geometry, 2 for a 2D depiction, 0 if the molecule has no
 * coordinates (out untouched). */
int zchem_mol_coords(const zchem_mol *mol, double *out);
/* Generates a 2D depiction, replacing any coordinates. 0 on success. */
int zchem_mol_compute_2d_coords(zchem_mol *mol);

/* CIP descriptors. One character per atom into atoms (num_atoms bytes) and
 * per bond into bonds (num_bonds bytes), either may be NULL: 'R' 'S' 'r'
 * 's' for centres, 'E' 'Z' 'e' 'z' for double bonds, '?' for a stereo mark
 * whose descriptor could not be determined, ' ' where there is none.
 * 0 on success. */
int zchem_mol_cip_labels(zchem_mol *mol, char *atoms, char *bonds);

/* A drawing of the molecule as an SVG element (NUL-terminated). Atoms
 * listed in highlight (n_highlight of them, may be NULL) are marked, with
 * the bonds between them. A molecule without 2D coordinates is laid out
 * first; the molecule itself is not changed. */
char *zchem_mol_to_svg(zchem_mol *mol, const uint32_t *highlight, size_t n_highlight);

/* --- 3D coordinates ------------------------------------------------------ */

#define ZCHEM_EMBED_NO_OPTIMIZE 1 /* leave the conformer as distance geometry gives it */
/* A 3D conformer as a new molecule: the atoms of the input in their order,
 * then its hydrogens as atoms, with 3D coordinates that have the stereo of
 * the input. Distance geometry followed by UFF; the same seed gives the same
 * coordinates. With conformers > 1 the one of lowest UFF energy is returned.
 * *energy (may be NULL) receives the UFF energy in kcal/mol, NaN when the
 * conformer was not optimized (an atom UFF has no type for). NULL when no
 * conformer was found. */
zchem_mol *zchem_mol_embed(const zchem_mol *mol, uint64_t seed, uint32_t conformers, int flags, double *energy);
/* Makes every implicit hydrogen an atom, in place, after the existing atoms;
 * coordinates are dropped. 0 on success. */
int zchem_mol_add_hs(zchem_mol *mol);
/* UFF energy in kcal/mol of a molecule with explicit hydrogens and 3D
 * coordinates (as zchem_mol_embed returns). 0 on success. */
int zchem_mol_uff_energy(zchem_mol *mol, double *out);
/* Moves the atoms to a nearby minimum of the UFF energy. Returns 0 when
 * converged, 1 when max_iterations were not enough (call again to go on),
 * -1 on error or when the minimization failed (no descent direction, as
 * with atoms piled on one point, or a NaN energy; calling again does not
 * help, zchem_last_error says which). *energy (may be NULL) receives the
 * final energy, also when the minimization failed. */
int zchem_mol_uff_optimize(zchem_mol *mol, uint32_t max_iterations, double *energy);

/* --- maximum common substructure ----------------------------------------- */

enum {
    ZCHEM_MCS_DEFAULT = 0,              /* same element, same bond order (aromatic as single) */
    ZCHEM_MCS_ATOMS_ANY = 1,            /* any atom matches any atom */
    ZCHEM_MCS_ATOMS_ISOTOPES = 2,       /* same isotope label, whatever the element */
    ZCHEM_MCS_BONDS_ORDER_EXACT = 4,    /* aromatic is an order of its own */
    ZCHEM_MCS_BONDS_ANY = 8,            /* any bond matches any bond */
    ZCHEM_MCS_RING_MATCHES_RING_ONLY = 0x10,
    ZCHEM_MCS_COMPLETE_RINGS_ONLY = 0x20,
    ZCHEM_MCS_MAXIMIZE_ATOMS = 0x40     /* most atoms, then most bonds; default the reverse */
};
/* The maximum common substructure of n >= 2 molecules, what RDKit's
 * rdFMCS.FindMCS answers, as a NUL-terminated SMARTS (empty when nothing is
 * shared); the same for any order of the molecules and of their atoms.
 * threshold is the fraction of the molecules that must contain it (1 for
 * all). max_steps stops the search after that many steps (0: no limit);
 * *canceled is then 1 and the substructure common but maybe not the
 * largest. num_atoms, num_bonds and canceled may be NULL. The molecules'
 * cached ring information may be filled in. */
char *zchem_find_mcs(zchem_mol *const *mols, size_t n, int flags, double threshold, uint64_t max_steps,
                     uint32_t *num_atoms, uint32_t *num_bonds, int *canceled);

/* --- standardization ---------------------------------------------------- */

enum {
    ZCHEM_FRAGMENT_DEFAULT = 0,
    ZCHEM_FRAGMENT_PREFER_ORGANIC = 1,  /* a fragment with carbon beats one without */
    ZCHEM_FRAGMENT_HEAVY_ATOMS_ONLY = 2 /* do not count hydrogens when comparing sizes */
};
/* The largest connected component as a new molecule (RDKit's
 * LargestFragmentChooser). */
zchem_mol *zchem_mol_largest_fragment(const zchem_mol *mol, int flags);
/* Every connected component as a new molecule. Returns their number, or -1;
 * *out receives a malloc'ed array of that many handles (NULL for an empty
 * molecule). Free each handle and then the array. */
long zchem_mol_fragments(const zchem_mol *mol, zchem_mol ***out);

enum {
    ZCHEM_UNCHARGE_DEFAULT = 0,
    ZCHEM_UNCHARGE_FORCE = 1,           /* neutralize what can be, even if a net charge remains */
    ZCHEM_UNCHARGE_PROTONATION_ONLY = 2 /* add and remove protons only, no hydrides */
};
/* A neutralized copy: charges removed by adding and removing hydrogens
 * where that is possible (RDKit's Uncharger). */
zchem_mol *zchem_mol_uncharge(const zchem_mol *mol, int flags);
/* The Murcko scaffold: ring systems and the linkers between them. With
 * generic != 0, every atom becomes carbon and every bond single. */
zchem_mol *zchem_mol_murcko_scaffold(const zchem_mol *mol, int generic);
/* A copy with functional groups in their conventional form (nitro groups,
 * sulfoxides, separated charges ...): RDKit's Normalizer. */
zchem_mol *zchem_mol_normalize(const zchem_mol *mol);
/* The largest fragment, neutralized (RDKit's ChargeParent with
 * skipStandardize; see ZCHEM_STD_CHARGE_PARENT for the one with clean-up). */
zchem_mol *zchem_mol_charge_parent(const zchem_mol *mol);

typedef enum zchem_standardization {
    ZCHEM_STD_CLEANUP = 0,            /* RDKit's Cleanup: metals disconnected, groups
                                       * normalized, acids reionized */
    ZCHEM_STD_DISCONNECT_METALS = 1,  /* MetalDisconnector */
    ZCHEM_STD_REIONIZE = 2,           /* Reionizer: the strongest acids ionized first */
    ZCHEM_STD_REMOVE_FRAGMENTS = 3,   /* FragmentRemover: salts and solvents */
    ZCHEM_STD_CANONICAL_TAUTOMER = 4, /* TautomerEnumerator.Canonicalize */
    ZCHEM_STD_FRAGMENT_PARENT = 5,    /* the parents, each after the clean-up */
    ZCHEM_STD_CHARGE_PARENT = 6,
    ZCHEM_STD_ISOTOPE_PARENT = 7,
    ZCHEM_STD_STEREO_PARENT = 8,
    ZCHEM_STD_TAUTOMER_PARENT = 9,
    ZCHEM_STD_SUPER_PARENT = 10
} zchem_standardization;
/* Or'ed to a parent: without the clean-up first (RDKit's skipStandardize). */
#define ZCHEM_STD_SKIP_CLEANUP 0x100
/* One step of RDKit's rdMolStandardize, or one of its parents, as a new
 * molecule. */
zchem_mol *zchem_mol_standardize(const zchem_mol *mol, int which);
/* The tautomers RDKit's TautomerEnumerator finds, in the order of their
 * canonical SMILES. Returns their number, or -1; *out receives a malloc'ed
 * array of handles as zchem_mol_fragments gives. *truncated (may be NULL)
 * is set to 1 when the enumeration stopped at one of its limits (1000
 * tautomers, 1000 transform matches). */
long zchem_mol_tautomers(const zchem_mol *mol, zchem_mol ***out, int *truncated);
/* Drop all stereo marks, or all isotope labels, in place. 0 on success. */
int zchem_mol_remove_stereo(zchem_mol *mol);
int zchem_mol_remove_isotopes(zchem_mol *mol);

/* --- descriptors ------------------------------------------------------- */

typedef enum zchem_descriptor {
    ZCHEM_MOL_WEIGHT = 0,
    ZCHEM_EXACT_MASS = 1,
    ZCHEM_CRIPPEN_LOGP = 2,
    ZCHEM_CRIPPEN_MR = 3,
    ZCHEM_TPSA = 4,
    ZCHEM_HBOND_ACCEPTORS = 5,
    ZCHEM_HBOND_DONORS = 6,
    ZCHEM_HEAVY_ATOMS = 7,
    ZCHEM_HETEROATOMS = 8,
    ZCHEM_ROTATABLE_BONDS = 9,
    ZCHEM_RINGS = 10,
    ZCHEM_AROMATIC_RINGS = 11,
    ZCHEM_FRACTION_CSP3 = 12,
    ZCHEM_FORMAL_CHARGE = 13,
    ZCHEM_STEREOCENTERS = 14,
    ZCHEM_UNSPECIFIED_STEREOCENTERS = 15,
    ZCHEM_QED = 16,
    ZCHEM_LABUTE_ASA = 17,
    ZCHEM_BALABAN_J = 18,
    ZCHEM_BERTZ_CT = 19,
    ZCHEM_HALL_KIER_ALPHA = 20,
    ZCHEM_KAPPA1 = 21,
    ZCHEM_KAPPA2 = 22,
    ZCHEM_KAPPA3 = 23,
    ZCHEM_SPIRO_ATOMS = 24,
    ZCHEM_BRIDGEHEAD_ATOMS = 25,
    ZCHEM_AMIDE_BONDS = 26
} zchem_descriptor;

/* 0 on success with the value in *out (counts as whole numbers). */
int zchem_mol_descriptor(zchem_mol *mol, zchem_descriptor which, double *out);
/* NUL-terminated molecular formula in Hill order, e.g. "C9H8O4". */
char *zchem_mol_formula(const zchem_mol *mol);

/* --- mordred descriptors ------------------------------------------------ */

/* Number of descriptors in mordred's 2D set (1,613). */
size_t zchem_mordred_count(void);
/* Name of descriptor i as mordred prints it ("ABC", "ATS0dv", "SpMax_A" ...),
 * NULL if i is out of range. Static: do not free. */
const char *zchem_mordred_name(size_t index);
/* Computes all of them into out (zchem_mordred_count() doubles), in
 * mordred's order. A value mordred reports as missing is NaN. 0 on success. */
int zchem_mol_mordred(zchem_mol *mol, double *out);

/* --- substructure search ----------------------------------------------- */

/* A pattern written as SMARTS. */
zchem_query *zchem_query_from_smarts(const char *smarts, size_t len);
/* A molecule used as a pattern, compared the way RDKit compares one. */
zchem_query *zchem_query_from_mol(const zchem_mol *mol);
void zchem_query_free(zchem_query *query);
uint32_t zchem_query_num_atoms(const zchem_query *query);

enum {
    ZCHEM_MATCH_DEFAULT = 0,
    ZCHEM_MATCH_CHIRALITY = 1,   /* stereo written in the pattern must match */
    ZCHEM_MATCH_ALL_MAPPINGS = 2 /* do not merge matches on the same atoms */
};

/* 1 if the pattern occurs in the molecule, 0 if not, -1 on failure. */
int zchem_has_substruct_match(zchem_mol *mol, const zchem_query *query, int flags);
/* Finds up to max_matches matches. Returns their number, or -1. *atoms
 * receives a malloc'ed array of that many rows of
 * zchem_query_num_atoms(query) atom indices of the molecule, one per
 * pattern atom (NULL when there is no match). */
long zchem_substruct_matches(zchem_mol *mol, const zchem_query *query, int flags,
                             size_t max_matches, uint32_t **atoms);

/* --- reactions ---------------------------------------------------------- */

/* A reaction written as reaction SMARTS: "reactants>>products" with atom
 * maps, as RDKit reads it. */
zchem_reaction *zchem_reaction_from_smarts(const char *smarts, size_t len);
void zchem_reaction_free(zchem_reaction *reaction);
uint32_t zchem_reaction_num_reactants(const zchem_reaction *reaction);
uint32_t zchem_reaction_num_products(const zchem_reaction *reaction);
/* Applies the reaction to zchem_reaction_num_reactants molecules, in the
 * order of its reactant templates. Returns the number of product sets (one
 * per way the reaction applies, at most max_sets), or -1. *products
 * receives a malloc'ed array of that many rows of
 * zchem_reaction_num_products handles (NULL when there is none): free each
 * handle and then the array. Products are sanitized; a set with a product
 * that is not a valid molecule is left out. */
long zchem_reaction_run(const zchem_reaction *reaction, zchem_mol *const *reactants,
                        size_t max_sets, zchem_mol ***products);

/* --- fingerprints ------------------------------------------------------ */

typedef enum zchem_fingerprint_type {
    ZCHEM_FP_MORGAN = 0,  /* param: radius (2 = ECFP4) */
    ZCHEM_FP_RDKIT = 1,   /* param: longest path in bonds, 1 to 16 (RDKit: 7) */
    ZCHEM_FP_PATTERN = 2, /* param unused */
    ZCHEM_FP_MACCS = 3,   /* param and n_bits unused; 167 bits */
    ZCHEM_FP_ATOM_PAIR = 4,      /* param unused; n_bits at least 5 */
    ZCHEM_FP_TORSION = 5,        /* param unused; n_bits at least 5 */
    ZCHEM_FP_FEATURE_MORGAN = 6, /* param: radius (2 = FCFP4) */
    /* Or into a Morgan, feature Morgan, atom-pair or torsion type to hash
     * stereo the way RDKit's includeChirality does. */
    ZCHEM_FP_CHIRALITY = 0x100
} zchem_fingerprint_type;

/* Bytes a fingerprint of this type and size takes: (n_bits + 7) / 8, or 21
 * for MACCS keys. 0 if n_bits is not acceptable. */
size_t zchem_fingerprint_bytes(zchem_fingerprint_type type, uint32_t n_bits);
/* Bits a fingerprint of this type and size has: n_bits, or 167 for MACCS
 * keys. 0 if n_bits is not acceptable. The bits from there to the end of
 * the last byte are padding: always 0, and not part of the fingerprint. */
uint32_t zchem_fingerprint_bits(zchem_fingerprint_type type, uint32_t n_bits);
/* Writes the fingerprint into out, zchem_fingerprint_bytes(type, n_bits)
 * bytes: bit i is bit i % 8 of byte i / 8. 0 on success. Atom-pair and
 * torsion fingerprints are folded with count simulation (four bits per
 * slot, RDKit's countSimulation) and need at least 5 bits: -1 with an
 * error message below that. */
int zchem_mol_fingerprint(zchem_mol *mol, int type, uint32_t param,
                          uint32_t n_bits, uint8_t *out);
/* Bits every molecule matching the query has in its pattern fingerprint of
 * n_bits bits: a molecule lacking one of them cannot match. 0 on success. */
int zchem_query_screen(const zchem_query *query, uint32_t n_bits, uint8_t *out);

/* The next three compare two fingerprints of len bytes each. They must have
 * the same number of bits (zchem_fingerprint_bits), which the caller checks:
 * fingerprints of 7 and 8 bits are both one byte long and still not
 * comparable. */
double zchem_tanimoto(const uint8_t *a, const uint8_t *b, size_t len);
double zchem_dice(const uint8_t *a, const uint8_t *b, size_t len);
/* 1 if every bit of sub is set in super. */
int zchem_bits_subset(const uint8_t *sub, const uint8_t *super, size_t len);

/* --- equality and file formats ------------------------------------------ */

/* 1 if both molecules have the same canonical CXSMILES (so the same enhanced
 * stereo groups), 0 if not, -1 on failure. */
int zchem_mol_equals(zchem_mol *a, zchem_mol *b);

enum {
    ZCHEM_FORMAT_MOLFILE = 0, /* MDL Molfile, V2000 or V3000 */
    ZCHEM_FORMAT_MRV = 1,     /* Marvin document (first molecule) */
    ZCHEM_FORMAT_PDB = 2,     /* atoms up to the first END or ENDMDL; CONECT bonds */
    ZCHEM_FORMAT_XYZ = 3,     /* first frame; bonds and orders from the geometry, net charge 0 */
    ZCHEM_FORMAT_MOL2 = 4     /* Tripos Mol2, first record */
};
/* Reads one molecule in the given format. */
zchem_mol *zchem_mol_from_text(const char *text, size_t len, int format);
/* NUL-terminated text. MRV and Mol2 draw a molecule without coordinates in
 * 2D; PDB and XYZ need coordinates (NULL otherwise). Hydrogens that are only
 * counts have no position and are not written to PDB or XYZ: embed first. */
char *zchem_mol_to_text(zchem_mol *mol, int format);
/* Every record of an SD file as a molecule, with its name (first line) and
 * data fields (see "names and data fields" below). Returns their number, or
 * -1 with the first bad record in the message (a record whose name or
 * fields hold a NUL is a bad record). With ZCHEM_SDF_SKIP_BAD a record that
 * cannot be read is skipped instead and counted in *skipped (may be NULL); with ZCHEM_READ_LENIENT the
 * records are read leniently. *out receives a malloc'ed array of handles as
 * zchem_mol_fragments gives. */
#define ZCHEM_SDF_SKIP_BAD 1
long zchem_mols_from_sdf(const char *text, size_t len, int flags, zchem_mol ***out, size_t *skipped);
/* The molecules as SD file records, with their names and data fields (a
 * molecule without coordinates is drawn in 2D). */
char *zchem_mols_to_sdf(zchem_mol *const *mols, size_t n);

enum {
    ZCHEM_DOC_CDXML = 0, /* ChemDraw XML */
    ZCHEM_DOC_MRV = 1    /* Marvin document */
};
/* Every molecule of a ChemDraw or Marvin document (a molecule with a name in
 * the document gets it; a name with a NUL is refused, -1). Returns their
 * number (0 for an empty CDXML document; a Marvin document without an
 * MDocument gives one empty molecule, as RDKit's reader does), or -1. *out receives a malloc'ed array of handles as for zchem_mols_from_sdf. */
long zchem_mols_from_document(const char *text, size_t len, int format, zchem_mol ***out);

/* --- names and data fields ------------------------------------------------- */

/* A molecule can carry a name and data fields, which is what the records of
 * an SD file have: zchem_mols_from_sdf and zchem_mols_from_document fill
 * them, zchem_mols_to_sdf writes them, zchem_mol_clone copies them. Other
 * functions that make a molecule do not carry them over. Texts are
 * NUL-terminated copies, so a name, field name or value with a NUL is
 * refused (-1); a name or field name cannot hold a line break, a field name
 * not '>' either (-1). An SD file cannot hold every value: blank lines of a
 * field value are lost in it, and a line of the value that would read as
 * the record delimiter ("$$$$") or as a data header ("> <NAME>") is written
 * with a space before it. */
int zchem_mol_set_name(zchem_mol *mol, const char *name, size_t len);
/* "" when there is no name. Valid until the name is set again or the molecule
 * is freed. */
const char *zchem_mol_name(const zchem_mol *mol);
/* Sets the field called key (replacing its value) or adds it after the
 * others. 0 on success. */
int zchem_mol_set_prop(zchem_mol *mol, const char *key, size_t key_len, const char *value, size_t value_len);
size_t zchem_mol_num_props(const zchem_mol *mol);
/* Name and value of field `index` (in the order the fields were added), NULL
 * when out of range. Valid until the fields change or the molecule is freed. */
const char *zchem_mol_prop_name(const zchem_mol *mol, size_t index);
const char *zchem_mol_prop_value(const zchem_mol *mol, size_t index);
void zchem_mol_clear_props(zchem_mol *mol);

/* --- fragmentation -------------------------------------------------------- */

enum {
    ZCHEM_BRICS_ALL_NODES = 1,   /* every fragment met, the molecule included (keepNonLeafNodes) */
    ZCHEM_BRICS_SINGLE_PASS = 2  /* cut one bond at a time and stop (singlePass) */
};
/* BRICS decomposition (RDKit's BRICSDecompose): canonical SMILES of the
 * fragments, sorted, one per line (no trailing newline; a molecule without
 * BRICS bonds gives itself). Cuts that would leave a fragment of fewer than
 * min_fragment_size atoms (dummies not counted) are not made; RDKit's default
 * is 1. Fragments carry the labelled dummy atoms ("[4*]") of the cut bonds. */
char *zchem_mol_brics(const zchem_mol *mol, int flags, uint32_t min_fragment_size);
#define ZCHEM_RECAP_ALL_CHILDREN 1 /* every fragment below the molecule, not only the leaves */
/* RECAP decomposition (RDKit's Recap): SMILES of the leaves (or, with
 * ZCHEM_RECAP_ALL_CHILDREN, of all fragments), sorted, one per line; empty
 * when the molecule cannot be cut. min_fragment_size 0 gives RECAP's own
 * rule about small carbon fragments. */
char *zchem_mol_recap(const zchem_mol *mol, int flags, uint32_t min_fragment_size);

/* --- filter catalogs ------------------------------------------------------ */

/* RDKit's FilterCatalog sets, or-ed into the sets argument. */
enum {
    ZCHEM_FILTER_PAINS_A = 1 << 0,
    ZCHEM_FILTER_PAINS_B = 1 << 1,
    ZCHEM_FILTER_PAINS_C = 1 << 2,
    ZCHEM_FILTER_BRENK = 1 << 3,
    ZCHEM_FILTER_NIH = 1 << 4,
    ZCHEM_FILTER_ZINC = 1 << 5,
    ZCHEM_FILTER_CHEMBL_GLAXO = 1 << 6,
    ZCHEM_FILTER_CHEMBL_DUNDEE = 1 << 7,
    ZCHEM_FILTER_CHEMBL_BMS = 1 << 8,
    ZCHEM_FILTER_CHEMBL_SURECHEMBL = 1 << 9,
    ZCHEM_FILTER_CHEMBL_MLSMR = 1 << 10,
    ZCHEM_FILTER_CHEMBL_INPHARMATICA = 1 << 11,
    ZCHEM_FILTER_CHEMBL_LINT = 1 << 12,
    ZCHEM_FILTER_PAINS = 0x7,
    ZCHEM_FILTER_CHEMBL = 0x1fc0,
    ZCHEM_FILTER_ALL = 0x1fff
};
/* The entries of the chosen sets that match the molecule, one per line as
 * "SET<TAB>entry name" (RDKit's names, e.g. "PAINS_A\tene_five_het_A(201)"),
 * in the order of the sets and of their tables; empty when none matches. */
char *zchem_mol_filter_matches(zchem_mol *mol, int sets);

/* --- InChI -------------------------------------------------------------------- */

/* InChI needs a build with the IUPAC library (zig build -Dinchi=PATH); the
 * functions of this section return NULL (-1) with the message "zchem was
 * built without InChI" otherwise. */
/* 1 when this build has InChI, else 0. */
int zchem_inchi_available(void);
/* The library's version, e.g. "1.07.5". */
char *zchem_inchi_library_version(void);
/* InChI of the molecule. options (may be NULL) are the library's options
 * separated by blanks ("-FixedH -RecMet"); none gives the standard InChI. */
char *zchem_mol_to_inchi(const zchem_mol *mol, const char *options);
/* InChIKey of the molecule (27 characters). */
char *zchem_mol_to_inchikey(const zchem_mol *mol, const char *options);
/* InChIKey of an InChI string. */
char *zchem_inchi_to_key(const char *inchi, size_t len);
/* The molecule an InChI string describes, as RDKit's InchiToMol builds it. */
zchem_mol *zchem_mol_from_inchi(const char *inchi, size_t len);

/* --- molecular hashes --------------------------------------------------------- */

/* RDKit's rdMolHash.HashFunction. */
typedef enum zchem_molhash_function {
    ZCHEM_MOLHASH_ANONYMOUS_GRAPH = 0,
    ZCHEM_MOLHASH_ELEMENT_GRAPH = 1,
    ZCHEM_MOLHASH_CANONICAL_SMILES = 2,
    ZCHEM_MOLHASH_MURCKO_SCAFFOLD = 3,
    ZCHEM_MOLHASH_EXTENDED_MURCKO = 4,
    ZCHEM_MOLHASH_MOL_FORMULA = 5,
    ZCHEM_MOLHASH_ATOM_BOND_COUNTS = 6,
    ZCHEM_MOLHASH_DEGREE_VECTOR = 7,
    ZCHEM_MOLHASH_MESOMER = 8,
    ZCHEM_MOLHASH_HET_ATOM_TAUTOMER = 9,
    ZCHEM_MOLHASH_HET_ATOM_PROTOMER = 10,
    ZCHEM_MOLHASH_REDOX_PAIR = 11,
    ZCHEM_MOLHASH_REGIOISOMER = 12,
    ZCHEM_MOLHASH_NET_CHARGE = 13,
    ZCHEM_MOLHASH_SMALL_WORLD_INDEX_BR = 14,
    ZCHEM_MOLHASH_SMALL_WORLD_INDEX_BRL = 15,
    ZCHEM_MOLHASH_ARTHOR_SUBSTRUCTURE_ORDER = 16,
    ZCHEM_MOLHASH_HET_ATOM_TAUTOMER_V2 = 17,
    ZCHEM_MOLHASH_HET_ATOM_PROTOMER_V2 = 18
} zchem_molhash_function;
/* The hash as a string, as RDKit's MolHash writes it. With
 * ZCHEM_MOLHASH_CX_STEREO_GROUPS the functions that write a SMILES append the
 * enhanced stereo groups. */
#define ZCHEM_MOLHASH_CX_STEREO_GROUPS 1
char *zchem_mol_molhash(const zchem_mol *mol, int function, int flags);

/* RDKit's RegistrationHash. */
enum {
    ZCHEM_REGHASH_ALL_LAYERS = 0,
    ZCHEM_REGHASH_STEREO_INSENSITIVE_LAYERS = 1,
    ZCHEM_REGHASH_TAUTOMER_INSENSITIVE_LAYERS = 2
};
/* ... with the second version of the tautomer hash (HetAtomTautomerv2). */
#define ZCHEM_REGHASH_TAUTOMER_V2 1
/* The SHA1 of the layers of a scheme, 40 hexadecimal digits. escape (may be
 * NULL) is free text for the escape layer; no line breaks. */
char *zchem_mol_reghash(const zchem_mol *mol, int scheme, int flags, const char *escape);
/* The layers, one per line as "name<TAB>text" in the order canonical_smiles,
 * escape, formula, no_stereo_smiles, no_stereo_tautomer_hash, sgroup_data,
 * tautomer_hash. */
char *zchem_mol_reghash_layers(const zchem_mol *mol, int flags, const char *escape);

/* --- stereoisomers, protonation states, resonance --------------------------------- */

enum {
    ZCHEM_STEREO_ALL_ELEMENTS = 1, /* enumerate marked centres too (onlyUnassigned off) */
    ZCHEM_STEREO_NOT_UNIQUE = 2    /* keep isomers with the same SMILES */
};
/* The stereoisomers (RDKit's EnumerateStereoisomers) sorted by canonical
 * SMILES: their number, or -1. *out receives a malloc'ed array of handles as
 * for zchem_mol_fragments. max_isomers 0 is no limit; more than 62 stereo
 * elements need one. A molecule without stereo elements gives a copy. */
long zchem_mol_stereoisomers(const zchem_mol *mol, int flags, uint32_t max_isomers, zchem_mol ***out);
/* 2 to the number of stereo elements (GetStereoisomerCount), UINT64_MAX
 * from 64 elements on (saturated). 0 on success. */
int zchem_mol_stereoisomer_count(const zchem_mol *mol, int flags, uint64_t *out);

enum {
    ZCHEM_PROTONATION_TRUNCATED = 1, /* more states than max_variants: the most probable were kept */
    ZCHEM_PROTONATION_FALLBACK = 2   /* the molecule could not be neutralized: returned as it was */
};
/* Protonation states between two pH values (Dimorphite-DL 2.1.0): canonical
 * SMILES, one per line. Defaults of Dimorphite: 6.4, 8.4, precision 1.0
 * (standard deviations around each pKa), 128 variants. *status (may be
 * NULL) receives ZCHEM_PROTONATION_* bits. */
char *zchem_mol_protonation_states(const zchem_mol *mol, double min_ph, double max_ph, double precision,
                                   uint32_t max_variants, int *status);

enum {
    ZCHEM_RESONANCE_INCOMPLETE_OCTETS = 1,
    ZCHEM_RESONANCE_CHARGE_SEPARATION = 2,
    ZCHEM_RESONANCE_UNCONSTRAINED_CATIONS = 4,
    ZCHEM_RESONANCE_UNCONSTRAINED_ANIONS = 8
};
/* Resonance structures (RDKit's ResonanceMolSupplier), most important first:
 * their number, or -1; *out as for zchem_mol_fragments. max_structs 0 is
 * RDKit's 1000. */
long zchem_mol_resonance_structures(zchem_mol *mol, int flags, uint32_t max_structs, zchem_mol ***out);
/* The same with a limit on the search: max_steps (0: the default, 2^24)
 * ends it early; *truncated (may be NULL) receives 1 when it did, in which
 * case structures may be missing. RDKit has no such limit and can run for
 * hours on large conjugated systems. */
long zchem_mol_resonance_structures_limited(zchem_mol *mol, int flags, uint32_t max_structs, uint64_t max_steps,
                                            int *truncated, zchem_mol ***out);

/* --- SELFIES and DeepSMILES --------------------------------------------------------- */

/* SELFIES (selfies 2.2.0) of the molecule, and the molecule of a SELFIES
 * string. */
char *zchem_mol_to_selfies(zchem_mol *mol);
zchem_mol *zchem_mol_from_selfies(const char *selfies, size_t len);
enum {
    ZCHEM_DEEPSMILES_NO_RINGS = 1,    /* keep ring closure digits */
    ZCHEM_DEEPSMILES_NO_BRANCHES = 2  /* keep branch parentheses */
};
/* DeepSMILES of a SMILES string and back (text level: the SMILES is not
 * read as a molecule; write it with zchem_mol_to_smiles first). */
char *zchem_smiles_to_deepsmiles(const char *smiles, size_t len, int flags);
char *zchem_deepsmiles_to_smiles(const char *deepsmiles, size_t len, int flags);

/* --- R groups and matched molecular pairs ------------------------------------------- */

enum {
    ZCHEM_RGD_CORE_SMARTS = 1,         /* the core is SMARTS, else SMILES */
    ZCHEM_RGD_ONLY_MATCH_AT_RGROUPS = 2, /* only attachment points written in the core may have substituents */
    ZCHEM_RGD_KEEP_HYDROGEN_RGROUPS = 4  /* keep R groups that are hydrogen in every molecule */
};
/* R-group decomposition around a core (RDKit's RGroupDecomposition, greedy).
 * The core's attachment points are dummy atoms, "[*:1]" (an atom map is the
 * label). *table receives a malloc'ed string: a header "index<TAB>Core<TAB>R1
 * <TAB>R2..." and a line per matched molecule with its index in mols, the core
 * as found in it and its R groups as SMILES ("" for none). Returns the number
 * of molecules the core does not match, whose indices are in *unmatched
 * (malloc'ed; NULL when there are none), or -1. */
long zchem_rgroup_decompose(const char *core, size_t core_len, int flags, zchem_mol *const *mols,
                            size_t n, char **table, uint32_t **unmatched);
/* Matched molecular pair fragmentation (RDKit's rdMMPA.FragmentMol): one
 * line per fragmentation, "core<TAB>side chains" (the core empty for a single
 * cut), attachment points as [*:n]. RDKit's defaults: 1, 3, 20. pattern (may
 * be NULL) is a SMARTS for two atoms and the bond between them. */
char *zchem_mol_mmpa(zchem_mol *mol, uint32_t min_cuts, uint32_t max_cuts, uint32_t max_cut_bonds,
                     const char *pattern);

/* --- picking and clustering ------------------------------------------------ */

/* Fingerprints for the next two functions are n of them stored one after the
 * other, each bytes long (as zchem_mol_fingerprint writes them) and all of
 * the same number of bits; the distance is 1 - Tanimoto. */
/* MaxMin picking (RDKit's MaxMinPicker): n_pick indices into out, the first
 * from a Mersenne Twister seeded with seed, each next the one farthest from
 * the picks so far. Returns n_pick (0 for an n_pick of 0), or -1. */
long zchem_max_min_pick(const uint8_t *fps, size_t n, size_t bytes, size_t n_pick, uint32_t seed, uint32_t *out);
/* Butina clustering (RDKit's Butina.ClusterData): items within cutoff
 * (distance <= cutoff) are neighbours. cluster_of receives, for each of the
 * n items, the number of its cluster; centroids (may be NULL, room for n
 * entries) the first item of each cluster. Returns the number of clusters,
 * or -1. Clusters are numbered in RDKit's order. */
#define ZCHEM_BUTINA_REORDERING 1
long zchem_butina_cluster(const uint8_t *fps, size_t n, size_t bytes, double cutoff, int flags,
                          uint32_t *cluster_of, uint32_t *centroids);

/* --- MMFF and superposition ------------------------------------------------ */

enum { ZCHEM_MMFF94 = 0, ZCHEM_MMFF94S = 1 };
/* MMFF energy in kcal/mol of a molecule with explicit hydrogens and 3D
 * coordinates. 0 on success; -1 when the molecule has no coordinates or
 * MMFF has no parameters for it. */
int zchem_mol_mmff_energy(zchem_mol *mol, int variant, double *out);
/* As zchem_mol_uff_optimize with MMFF: 0 converged, 1 out of steps, -1
 * error or failed minimization. */
int zchem_mol_mmff_optimize(zchem_mol *mol, int variant, uint32_t max_iterations, double *energy);

#define ZCHEM_RMS_HEAVY_ATOMS 1 /* match without hydrogens */
/* Moves probe onto ref over the best mapping of the probe's atoms (the probe
 * must be a substructure of ref, every symmetry-equivalent mapping is tried:
 * RDKit's GetBestRMS); *rms (may be NULL) receives the RMSD in Angstrom.
 * 0 on success. Both need coordinates. */
int zchem_mol_align(zchem_mol *probe, const zchem_mol *ref, int flags, double *rms);
/* The RMSD of zchem_mol_align without moving the probe. */
int zchem_mol_best_rms(const zchem_mol *probe, const zchem_mol *ref, int flags, double *rms);

/* --- 3D descriptors, surfaces, shape and conformer comparison -------------- */

/* The functions of this section read the molecule's coordinates and fail
 * (-1) without them. Embedded molecules have their hydrogens as atoms, which
 * is what RDKit's 3D descriptors expect. */

/* RDKit's Descriptors3D: PMI1-3, NPR1-2, RadiusOfGyration,
 * InertialShapeFactor, Eccentricity, Asphericity, SpherocityIndex, PBF.
 * out has room for zchem_descriptors3d_count() values, in the order of
 * zchem_descriptors3d_name (NULL past the end). */
size_t zchem_descriptors3d_count(void);
const char *zchem_descriptors3d_name(size_t index);
#define ZCHEM_DESC3D_NO_MASSES 1 /* every atom weighs 1 (useAtomicMasses off) */
int zchem_mol_descriptors3d(const zchem_mol *mol, int flags, double *out);

/* RDKit's descriptor vectors, with its default parameters. AUTOCORR2D
 * needs no coordinates. */
enum {
    ZCHEM_VECTOR_AUTOCORR2D = 0, /* 192 values */
    ZCHEM_VECTOR_AUTOCORR3D = 1, /* 80 */
    ZCHEM_VECTOR_RDF = 2,        /* 210 */
    ZCHEM_VECTOR_MORSE = 3,      /* 224 */
    ZCHEM_VECTOR_WHIM = 4,       /* 114 */
    ZCHEM_VECTOR_GETAWAY = 5     /* 273 */
};
/* The number of values of a vector, 0 for an unknown kind. */
size_t zchem_descriptor_vector_size(int kind);
/* out has room for zchem_descriptor_vector_size(kind) values. 0 on success. */
int zchem_mol_descriptor_vector(const zchem_mol *mol, int kind, double *out);
/* RDKit's Coulomb matrix (CalcCoulombMat): returns the number of atoms n and
 * puts n * n values, row by row, in *out (malloc'ed; NULL for a molecule
 * without atoms), or returns -1. */
long zchem_mol_coulomb_matrix(const zchem_mol *mol, double **out);

/* Shrake-Rupley solvent accessible surface area with RDKit's van der Waals
 * radii (rdFreeSASA): out receives the total, the polar and the apolar area
 * in square Angstrom, per_atom (may be NULL, room for one value per atom)
 * the area of each atom. A negative probe_radius and an n_points of 0 take
 * the defaults, 1.4 and 100. */
int zchem_mol_sasa(const zchem_mol *mol, double probe_radius, uint32_t n_points, double out[3], double *per_atom);
/* RDKit's DoubleCubicLatticeVolume: surface area, volume, van der Waals
 * volume, compactness, packing density, polar surface area, polar volume.
 * A negative probe_radius takes 1.4. */
int zchem_mol_dclv(const zchem_mol *mol, double probe_radius, double out[7]);

/* USR (GetUSR, 12 values) and USRCAT (GetUSRCAT with RDKit's atom classes,
 * 60 values). At least three atoms. */
int zchem_mol_usr(const zchem_mol *mol, double out[12]);
int zchem_mol_usrcat(zchem_mol *mol, double out[60]);
/* GetUSRScore of two descriptors of n values each (a multiple of 12): 1 for
 * equal descriptors, towards 0 for different ones. weights (may be NULL) has
 * n / 12 entries, one per block. */
int zchem_usr_score(const double *a, const double *b, size_t n, const double *weights, double *out);

enum {
    ZCHEM_SHAPE_TANIMOTO = 0,         /* ShapeTanimotoDist: 0 for the same shape */
    ZCHEM_SHAPE_TVERSKY = 1,          /* ShapeTverskyIndex with alpha and beta: 1 for the same shape */
    ZCHEM_SHAPE_PROTRUDE = 2,         /* ShapeProtrudeDist */
    ZCHEM_SHAPE_ORIENTED_TANIMOTO = 3 /* Tanimoto distance with each molecule on its principal axes */
};
enum {
    ZCHEM_SHAPE_WITH_HS = 1,       /* hydrogens count (ignoreHs off) */
    ZCHEM_SHAPE_NO_REORDERING = 2, /* protrude: do not put the smaller molecule first */
    ZCHEM_SHAPE_TRY_FLIPS = 4      /* oriented: best of the half turns about the axes */
};
/* A shape measure of two molecules as they are placed (the oriented one
 * places copies itself). alpha and beta are read for Tversky only. */
int zchem_shape_distance(const zchem_mol *a, const zchem_mol *b, int measure, int flags, double alpha, double beta,
                         double *out);

enum {
    ZCHEM_TFD_MAX_DEV_SPEC = 1,  /* normalize each torsion by its own largest deviation */
    ZCHEM_TFD_NO_WEIGHTS = 2,    /* all torsions weigh the same */
    ZCHEM_TFD_KEEP_COLINEAR = 4  /* torsions next to triple bonds too */
};
/* Torsion fingerprint deviation between two sets of coordinates of the same
 * molecule (TorsionFingerprints.GetTFDBetweenMolecules); the atoms may be in
 * different orders. */
int zchem_mol_tfd(zchem_mol *a, zchem_mol *b, int flags, double *out);

enum {
    ZCHEM_O3A_CRIPPEN = 1,    /* Crippen contributions (GetCrippenO3A) instead of MMFF94 */
    ZCHEM_O3A_REFLECT = 2,    /* the probe's mirror image is allowed */
    ZCHEM_O3A_LOCAL_ONLY = 4, /* refine the superposition the molecules have */
    ZCHEM_O3A_NO_MOVE = 8     /* compute only: the probe stays where it is */
};
/* Open3DAlign (rdMolAlign.GetO3A and Align): moves probe onto ref, two
 * molecules that need not be related. *score (may be NULL) receives the O3A
 * score, *rmsd (may be NULL) the RMSD of the matched atoms. Both need 3D
 * coordinates and their hydrogens as atoms. */
int zchem_mol_o3a(zchem_mol *probe, zchem_mol *ref, int flags, double *score, double *rmsd);

/* --- RASCAL, Fraggle, scaffold trees and networks --------------------------- */

enum {
    ZCHEM_RASCAL_RING_MATCHES_RING_ONLY = 1,
    ZCHEM_RASCAL_COMPLETE_SMALLEST_RINGS = 2,
    ZCHEM_RASCAL_EXACT_CONNECTIONS = 4,     /* atoms match atoms of the same degree */
    ZCHEM_RASCAL_SINGLE_LARGEST_FRAG = 8,
    ZCHEM_RASCAL_IGNORE_BOND_ORDERS = 16,
    ZCHEM_RASCAL_PARTIAL_AROMATIC_RINGS = 32, /* completeAromaticRings off */
    ZCHEM_RASCAL_MATCH_AROMATICITY = 64,    /* aromatic and aliphatic atoms differ */
    ZCHEM_RASCAL_CANONICAL_ORDER = 128      /* the result does not depend on the atom order */
};
/* RASCAL's maximum common edge substructure of two molecules (RDKit's
 * rdRascalMCES.FindMCES): the SMARTS of the best one (fragments separated by
 * dots), "" when the molecules are less similar than threshold (RDKit's
 * default 0.7) or share nothing. out (may be NULL) receives the Johnson
 * similarity, the number of bonds and the number of atoms of the MCES;
 * *timed_out (may be NULL) whether max_steps (0: no limit) ended the search
 * early. NULL on error. */
char *zchem_rascal_mces(zchem_mol *a, zchem_mol *b, int flags, double threshold, uint64_t max_steps, double out[3],
                        int *timed_out);
/* Fraggle similarity of mol to query (RDKit's GetFraggleSimilarity).
 * *fragment (may be NULL) receives the part of the query that gave it, a
 * malloc'ed SMILES, or NULL when the similarity is 0. A negative
 * tversky_threshold takes RDKit's 0.8. 0 on success. */
int zchem_fraggle_similarity(zchem_mol *query, zchem_mol *mol, double tversky_threshold, double *similarity,
                             char **fragment);

#define ZCHEM_SCAFFOLD_TREE_RULE7 1 /* apply the paper's rule 7 (ScaffoldGraph leaves it out) */
/* The scaffold tree of a molecule (Schuffenhauer's rules as ScaffoldGraph
 * applies them): a line per level, "SMILES<TAB>rings<TAB>rule", from the
 * Murcko scaffold (without stereo) down to a single ring; the rule is the
 * one that chose the level, by ScaffoldGraph's name ("original rule 03";
 * "none" for the first). "" for a molecule without rings. */
char *zchem_mol_scaffold_tree(zchem_mol *mol, int flags);

enum {
    ZCHEM_NETWORK_NO_GENERIC = 1,             /* includeGenericScaffolds off */
    ZCHEM_NETWORK_GENERIC_BONDS = 2,          /* includeGenericBondScaffolds on */
    ZCHEM_NETWORK_NO_WITHOUT_ATTACHMENTS = 4, /* includeScaffoldsWithoutAttachments off */
    ZCHEM_NETWORK_NO_WITH_ATTACHMENTS = 8,    /* includeScaffoldsWithAttachments off */
    ZCHEM_NETWORK_KEEP_ALL_FRAGMENTS = 16,    /* keepOnlyFirstFragment off */
    ZCHEM_NETWORK_NO_PRUNING = 32,            /* pruneBeforeFragmenting off */
    ZCHEM_NETWORK_KEEP_ISOTOPES = 64,         /* flattenIsotopes off */
    ZCHEM_NETWORK_KEEP_CHIRALITY = 128,       /* flattenChirality off */
    ZCHEM_NETWORK_KEEP_ALL_COMPONENTS = 256,  /* flattenKeepLargest off */
    ZCHEM_NETWORK_BRICS = 512                 /* the BRICS bond breakers (getBRICSNetworkParams) */
};
/* The scaffold network of n molecules (RDKit's CreateScaffoldNetwork).
 * *nodes receives a line per node, "SMILES<TAB>count<TAB>molecules" (how
 * often the scaffold was reached and from how many molecules), *edges a line
 * per edge, "from<TAB>to<TAB>type" with 0-based node numbers and RDKit's
 * edge types (Fragment, Generic, GenericBond, RemoveAttachment,
 * Initialize). Both are malloc'ed. Returns the number of nodes, or -1. */
long zchem_scaffold_network(zchem_mol *const *mols, size_t n, int flags, char **nodes, char **edges);

/* --- joining, enumeration and abbreviations --------------------------------- */

enum {
    ZCHEM_MOLZIP_ATOM_MAP = 0,          /* [*:1] */
    ZCHEM_MOLZIP_ISOTOPE = 1,           /* [1*] */
    ZCHEM_MOLZIP_FRAGMENT_ON_BONDS = 2  /* the labels FragmentOnBonds writes */
};
/* Joins molecules at dummy atoms with the same label (RDKit's molzip): the
 * two dummies go and their neighbours are bonded. The n molecules together
 * are the input, so one molecule with several fragments works as well. A
 * label without a partner stays. */
zchem_mol *zchem_molzip(zchem_mol *const *mols, size_t n, int label);

enum { ZCHEM_ENUMERATE_MOLBLOCK = 0, ZCHEM_ENUMERATE_CXSMILES = 1 };
/* The molecules a query structure with position variation, link nodes or
 * repeat units stands for (RDKit's MolEnumerator.Enumerate), from a Molfile
 * or a SMILES with a CXSMILES block ("*C1CCCCC1.CO |m:0:7.8|").
 * max_per_operation 0 is RDKit's 1000. Returns their number with a
 * malloc'ed array of handles in *out as for zchem_mol_fragments, or -1.
 * A structure without such features gives none (0), as RDKit's empty
 * bundle. */
long zchem_enumerate(const char *text, size_t len, int format, uint32_t max_per_operation, zchem_mol ***out);

#define ZCHEM_ABBREVIATE_LINKERS 1 /* RDKit's default linkers (PEG3, Hept, ...) instead of the groups */
/* Replaces groups by labelled dummy atoms in place (RDKit's
 * CondenseMolAbbreviations with its default abbreviations: CF3, Boc, ...);
 * SMILES written with ZCHEM_SMILES_CX carries the labels. A group is
 * replaced only while the replaced atoms stay at or below max_coverage of
 * the molecule's atoms (negative: RDKit's 0.4). 0 on success. */
int zchem_mol_abbreviate(zchem_mol *mol, int flags, double max_coverage);

/* --- reaction templates ------------------------------------------------------ */

/* The retro template of an atom-mapped reaction SMILES (rdchiral's
 * extract_from_reaction), "products>>reactants". NULL when the reaction
 * gives no template; zchem_last_error says why. */
char *zchem_reaction_template(const char *reaction_smiles, size_t len);
/* Applies a retro template to a molecule given as SMILES (rdchiral's
 * rdchiralRunText): the precursor sets as SMILES, one per line; "" when the
 * template does not apply. NULL on error. */
char *zchem_retro_run(const char *template_smarts, size_t template_len, const char *smiles, size_t smiles_len);

/* --- dataset tools: featurization and splits -------------------------------- */

/* A featurizer turns a molecule into a row of numbers described by a spec
 * string: blocks separated by ';', each "name" or "name:param,param", side
 * by side in the order given, e.g. "morgan:radius=2,size=1024,counts;maccs".
 * Blocks: morgan (radius, size, counts, features, chirality), rdkitfp
 * (size), pattern (size), atompair and torsion (size, counts, chirality),
 * maccs, mqn, erg, rdkit217 (RDKit's 217 descriptors), desc, mordred. See
 * docs/dataset-tools.md. One featurizer serves any number of molecules and
 * threads. */
typedef struct zchem_featurizer zchem_featurizer;
zchem_featurizer *zchem_featurizer_new(const char *spec, size_t len);
void zchem_featurizer_free(zchem_featurizer *featurizer);
/* The length of a row. */
size_t zchem_featurizer_columns(const zchem_featurizer *featurizer);
/* 1 when every column is 0 or 1 (the spec has bit fingerprints only). */
int zchem_featurizer_all_bits(const zchem_featurizer *featurizer);
/* The column names, one per line (malloc'ed). */
char *zchem_featurizer_column_names(const zchem_featurizer *featurizer);
/* Fills row, zchem_featurizer_columns values; a descriptor that cannot be
 * computed is NaN. 0 on success. */
int zchem_featurizer_compute(const zchem_featurizer *featurizer, zchem_mol *mol, double *row);

enum {
    ZCHEM_SPLIT_RANDOM = 0,            /* by a hash of the seed and the canonical SMILES */
    ZCHEM_SPLIT_SCAFFOLD = 1,          /* Murcko scaffolds, largest first (DeepChem's ScaffoldSplitter) */
    ZCHEM_SPLIT_SCAFFOLD_BALANCED = 2, /* Chemprop's balanced scaffold split, seeded */
    ZCHEM_SPLIT_GROUPS = 3,            /* as SCAFFOLD with the groups given (clusters, ...) */
    ZCHEM_SPLIT_STRATIFIED = 4,        /* each class of groups divided by the fractions */
    ZCHEM_SPLIT_TIME = 5               /* ordered by values, the smallest to the training set */
};
#define ZCHEM_SPLIT_GENERIC_SCAFFOLD 1 /* scaffold methods: group by the generic scaffold */
/* Splits n molecules: out[i] receives 0 (training), 1 (validation) or 2
 * (test), or with folds >= 2 the fold number (k-fold; not for TIME).
 * fractions (NULL: 0.8, 0.1, 0.1) has n_fractions (2 or 3) entries that add
 * up to 1. groups (one label per molecule, any numbers) is read by GROUPS
 * and STRATIFIED, values by TIME; they may be NULL otherwise. Molecules are
 * identified by their canonical SMILES, so the result does not depend on
 * the order of the atoms, and for RANDOM, SCAFFOLD and GROUPS not on the
 * order of the molecules. 0 on success. */
int zchem_split(zchem_mol *const *mols, size_t n, int method, int flags, const double *fractions, size_t n_fractions,
                uint64_t seed, uint32_t folds, const uint32_t *groups, const double *values, uint8_t *out);

/* --- substructure library and RASCAL clustering ------------------------------ */

/* A substructure library (RDKit's SubstructLibrary): molecules stored with
 * their pattern fingerprints, so that a search confirms only the molecules
 * the fingerprint lets through. A library may be searched from several
 * threads at once, but not while molecules are added. */
typedef struct zchem_sublib zchem_sublib;
#define ZCHEM_SUBLIB_SMILES 1 /* store canonical SMILES instead of zchem's binary form */
zchem_sublib *zchem_sublib_new(int flags);
void zchem_sublib_free(zchem_sublib *lib);
size_t zchem_sublib_size(const zchem_sublib *lib);
/* Adds a molecule with a label (may be NULL): its index, or -1. */
long zchem_sublib_add(zchem_sublib *lib, zchem_mol *mol, const char *label);
/* A new molecule equal to the one stored, and its label ("" without one;
 * malloc'ed). NULL for an index out of range. */
zchem_mol *zchem_sublib_mol(const zchem_sublib *lib, size_t index);
char *zchem_sublib_label(const zchem_sublib *lib, size_t index);
/* The molecules that contain the query: their number, with the indices in
 * ascending order in *out (malloc'ed; NULL when there are none), or -1.
 * max_results 0 is no limit, otherwise the first max_results. flags are
 * ZCHEM_MATCH_*. The search runs on the calling thread. */
long zchem_sublib_matches(const zchem_sublib *lib, const zchem_query *query, int flags, size_t max_results,
                          uint32_t **out);
/* The library as bytes (malloc'ed, *len long), the format of the files of
 * `zchem sublib`, and a library from such bytes. */
uint8_t *zchem_sublib_to_bytes(const zchem_sublib *lib, size_t *len);
zchem_sublib *zchem_sublib_from_bytes(const uint8_t *bytes, size_t len);

#define ZCHEM_RASCAL_CLUSTER_BUTINA 1 /* RascalButinaCluster: clusters that do not overlap */
/* Clusters molecules by the similarity of their RASCAL MCES (RDKit's
 * RascalCluster): one line per cluster, largest first, the 0-based indices
 * of its molecules separated by spaces. The fuzzy clusters may overlap, and
 * their last line holds the molecules without a neighbour (an empty line
 * when every molecule has one). A negative similarity_cutoff takes RDKit's
 * 0.7. Every pair of molecules is compared: meant for hundreds of
 * molecules, not thousands. */
char *zchem_rascal_cluster(zchem_mol *const *mols, size_t n, int flags, double similarity_cutoff);

/* --- conformer sets ---------------------------------------------------------- */

/* Several conformers of a molecule (RDKit's EmbedMultipleConfs followed by
 * UFF): each a new molecule as zchem_mol_embed returns one, lowest energy
 * first. Conformer k comes from the random numbers of round k, so asking for
 * more does not change the first ones. prune_rms > 0 drops a conformer whose
 * heavy-atom RMSD to one already kept is below it (pruneRmsThresh).
 * *energies (may be NULL) receives a malloc'ed array with the UFF energy of
 * each, NaN where a conformer was not optimized. flags: ZCHEM_EMBED_*.
 * Returns the number of conformers with the handles in *out as for
 * zchem_mol_fragments, or -1 when not one was found. */
long zchem_mol_embed_multiple(const zchem_mol *mol, uint64_t seed, uint32_t conformers, double prune_rms, int flags,
                              zchem_mol ***out, double **energies);
enum {
    ZCHEM_CONFORMER_RMS_ALL_ATOMS = 1,  /* hydrogens count */
    ZCHEM_CONFORMER_RMS_NO_SYMMETRY = 2 /* atom i against atom i only */
};
/* The matrices below take n conformers of one molecule: molecules with the
 * same atoms in the same order (as zchem_mol_embed_multiple returns), and
 * write n * (n - 1) / 2 values in the order (1,0), (2,0), (2,1), (3,0), ...,
 * the layout of RDKit's GetConformerRMSMatrix. 0 on success. */
/* The best RMSD after superposition, over the symmetries of the molecule. */
int zchem_conformer_rmsd_matrix(zchem_mol *const *conformers, size_t n, int flags, double *out);
/* The torsion fingerprint deviation; flags are ZCHEM_TFD_*. */
int zchem_conformer_tfd_matrix(zchem_mol *const *conformers, size_t n, int flags, double *out);
/* Butina clustering of n items from distances in that layout (items within
 * cutoff are neighbours); cluster_of, centroids, the flag and the result as
 * for zchem_butina_cluster. */
long zchem_cluster_distances(const double *distances, size_t n, double cutoff, int flags, uint32_t *cluster_of,
                             uint32_t *centroids);

/* --- chemical features, pharmacophores and feature maps ---------------------- */

/* The chemical features of a molecule by RDKit's BaseFeatures.fdef
 * (GetFeaturesForMol): one line per feature,
 * "family<TAB>type<TAB>atoms<TAB>x<TAB>y<TAB>z", the atoms separated by
 * commas, the position empty for a molecule without coordinates. family
 * (may be NULL) keeps the features of one family (Donor, Acceptor,
 * Aromatic, Hydrophobe, LumpedHydrophobe, PosIonizable, NegIonizable,
 * ZnBinder). */
char *zchem_mol_features(zchem_mol *mol, const char *family);
#define ZCHEM_PHARMACOPHORE_NO_3D 1 /* ignore the distances: the molecule needs no coordinates */
/* The ways a pharmacophore fits a molecule's features (RDKit's
 * EmbedLib.GetAllPharmacophoreMatches on the molecule's own coordinates).
 * families lists the family of each pharmacophore feature, separated by
 * commas ("Donor,Acceptor,Aromatic"). bounds (may be NULL) holds n_bounds
 * groups of four numbers: two feature numbers (0-based) and the lowest and
 * highest distance between them in Angstrom; pairs not listed are free. One
 * line per match: for each pharmacophore feature in order "Family@atoms",
 * separated by spaces; "" when there is none. No two features of a match
 * share an atom. limit 0 is no limit. NULL on error. */
char *zchem_mol_pharmacophore_matches(zchem_mol *mol, const char *families, const double *bounds, size_t n_bounds,
                                      int flags, size_t limit);
enum { ZCHEM_FEATMAP_ALL = 0, ZCHEM_FEATMAP_CLOSEST = 1, ZCHEM_FEATMAP_BEST = 2 };
/* The feature map score of probe against a map made of the features of ref
 * (RDKit's FeatMaps with its default parameters: a Gaussian of width 1 cut
 * off at 2.5 Angstrom, weight 1): how well the probe's features, as the
 * molecule is placed, lie on features of the same family. mode says which
 * map features a probe feature is scored against. 0 on success. */
int zchem_featmap_score(zchem_mol *ref, zchem_mol *probe, int mode, double *out);

#ifdef __cplusplus
}
#endif

#endif /* ZCHEM_H */
