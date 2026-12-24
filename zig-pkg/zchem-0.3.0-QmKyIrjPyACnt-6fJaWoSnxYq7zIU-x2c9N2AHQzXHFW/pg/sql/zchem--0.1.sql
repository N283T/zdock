-- zchem: molecule, pattern and fingerprint types for PostgreSQL.

\echo Use "CREATE EXTENSION zchem" to load this file. \quit

CREATE FUNCTION zchem_version() RETURNS text
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

-- ---------------------------------------------------------------------------
-- mol: a molecule. Written and read as SMILES; stored in zchem's binary form
-- after perception, so nothing is parsed again when a row is used.

CREATE TYPE mol;

CREATE FUNCTION mol_in(cstring) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION mol_out(mol) RETURNS cstring
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION mol_recv(internal) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION mol_send(mol) RETURNS bytea
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE TYPE mol (
    INPUT = mol_in,
    OUTPUT = mol_out,
    RECEIVE = mol_recv,
    SEND = mol_send,
    INTERNALLENGTH = VARIABLE,
    STORAGE = extended
);

-- qmol: a substructure pattern, written as SMARTS.

CREATE TYPE qmol;

CREATE FUNCTION qmol_in(cstring) RETURNS qmol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION qmol_out(qmol) RETURNS cstring
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION qmol_recv(internal) RETURNS qmol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION qmol_send(qmol) RETURNS bytea
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE TYPE qmol (
    INPUT = qmol_in,
    OUTPUT = qmol_out,
    RECEIVE = qmol_recv,
    SEND = qmol_send,
    INTERNALLENGTH = VARIABLE,
    STORAGE = extended
);

-- bfp: a bit-vector fingerprint, written as hexadecimal (two digits per
-- byte, bit 0 the lowest bit of the first byte: the FPS convention).

CREATE TYPE bfp;

CREATE FUNCTION bfp_in(cstring) RETURNS bfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION bfp_out(bfp) RETURNS cstring
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION bfp_recv(internal) RETURNS bfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION bfp_send(bfp) RETURNS bytea
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE TYPE bfp (
    INPUT = bfp_in,
    OUTPUT = bfp_out,
    RECEIVE = bfp_recv,
    SEND = bfp_send,
    INTERNALLENGTH = VARIABLE,
    STORAGE = extended
);

-- Fingerprints compare as their bytes.
CREATE FUNCTION bfp_eq(bfp, bfp) RETURNS boolean AS 'byteaeq' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION bfp_ne(bfp, bfp) RETURNS boolean AS 'byteane' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION bfp_lt(bfp, bfp) RETURNS boolean AS 'bytealt' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION bfp_le(bfp, bfp) RETURNS boolean AS 'byteale' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION bfp_gt(bfp, bfp) RETURNS boolean AS 'byteagt' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION bfp_ge(bfp, bfp) RETURNS boolean AS 'byteage' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION bfp_cmp(bfp, bfp) RETURNS integer AS 'byteacmp' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION bfp_hash(bfp) RETURNS integer AS 'hashvarlena' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;

CREATE OPERATOR = (
    LEFTARG = bfp, RIGHTARG = bfp, FUNCTION = bfp_eq,
    COMMUTATOR = =, NEGATOR = <>, RESTRICT = eqsel, JOIN = eqjoinsel, HASHES, MERGES
);
CREATE OPERATOR <> (
    LEFTARG = bfp, RIGHTARG = bfp, FUNCTION = bfp_ne,
    COMMUTATOR = <>, NEGATOR = =, RESTRICT = neqsel, JOIN = neqjoinsel
);
CREATE OPERATOR < (
    LEFTARG = bfp, RIGHTARG = bfp, FUNCTION = bfp_lt,
    COMMUTATOR = >, NEGATOR = >=, RESTRICT = scalarltsel, JOIN = scalarltjoinsel
);
CREATE OPERATOR <= (
    LEFTARG = bfp, RIGHTARG = bfp, FUNCTION = bfp_le,
    COMMUTATOR = >=, NEGATOR = >, RESTRICT = scalarlesel, JOIN = scalarlejoinsel
);
CREATE OPERATOR > (
    LEFTARG = bfp, RIGHTARG = bfp, FUNCTION = bfp_gt,
    COMMUTATOR = <, NEGATOR = <=, RESTRICT = scalargtsel, JOIN = scalargtjoinsel
);
CREATE OPERATOR >= (
    LEFTARG = bfp, RIGHTARG = bfp, FUNCTION = bfp_ge,
    COMMUTATOR = <=, NEGATOR = <, RESTRICT = scalargesel, JOIN = scalargejoinsel
);
CREATE OPERATOR CLASS bfp_ops DEFAULT FOR TYPE bfp USING btree AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >,
    FUNCTION 1 bfp_cmp(bfp, bfp);
CREATE OPERATOR CLASS bfp_hash_ops DEFAULT FOR TYPE bfp USING hash AS
    OPERATOR 1 =, FUNCTION 1 bfp_hash(bfp);

CREATE CAST (bfp AS bytea) WITHOUT FUNCTION;
CREATE CAST (bytea AS bfp) WITHOUT FUNCTION;

-- ---------------------------------------------------------------------------
-- Conversion. The casts and the functions without `try_` raise an error on
-- text that is not a valid molecule; the `try_` functions return NULL.
-- `pg_input_is_valid(text, 'mol')` works as for any type.
-- What they accept follows zchem.strict_input. A molecule both settings
-- accept is the same, so the readers that raise are IMMUTABLE (usable in
-- expression indexes and generated columns); the `try_` and `is_valid_`
-- functions return a different value under each setting and are STABLE.

CREATE FUNCTION mol_from_smiles(text) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100;
-- SMILES written by RDKit: lone-pair stereocentres with a ring-closure
-- digit are read as RDKit means them, which is not what OpenSMILES says.
CREATE FUNCTION mol_from_rdkit_smiles(text) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100;
CREATE FUNCTION try_mol_from_smiles(text) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C STABLE STRICT PARALLEL SAFE COST 100;
CREATE FUNCTION mol_from_ctab(text) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100;
CREATE FUNCTION try_mol_from_ctab(text) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C STABLE STRICT PARALLEL SAFE COST 100;
CREATE FUNCTION qmol_from_smarts(text) RETURNS qmol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 10;
-- A component of the wwPDB Chemical Component Dictionary (or a file in its
-- format): the text of one data block, or the chem_comp_atom and
-- chem_comp_bond columns as arrays in the same row order (atoms named by
-- atom_id; NULL charges and coordinates are missing values). Stereo comes
-- from the ideal coordinates when every atom has them, else from the model
-- ones, as in `zchem ccd`. Like every reader, they follow
-- zchem.strict_input.
CREATE FUNCTION mol_from_ccd(cif text) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 200;
CREATE FUNCTION try_mol_from_ccd(cif text) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C STABLE STRICT PARALLEL SAFE COST 200;
CREATE FUNCTION mol_from_ccd(
        atom_id text[], type_symbol text[], charge integer[] DEFAULT NULL,
        bond_atom_1 text[] DEFAULT NULL, bond_atom_2 text[] DEFAULT NULL,
        value_order text[] DEFAULT NULL,
        ideal_x float8[] DEFAULT NULL, ideal_y float8[] DEFAULT NULL, ideal_z float8[] DEFAULT NULL,
        model_x float8[] DEFAULT NULL, model_y float8[] DEFAULT NULL, model_z float8[] DEFAULT NULL)
    RETURNS mol
    AS 'MODULE_PATHNAME', 'mol_from_ccd_columns' LANGUAGE C IMMUTABLE PARALLEL SAFE COST 200;
CREATE FUNCTION try_mol_from_ccd(
        atom_id text[], type_symbol text[], charge integer[] DEFAULT NULL,
        bond_atom_1 text[] DEFAULT NULL, bond_atom_2 text[] DEFAULT NULL,
        value_order text[] DEFAULT NULL,
        ideal_x float8[] DEFAULT NULL, ideal_y float8[] DEFAULT NULL, ideal_z float8[] DEFAULT NULL,
        model_x float8[] DEFAULT NULL, model_y float8[] DEFAULT NULL, model_z float8[] DEFAULT NULL)
    RETURNS mol
    AS 'MODULE_PATHNAME', 'try_mol_from_ccd_columns' LANGUAGE C STABLE PARALLEL SAFE COST 200;
-- What reading accepted that zchem.strict_input = on refuses:
-- over_valence, not_kekulized, aromatic_outside_ring. Empty when nothing.
CREATE FUNCTION mol_warnings(mol) RETURNS text[]
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 10;

CREATE FUNCTION mol_to_smiles(mol, canonical boolean DEFAULT true, isomeric boolean DEFAULT true) RETURNS text
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100;
-- Canonical SMILES with a CXSMILES block for what SMILES cannot say:
-- enhanced stereo groups, radicals, and the coordinates the molecule has.
CREATE FUNCTION mol_to_cxsmiles(mol) RETURNS text
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100;
CREATE FUNCTION mol_to_ctab(mol, v3000 boolean DEFAULT false) RETURNS text
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100;
-- A 3D conformer as a Mol block with explicit hydrogens: distance geometry
-- and UFF, the same for the same seed. For molecules of up to 150 atoms;
-- the call cannot be cancelled while it runs.
CREATE FUNCTION mol_embed(mol, seed bigint DEFAULT 42) RETURNS text
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000000;

-- A structure drawing as an SVG element; with a pattern, the atoms it
-- matches are marked.
CREATE FUNCTION mol_to_svg(mol) RETURNS text
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;
CREATE FUNCTION mol_to_svg(mol, qmol) RETURNS text
    AS 'MODULE_PATHNAME', 'mol_to_svg_qmol' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 2000;
CREATE FUNCTION mol_to_svg(mol, mol) RETURNS text
    AS 'MODULE_PATHNAME', 'mol_to_svg_mol' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 2000;

CREATE FUNCTION is_valid_smiles(text) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C STABLE STRICT PARALLEL SAFE COST 100;
CREATE FUNCTION is_valid_ctab(text) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C STABLE STRICT PARALLEL SAFE COST 100;
CREATE FUNCTION is_valid_smarts(text) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 10;

CREATE CAST (text AS mol) WITH FUNCTION mol_from_smiles(text);
CREATE CAST (varchar AS mol) WITH FUNCTION mol_from_smiles(text);
CREATE CAST (text AS qmol) WITH FUNCTION qmol_from_smarts(text);
CREATE CAST (varchar AS qmol) WITH FUNCTION qmol_from_smarts(text);

-- ---------------------------------------------------------------------------
-- Comparison. Two molecules are equal when their canonical SMILES are; the
-- order (atom count, bond count, canonical SMILES) only exists so that
-- molecules can be sorted, grouped and given a unique index.

CREATE FUNCTION mol_cmp(mol, mol) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 50;
CREATE FUNCTION mol_eq(mol, mol) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 50;
CREATE FUNCTION mol_ne(mol, mol) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 50;
CREATE FUNCTION mol_lt(mol, mol) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 50;
CREATE FUNCTION mol_le(mol, mol) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 50;
CREATE FUNCTION mol_gt(mol, mol) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 50;
CREATE FUNCTION mol_ge(mol, mol) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 50;
CREATE FUNCTION mol_hash(mol) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 50;

CREATE OPERATOR = (
    LEFTARG = mol, RIGHTARG = mol, FUNCTION = mol_eq,
    COMMUTATOR = =, NEGATOR = <>,
    RESTRICT = eqsel, JOIN = eqjoinsel, HASHES, MERGES
);
CREATE OPERATOR <> (
    LEFTARG = mol, RIGHTARG = mol, FUNCTION = mol_ne,
    COMMUTATOR = <>, NEGATOR = =,
    RESTRICT = neqsel, JOIN = neqjoinsel
);
CREATE OPERATOR < (
    LEFTARG = mol, RIGHTARG = mol, FUNCTION = mol_lt,
    COMMUTATOR = >, NEGATOR = >=,
    RESTRICT = scalarltsel, JOIN = scalarltjoinsel
);
CREATE OPERATOR <= (
    LEFTARG = mol, RIGHTARG = mol, FUNCTION = mol_le,
    COMMUTATOR = >=, NEGATOR = >,
    RESTRICT = scalarlesel, JOIN = scalarlejoinsel
);
CREATE OPERATOR > (
    LEFTARG = mol, RIGHTARG = mol, FUNCTION = mol_gt,
    COMMUTATOR = <, NEGATOR = <=,
    RESTRICT = scalargtsel, JOIN = scalargtjoinsel
);
CREATE OPERATOR >= (
    LEFTARG = mol, RIGHTARG = mol, FUNCTION = mol_ge,
    COMMUTATOR = <=, NEGATOR = <,
    RESTRICT = scalargesel, JOIN = scalargejoinsel
);

CREATE OPERATOR CLASS mol_ops DEFAULT FOR TYPE mol USING btree AS
    OPERATOR 1 <,
    OPERATOR 2 <=,
    OPERATOR 3 =,
    OPERATOR 4 >=,
    OPERATOR 5 >,
    FUNCTION 1 mol_cmp(mol, mol);

CREATE OPERATOR CLASS mol_hash_ops DEFAULT FOR TYPE mol USING hash AS
    OPERATOR 1 =,
    FUNCTION 1 mol_hash(mol);

-- ---------------------------------------------------------------------------
-- Substructure search. `a @> b`: molecule a contains b. A mol on the right
-- is matched the way RDKit matches a molecule used as a pattern (same
-- elements and bond orders; charges and isotopes where the pattern has
-- them); a qmol is matched as SMARTS. The pattern's stereochemistry counts
-- when zchem.do_chiral_sss is on.

CREATE FUNCTION mol_contains(mol, mol) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C STABLE STRICT PARALLEL SAFE COST 1000;
CREATE FUNCTION mol_contained(mol, mol) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C STABLE STRICT PARALLEL SAFE COST 1000;
CREATE FUNCTION mol_contains_qmol(mol, qmol) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C STABLE STRICT PARALLEL SAFE COST 1000;
CREATE FUNCTION qmol_contained(qmol, mol) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C STABLE STRICT PARALLEL SAFE COST 1000;

CREATE FUNCTION substruct(mol, mol) RETURNS boolean
    AS 'MODULE_PATHNAME', 'mol_contains' LANGUAGE C STABLE STRICT PARALLEL SAFE COST 1000;
CREATE FUNCTION substruct(mol, qmol) RETURNS boolean
    AS 'MODULE_PATHNAME', 'mol_contains_qmol' LANGUAGE C STABLE STRICT PARALLEL SAFE COST 1000;
-- Number of distinct sets of atoms the pattern matches, counted up to 1000.
CREATE FUNCTION substruct_count(mol, mol) RETURNS integer
    AS 'MODULE_PATHNAME', 'mol_substruct_count' LANGUAGE C STABLE STRICT PARALLEL SAFE COST 1000;
CREATE FUNCTION substruct_count(mol, qmol) RETURNS integer
    AS 'MODULE_PATHNAME', 'qmol_substruct_count' LANGUAGE C STABLE STRICT PARALLEL SAFE COST 1000;

CREATE OPERATOR @> (
    LEFTARG = mol, RIGHTARG = mol, FUNCTION = mol_contains,
    COMMUTATOR = <@, RESTRICT = contsel, JOIN = contjoinsel
);
CREATE OPERATOR <@ (
    LEFTARG = mol, RIGHTARG = mol, FUNCTION = mol_contained,
    COMMUTATOR = @>, RESTRICT = contsel, JOIN = contjoinsel
);
CREATE OPERATOR @> (
    LEFTARG = mol, RIGHTARG = qmol, FUNCTION = mol_contains_qmol,
    COMMUTATOR = <@, RESTRICT = contsel, JOIN = contjoinsel
);
CREATE OPERATOR <@ (
    LEFTARG = qmol, RIGHTARG = mol, FUNCTION = qmol_contained,
    COMMUTATOR = @>, RESTRICT = contsel, JOIN = contjoinsel
);

-- The maximum common substructure of two molecules as SMARTS (cast it to
-- qmol to search with it), empty when they share nothing: what RDKit's
-- FindMCS answers, with its options.
CREATE FUNCTION mol_mcs(mol, mol, ring_matches_ring_only boolean DEFAULT false,
                        complete_rings_only boolean DEFAULT false, any_atom boolean DEFAULT false,
                        any_bond boolean DEFAULT false, exact_bond_order boolean DEFAULT false,
                        maximize_atoms boolean DEFAULT false) RETURNS text
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100000;

-- ---------------------------------------------------------------------------
-- Standardization, as RDKit's MolStandardize does it.

-- The largest connected component (salts and solvents stripped).
CREATE FUNCTION mol_largest_fragment(mol, prefer_organic boolean DEFAULT false,
                                     heavy_atoms_only boolean DEFAULT false) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 500;
-- Functional groups rewritten to their conventional form (nitro groups,
-- sulfoxides, separated charges ...), with RDKit's transforms.
CREATE FUNCTION mol_normalize(mol) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 5000;

-- Reactions, written as reaction SMARTS ("reactants>>products" with atom
-- maps). One row per product of every way the reaction applies, at most
-- 1000 product sets; products that are not valid molecules are left out.
CREATE FUNCTION mol_react(mol, reaction text) RETURNS SETOF mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 5000 ROWS 2;
CREATE FUNCTION mol_react(mol, mol, reaction text) RETURNS SETOF mol
    AS 'MODULE_PATHNAME', 'mol_react2' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 5000 ROWS 2;
CREATE FUNCTION is_valid_reaction(text) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100;

-- One row per connected component.
CREATE FUNCTION mol_fragments(mol) RETURNS SETOF mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 500 ROWS 2;
-- Charges removed by adding and removing hydrogens where possible; with
-- force also where a net charge remains.
CREATE FUNCTION mol_uncharge(mol, force boolean DEFAULT false) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;
-- The largest fragment, neutralized: what to compare when salt forms and
-- charge states of one compound should count as the same.
CREATE FUNCTION mol_charge_parent(mol) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;
-- RDKit's Cleanup: metals disconnected, functional groups normalized, acids
-- reionized.
CREATE FUNCTION mol_cleanup(mol) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 10000;
-- The steps on their own: bonds between metals and non-metals cut, protons
-- moved to the weaker acids, salt and solvent fragments removed by pattern.
CREATE FUNCTION mol_disconnect_metals(mol) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;
CREATE FUNCTION mol_reionize(mol) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 5000;
CREATE FUNCTION mol_remove_fragments(mol) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 5000;
-- RDKit's parents: kind is fragment, charge, isotope, stereo, tautomer or
-- super. The clean-up runs first unless skip_standardize is set.
CREATE FUNCTION mol_parent(mol, kind text, skip_standardize boolean DEFAULT false) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100000;
-- The canonical tautomer, and every tautomer (at most 1000) in the order of
-- their canonical SMILES, with RDKit's transforms and scores.
CREATE FUNCTION mol_canonical_tautomer(mol) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100000;
CREATE FUNCTION mol_tautomers(mol) RETURNS SETOF mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100000 ROWS 5;
-- Ring systems and the linkers between them; generic: all atoms carbon,
-- all bonds single.
CREATE FUNCTION mol_murckoscaffold(mol, generic boolean DEFAULT false) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;
CREATE FUNCTION mol_remove_stereo(mol) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100;
CREATE FUNCTION mol_remove_isotopes(mol) RETURNS mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100;

-- ---------------------------------------------------------------------------
-- Descriptors.

CREATE FUNCTION mol_amw(mol) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 10;
CREATE FUNCTION mol_exactmw(mol) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 10;
CREATE FUNCTION mol_logp(mol) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 500;
CREATE FUNCTION mol_mr(mol) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 500;
CREATE FUNCTION mol_tpsa(mol) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100;
CREATE FUNCTION mol_fractioncsp3(mol) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 10;
CREATE FUNCTION mol_hba(mol) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100;
CREATE FUNCTION mol_hbd(mol) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 10;
-- All atoms, hydrogens included.
CREATE FUNCTION mol_numatoms(mol) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 10;
CREATE FUNCTION mol_numheavyatoms(mol) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 10;
CREATE FUNCTION mol_numheteroatoms(mol) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 10;
CREATE FUNCTION mol_numrotatablebonds(mol) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100;
CREATE FUNCTION mol_numrings(mol) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100;
CREATE FUNCTION mol_numaromaticrings(mol) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100;
CREATE FUNCTION mol_formal_charge(mol) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 10;
CREATE FUNCTION mol_numstereocenters(mol) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 500;
CREATE FUNCTION mol_numunspecifiedstereocenters(mol) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 500;
-- CIP descriptors: "2:S 4-5:E", atoms numbered from 1 in the order of
-- mol_to_smiles(m, canonical => false).
CREATE FUNCTION mol_cip(mol) RETURNS text
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;
-- Quantitative estimate of drug-likeness, surface area, topological
-- indices and more counts, as RDKit computes them.
CREATE FUNCTION mol_qed(mol) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 2000;
CREATE FUNCTION mol_labuteasa(mol) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 200;
CREATE FUNCTION mol_balabanj(mol) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 500;
CREATE FUNCTION mol_bertzct(mol) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 500;
CREATE FUNCTION mol_hallkieralpha(mol) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100;
CREATE FUNCTION mol_kappa1(mol) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100;
CREATE FUNCTION mol_kappa2(mol) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 200;
CREATE FUNCTION mol_kappa3(mol) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 200;
CREATE FUNCTION mol_numspiroatoms(mol) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100;
CREATE FUNCTION mol_numbridgeheadatoms(mol) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100;
CREATE FUNCTION mol_numamidebonds(mol) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 200;
-- The 1,613 2D descriptors of mordred: mol_mordred(m) is parallel to
-- mordred_names(), with NULL where mordred has no value for the molecule.
CREATE FUNCTION mordred_names() RETURNS text[]
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION mol_mordred(mol) RETURNS double precision[]
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100000;
-- One descriptor by name.
CREATE FUNCTION mol_mordred(m mol, name text) RETURNS double precision
    LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE
    AS $$ SELECT (mol_mordred(m))[array_position(mordred_names(), name)] $$;
CREATE FUNCTION mol_formula(mol) RETURNS text
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 10;

-- ---------------------------------------------------------------------------
-- Fingerprints and similarity.

-- Morgan (circular) fingerprint; radius 2 corresponds to ECFP4.
CREATE FUNCTION morganbv_fp(mol, radius integer DEFAULT 2, nbits integer DEFAULT 2048) RETURNS bfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 500;
-- RDKit's hashed-subgraph fingerprint.
CREATE FUNCTION rdkit_fp(mol, max_path integer DEFAULT 7, nbits integer DEFAULT 2048) RETURNS bfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;
-- RDKit's pattern fingerprint, the signature used for substructure screening.
CREATE FUNCTION pattern_fp(mol, nbits integer DEFAULT 2048) RETURNS bfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;
-- Feature Morgan fingerprint; radius 2 corresponds to FCFP4.
CREATE FUNCTION featmorganbv_fp(mol, radius integer DEFAULT 2, nbits integer DEFAULT 2048) RETURNS bfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;
-- Atom-pair and topological-torsion fingerprints.
CREATE FUNCTION atompairbv_fp(mol, nbits integer DEFAULT 2048) RETURNS bfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;
CREATE FUNCTION torsionbv_fp(mol, nbits integer DEFAULT 2048) RETURNS bfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;
-- The 166 MACCS keys (167 bits; bit 0 is unused).
CREATE FUNCTION maccs_fp(mol) RETURNS bfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;

CREATE FUNCTION bfp_size(bfp) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION bfp_popcount(bfp) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION tanimoto_sml(bfp, bfp) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION dice_sml(bfp, bfp) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION tanimoto_dist(bfp, bfp) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION dice_dist(bfp, bfp) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION tanimoto_sml_op(bfp, bfp) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C STABLE STRICT PARALLEL SAFE;
CREATE FUNCTION dice_sml_op(bfp, bfp) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C STABLE STRICT PARALLEL SAFE;

-- Similar: Tanimoto at least zchem.tanimoto_threshold.
CREATE OPERATOR % (
    LEFTARG = bfp, RIGHTARG = bfp, FUNCTION = tanimoto_sml_op,
    COMMUTATOR = %, RESTRICT = contsel, JOIN = contjoinsel
);
-- Similar: Dice at least zchem.dice_threshold.
CREATE OPERATOR # (
    LEFTARG = bfp, RIGHTARG = bfp, FUNCTION = dice_sml_op,
    COMMUTATOR = #, RESTRICT = contsel, JOIN = contjoinsel
);
-- Distances (1 - similarity), for ORDER BY ... LIMIT.
CREATE OPERATOR <%> (
    LEFTARG = bfp, RIGHTARG = bfp, FUNCTION = tanimoto_dist,
    COMMUTATOR = <%>
);
CREATE OPERATOR <#> (
    LEFTARG = bfp, RIGHTARG = bfp, FUNCTION = dice_dist,
    COMMUTATOR = <#>
);

-- ---------------------------------------------------------------------------
-- GiST indexes.

CREATE FUNCTION zbits_union(internal, internal) RETURNS bytea
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION zbits_same(bytea, bytea, internal) RETURNS internal
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION zbits_penalty(internal, internal, internal) RETURNS internal
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION zbits_picksplit(internal, internal) RETURNS internal
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION gmol_compress(internal) RETURNS internal
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION gmol_consistent(internal, mol, smallint, oid, internal) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

-- Substructure search: each row is indexed by a 2048-bit signature of its
-- molecule, and every candidate the index returns is checked again.
CREATE OPERATOR CLASS gist_mol_ops DEFAULT FOR TYPE mol USING gist AS
    OPERATOR 1 @> (mol, mol),
    OPERATOR 2 <@ (mol, mol),
    OPERATOR 3 = (mol, mol),
    OPERATOR 4 @> (mol, qmol),
    FUNCTION 1 gmol_consistent(internal, mol, smallint, oid, internal),
    FUNCTION 2 zbits_union(internal, internal),
    FUNCTION 3 gmol_compress(internal),
    FUNCTION 5 zbits_penalty(internal, internal, internal),
    FUNCTION 6 zbits_picksplit(internal, internal),
    FUNCTION 7 zbits_same(bytea, bytea, internal),
    STORAGE bytea;

-- The shared tree functions under the names and types this class needs.
CREATE FUNCTION gbfp_union(internal, internal) RETURNS bfp
    AS 'MODULE_PATHNAME', 'zbits_union' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION gbfp_same(bfp, bfp, internal) RETURNS internal
    AS 'MODULE_PATHNAME', 'zbits_same' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION gbfp_consistent(internal, bfp, smallint, oid, internal) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C STABLE STRICT PARALLEL SAFE;
CREATE FUNCTION gbfp_distance(internal, bfp, smallint, oid, internal) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

-- Similarity search and nearest neighbours. All fingerprints in one index
-- must have the same size.
CREATE OPERATOR CLASS gist_bfp_ops DEFAULT FOR TYPE bfp USING gist AS
    OPERATOR 1 % (bfp, bfp),
    OPERATOR 2 # (bfp, bfp),
    OPERATOR 3 <%> (bfp, bfp) FOR ORDER BY pg_catalog.float_ops,
    OPERATOR 4 <#> (bfp, bfp) FOR ORDER BY pg_catalog.float_ops,
    FUNCTION 1 gbfp_consistent(internal, bfp, smallint, oid, internal),
    FUNCTION 2 gbfp_union(internal, internal),
    FUNCTION 5 zbits_penalty(internal, internal, internal),
    FUNCTION 6 zbits_picksplit(internal, internal),
    FUNCTION 7 gbfp_same(bfp, bfp, internal),
    FUNCTION 8 gbfp_distance(internal, bfp, smallint, oid, internal);
