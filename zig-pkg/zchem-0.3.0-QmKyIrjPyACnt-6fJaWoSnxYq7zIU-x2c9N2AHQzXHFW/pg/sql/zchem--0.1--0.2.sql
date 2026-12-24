-- zchem 0.1 to 0.2: fragments, structural alerts, molecular hashes,
-- stereoisomers, scaffold trees and the SA score.
\echo Use "ALTER EXTENSION zchem UPDATE TO '0.2'" to load this file. \quit

-- BRICS fragments (RDKit's BRICSDecompose) as sorted SMILES with labelled
-- dummy atoms; the molecule itself when it has no BRICS bond.
CREATE FUNCTION mol_brics(mol) RETURNS text[]
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100000;
-- The entries of RDKit's filter catalogs that match, as 'SET: entry'. The
-- catalog is a set (PAINS_A, PAINS_B, PAINS_C, BRENK, NIH, ZINC,
-- ChEMBL23_Glaxo, ...), PAINS, CHEMBL or ALL, in any case.
CREATE FUNCTION mol_filter_matches(mol, catalog text DEFAULT 'PAINS') RETURNS text[]
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100000;
-- One of RDKit's rdMolHash functions by name (HetAtomTautomer,
-- MurckoScaffold, AnonymousGraph, ...), in any case.
CREATE FUNCTION mol_molhash(mol, function text) RETURNS text
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 10000;
-- The stereoisomers of the centres and double bonds that are not set
-- (RDKit's EnumerateStereoisomers), in the order of their canonical SMILES.
CREATE FUNCTION mol_stereoisomers(mol, max_isomers integer DEFAULT 64) RETURNS SETOF mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100000 ROWS 4;
-- The scaffold tree (Schuffenhauer's rules as ScaffoldGraph applies them):
-- the Murcko scaffold without stereo, then each parent down to one ring.
CREATE FUNCTION mol_scaffold_tree(mol) RETURNS SETOF mol
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100000 ROWS 3;
-- Ertl's synthetic accessibility score (RDKit's sascorer.py), 1 easy to 10
-- hard; NaN for a molecule without atoms.
CREATE FUNCTION mol_sascore(mol) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 10000;
