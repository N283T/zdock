-- zchem 0.2 to 0.3: tfp, a fingerprint that says what it is.
\echo Use "ALTER EXTENSION zchem UPDATE TO '0.3'" to load this file. \quit

-- tfp: the bytes of a bfp with the kind of fingerprint, its parameter (the
-- radius or the longest path) and its number of bits. Two of them are
-- compared only when all three agree. The text form is the call and the
-- bytes in hexadecimal: morgan(2,2048):..., maccs(167):...

CREATE TYPE tfp;

CREATE FUNCTION tfp_in(cstring) RETURNS tfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION tfp_out(tfp) RETURNS cstring
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION tfp_recv(internal) RETURNS tfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION tfp_send(tfp) RETURNS bytea
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE TYPE tfp (
    INPUT = tfp_in,
    OUTPUT = tfp_out,
    RECEIVE = tfp_recv,
    SEND = tfp_send,
    INTERNALLENGTH = VARIABLE,
    STORAGE = extended
);

-- Equal and ordered as their bytes, the header first: fingerprints of one
-- kind, parameter and size sort together, then by their bits. The order of
-- the headers is that of their bytes, not of the numbers.
CREATE FUNCTION tfp_eq(tfp, tfp) RETURNS boolean AS 'byteaeq' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION tfp_ne(tfp, tfp) RETURNS boolean AS 'byteane' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION tfp_lt(tfp, tfp) RETURNS boolean AS 'bytealt' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION tfp_le(tfp, tfp) RETURNS boolean AS 'byteale' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION tfp_gt(tfp, tfp) RETURNS boolean AS 'byteagt' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION tfp_ge(tfp, tfp) RETURNS boolean AS 'byteage' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION tfp_cmp(tfp, tfp) RETURNS integer AS 'byteacmp' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION tfp_hash(tfp) RETURNS integer AS 'hashvarlena' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;

CREATE OPERATOR = (
    LEFTARG = tfp, RIGHTARG = tfp, FUNCTION = tfp_eq,
    COMMUTATOR = =, NEGATOR = <>, RESTRICT = eqsel, JOIN = eqjoinsel, HASHES, MERGES
);
CREATE OPERATOR <> (
    LEFTARG = tfp, RIGHTARG = tfp, FUNCTION = tfp_ne,
    COMMUTATOR = <>, NEGATOR = =, RESTRICT = neqsel, JOIN = neqjoinsel
);
CREATE OPERATOR < (
    LEFTARG = tfp, RIGHTARG = tfp, FUNCTION = tfp_lt,
    COMMUTATOR = >, NEGATOR = >=, RESTRICT = scalarltsel, JOIN = scalarltjoinsel
);
CREATE OPERATOR <= (
    LEFTARG = tfp, RIGHTARG = tfp, FUNCTION = tfp_le,
    COMMUTATOR = >=, NEGATOR = >, RESTRICT = scalarlesel, JOIN = scalarlejoinsel
);
CREATE OPERATOR > (
    LEFTARG = tfp, RIGHTARG = tfp, FUNCTION = tfp_gt,
    COMMUTATOR = <, NEGATOR = <=, RESTRICT = scalargtsel, JOIN = scalargtjoinsel
);
CREATE OPERATOR >= (
    LEFTARG = tfp, RIGHTARG = tfp, FUNCTION = tfp_ge,
    COMMUTATOR = <=, NEGATOR = <, RESTRICT = scalargesel, JOIN = scalargejoinsel
);
CREATE OPERATOR CLASS tfp_ops DEFAULT FOR TYPE tfp USING btree AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >,
    FUNCTION 1 tfp_cmp(tfp, tfp);
CREATE OPERATOR CLASS tfp_hash_ops DEFAULT FOR TYPE tfp USING hash AS
    OPERATOR 1 =, FUNCTION 1 tfp_hash(tfp);

-- The fingerprints of morganbv_fp, featmorganbv_fp, rdkit_fp, pattern_fp,
-- atompairbv_fp, torsionbv_fp and maccs_fp, with the same bits.
CREATE FUNCTION morgan_tfp(mol, radius integer DEFAULT 2, nbits integer DEFAULT 2048) RETURNS tfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 500;
CREATE FUNCTION featmorgan_tfp(mol, radius integer DEFAULT 2, nbits integer DEFAULT 2048) RETURNS tfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;
CREATE FUNCTION rdkit_tfp(mol, max_path integer DEFAULT 7, nbits integer DEFAULT 2048) RETURNS tfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;
CREATE FUNCTION pattern_tfp(mol, nbits integer DEFAULT 2048) RETURNS tfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;
CREATE FUNCTION atompair_tfp(mol, nbits integer DEFAULT 2048) RETURNS tfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;
CREATE FUNCTION torsion_tfp(mol, nbits integer DEFAULT 2048) RETURNS tfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;
CREATE FUNCTION maccs_tfp(mol) RETURNS tfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;

-- A stored bfp under the name of what made it: the kind ('morgan',
-- 'featmorgan', 'rdkit', 'pattern', 'maccs', 'atompair', 'torsion') and,
-- for the kinds that have one, the radius or the longest path. Nothing
-- checks that the name is true.
CREATE FUNCTION tfp_from_bfp(bfp, kind text, param integer DEFAULT NULL) RETURNS tfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE PARALLEL SAFE;
-- The bytes alone.
CREATE FUNCTION tfp_to_bfp(tfp) RETURNS bfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE CAST (tfp AS bfp) WITH FUNCTION tfp_to_bfp(tfp);

-- The number of bits (167 for MACCS keys), the kind, the parameter (NULL
-- for a kind without one) and the number of bits set.
CREATE FUNCTION tfp_size(tfp) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION tfp_kind(tfp) RETURNS text
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION tfp_param(tfp) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION tfp_popcount(tfp) RETURNS integer
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

-- Similarity, as for bfp; an error for two fingerprints that differ in
-- kind, parameter or size.
CREATE FUNCTION tanimoto_sml(tfp, tfp) RETURNS double precision
    AS 'MODULE_PATHNAME', 'tfp_tanimoto_sml' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION dice_sml(tfp, tfp) RETURNS double precision
    AS 'MODULE_PATHNAME', 'tfp_dice_sml' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION tanimoto_dist(tfp, tfp) RETURNS double precision
    AS 'MODULE_PATHNAME', 'tfp_tanimoto_dist' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION dice_dist(tfp, tfp) RETURNS double precision
    AS 'MODULE_PATHNAME', 'tfp_dice_dist' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION tanimoto_sml_op(tfp, tfp) RETURNS boolean
    AS 'MODULE_PATHNAME', 'tfp_tanimoto_sml_op' LANGUAGE C STABLE STRICT PARALLEL SAFE;
CREATE FUNCTION dice_sml_op(tfp, tfp) RETURNS boolean
    AS 'MODULE_PATHNAME', 'tfp_dice_sml_op' LANGUAGE C STABLE STRICT PARALLEL SAFE;

CREATE OPERATOR % (
    LEFTARG = tfp, RIGHTARG = tfp, FUNCTION = tanimoto_sml_op,
    COMMUTATOR = %, RESTRICT = contsel, JOIN = contjoinsel
);
CREATE OPERATOR # (
    LEFTARG = tfp, RIGHTARG = tfp, FUNCTION = dice_sml_op,
    COMMUTATOR = #, RESTRICT = contsel, JOIN = contjoinsel
);
CREATE OPERATOR <%> (
    LEFTARG = tfp, RIGHTARG = tfp, FUNCTION = tanimoto_dist,
    COMMUTATOR = <%>
);
CREATE OPERATOR <#> (
    LEFTARG = tfp, RIGHTARG = tfp, FUNCTION = dice_dist,
    COMMUTATOR = <#>
);

-- GiST: the keys are the fingerprints, header included. The operator class
-- option `fingerprint` says which header an index holds, and `compress`
-- refuses any other: the tree functions only see keys once the tree has
-- more than one page, so they cannot be what keeps an index to one kind.
CREATE FUNCTION gtfp_options(internal) RETURNS void
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION gtfp_compress(internal) RETURNS internal
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION gtfp_fetch(internal) RETURNS internal
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION gtfp_union(internal, internal) RETURNS tfp
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION gtfp_penalty(internal, internal, internal) RETURNS internal
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION gtfp_picksplit(internal, internal) RETURNS internal
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION gtfp_same(tfp, tfp, internal) RETURNS internal
    AS 'MODULE_PATHNAME', 'zbits_same' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION gtfp_consistent(internal, tfp, smallint, oid, internal) RETURNS boolean
    AS 'MODULE_PATHNAME' LANGUAGE C STABLE STRICT PARALLEL SAFE;
CREATE FUNCTION gtfp_distance(internal, tfp, smallint, oid, internal) RETURNS double precision
    AS 'MODULE_PATHNAME' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

-- Similarity search and nearest neighbours. All fingerprints in one index
-- have the kind, parameter and size of its `fingerprint` option
-- (`USING gist (fp gist_tfp_ops (fingerprint = 'maccs(167)'))`; without it
-- `morgan(2,2048)`, what `morgan_tfp(mol)` makes).
CREATE OPERATOR CLASS gist_tfp_ops DEFAULT FOR TYPE tfp USING gist AS
    OPERATOR 1 % (tfp, tfp),
    OPERATOR 2 # (tfp, tfp),
    OPERATOR 3 <%> (tfp, tfp) FOR ORDER BY pg_catalog.float_ops,
    OPERATOR 4 <#> (tfp, tfp) FOR ORDER BY pg_catalog.float_ops,
    FUNCTION 1 gtfp_consistent(internal, tfp, smallint, oid, internal),
    FUNCTION 2 gtfp_union(internal, internal),
    FUNCTION 3 gtfp_compress(internal),
    FUNCTION 5 gtfp_penalty(internal, internal, internal),
    FUNCTION 6 gtfp_picksplit(internal, internal),
    FUNCTION 7 gtfp_same(tfp, tfp, internal),
    FUNCTION 8 gtfp_distance(internal, tfp, smallint, oid, internal),
    FUNCTION 9 gtfp_fetch(internal),
    FUNCTION 10 gtfp_options(internal);

-- mol_mordred(mol, name) was an SQL function over mol_mordred(mol) and
-- mordred_names(), which it looked up on the search path of whoever ran it:
-- it failed in an expression index and a materialized view (built with a
-- restricted path since PostgreSQL 17) and whenever the extension's schema
-- was not on the path. Same arguments, same answers, now in C.
CREATE OR REPLACE FUNCTION mol_mordred(m mol, name text) RETURNS double precision
    AS 'MODULE_PATHNAME', 'mol_mordred_named' LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 100000;
