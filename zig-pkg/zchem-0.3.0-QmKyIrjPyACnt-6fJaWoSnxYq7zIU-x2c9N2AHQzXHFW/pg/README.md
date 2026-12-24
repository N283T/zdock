# zchem for PostgreSQL

A PostgreSQL extension that puts zchem into the database: a molecule type,
substructure and similarity search with index support, descriptors and
fingerprints. Function and operator names follow the RDKit cartridge where
the two do the same thing.

```sql
CREATE EXTENSION zchem;

CREATE TABLE compounds (id text PRIMARY KEY, m mol);
INSERT INTO compounds VALUES ('aspirin', 'CC(=O)Oc1ccccc1C(=O)O');
CREATE INDEX ON compounds USING gist (m);

SELECT id FROM compounds WHERE m @> 'c1ccccc1C(=O)O';         -- substructure
SELECT id FROM compounds WHERE m @> 'c[OX2H]'::qmol;           -- SMARTS
SELECT id, mol_amw(m), mol_logp(m), mol_tpsa(m) FROM compounds;

CREATE TABLE fps AS SELECT id, morganbv_fp(m) AS fp FROM compounds;
CREATE INDEX ON fps USING gist (fp);
SELECT id FROM fps WHERE fp % morganbv_fp('OC(=O)c1ccccc1O');  -- Tanimoto >= 0.5
SELECT id FROM fps ORDER BY fp <%> morganbv_fp('OC(=O)c1ccccc1O') LIMIT 10;
```

## Build and install

PostgreSQL 17 or later with its server headers, and Zig 0.17. Only
PostgreSQL 18 is tested.

```bash
zig build pg -Doptimize=ReleaseSafe -Dpg-config=$(which pg_config)
cp zig-out/pg/lib/zchem.* "$(pg_config --pkglibdir)/"
cp zig-out/pg/share/extension/zchem* "$(pg_config --sharedir)/extension/"
```

Instead of copying, PostgreSQL 18 can be pointed at the build directory:
`extension_control_path = '<repo>/zig-out/pg/share:$system'` and
`dynamic_library_path = '<repo>/zig-out/pg/lib:$libdir'`.

Keep `ReleaseSafe`: a failed safety check then ends the one session with a
`FATAL` error instead of corrupting memory.

### Versions

`CREATE EXTENSION zchem` installs the current version (0.3). A database
that has an earlier one keeps it, with the functions it had, until

```sql
ALTER EXTENSION zchem UPDATE;
```

which adds what later versions added (0.2: `mol_brics`,
`mol_filter_matches`, `mol_molhash`, `mol_stereoisomers`,
`mol_scaffold_tree`, `mol_sascore`; 0.3: the `tfp` type with its functions,
operators and index classes). Stored molecules, fingerprints and indexes are
not touched. The scripts are `sql/zchem--0.1.sql`, the first version, and one
`sql/zchem--OLD--NEW.sql` per later version; `test/sql/upgrade.sql` runs
the update.

## Types

| Type | Text form | Stored as |
| --- | --- | --- |
| `mol` | SMILES or CXSMILES in, canonical SMILES out (with the enhanced stereo groups, if any) | zchem's binary form after perception (`src/serialize.zig`) |
| `qmol` | SMARTS | the SMARTS text |
| `bfp` | hexadecimal, FPS byte order | the bytes; casts to and from `bytea` |
| `tfp` | `morgan(2,2048):` and the bytes in hexadecimal | a header (kind, parameter, number of bits) and the bytes; casts to `bfp` |

A `mol` is parsed and sanitized once, when it is stored. The cast from text
and `mol_from_smiles` raise an error on invalid input, `try_mol_from_smiles`
returns NULL, and `pg_input_is_valid(text, 'mol')` works as for built-in
types. The same goes for Molfiles (`mol_from_ctab`, `try_mol_from_ctab`,
`mol_to_ctab`).

### Molecules that fail sanitization

A database should hold every record of its source, so by default what the
valence and aromaticity checks reject is stored anyway, as written: an atom
with more bonds than its element allows (no hydrogens are added to it), an
aromatic system without a Kekulé structure (left aromatic; the molecule's
other rings are perceived as usual), an aromatic atom that can be in no
aromatic system (outside every ring, or a `c` in a ring of aliphatic atoms;
read as aliphatic). Syntax errors are refused either way.
`mol_warnings(m)` says what was accepted, `{}` for nothing:

```sql
SELECT m, mol_warnings(m) FROM (VALUES ('CC(C)(C)(C)C'::mol), ('c1ccnc1'), ('CCO')) t(m);
--       m       |  mol_warnings
-- CC(C)(C)(C)C  | {over_valence}
-- c1ccnc1       | {not_kekulized}
-- CCO           | {}
SELECT count(*) FROM compounds WHERE mol_warnings(m) = '{}';   -- the clean ones
```

`SET zchem.strict_input = on` refuses them instead, in every reader (the
casts, `mol_from_*`, `is_valid_*`, `pg_input_is_valid`). The setting only
decides what is refused: a molecule both settings accept is stored as the
same bytes. A dump of a database with marked molecules must be restored with
the setting off. The text form keeps `over_valence` and `not_kekulized`, but
not `aromatic_outside_ring`: such an atom is stored aliphatic, so `cc` is
written `CC` and a dump and restore (or `m::text::mol`) gives the same
molecule with `mol_warnings` `{}`. The casts, `mol_in` and the
`mol_from_*` functions are IMMUTABLE, so that they can be used in expression
indexes and generated columns: a call with a constant argument may be
evaluated once when a query is planned, and a cached plan (a prepared
statement, a PL/pgSQL function) then keeps the answer of the setting in
force at that time. The `try_` and `is_valid_` functions, whose result
depends on the setting, are STABLE and follow it. Such molecules are searched, indexed, drawn and described
like any other; functions that build a new molecule and check it again
(`mol_uncharge`, `mol_normalize`, the parents, tautomers, generic
scaffolds) can raise an error on one, so filter with `mol_warnings` first
when a query must not stop. On the CCD's OpenEye SMILES this keeps 222
molecules the checks reject (all over a valence); on the CACTVS SMILES 195,
while 170 strings there use CACTVS's own `|` bond notation and stay refused.

### Chemical components

`mol_from_ccd` builds a component of the wwPDB Chemical Component Dictionary
from its atom and bond tables, as `zchem ccd` does: hydrogens as listed,
stereo from the ideal coordinates (the model ones when the ideal set is
incomplete). It takes the text of one data block, or the columns of
`chem_comp_atom` and `chem_comp_bond` as arrays in the same row order (named
arguments; `charge` and the coordinates are optional, NULL entries are
missing values, and a bond row with all three columns NULL is no bond, which
is what a left join gives a component without bonds). `try_mol_from_ccd`
returns NULL where `mol_from_ccd` raises an error, for loading a whole
dictionary in one statement:

```sql
CREATE TABLE component AS
SELECT a.comp_id,
       try_mol_from_ccd(atom_id => a.ids, type_symbol => a.symbols, charge => a.charges,
                        bond_atom_1 => b.a1, bond_atom_2 => b.a2, value_order => b.orders,
                        ideal_x => a.xi, ideal_y => a.yi, ideal_z => a.zi,
                        model_x => a.x, model_y => a.y, model_z => a.z) AS m
FROM (SELECT comp_id, array_agg(atom_id ORDER BY ord) ids, array_agg(type_symbol ORDER BY ord) symbols,
             array_agg(charge ORDER BY ord) charges,
             array_agg(pdbx_model_cartn_x_ideal ORDER BY ord) xi, ...,
             array_agg(model_cartn_x ORDER BY ord) x, ...
      FROM chem_comp_atom GROUP BY comp_id) a
LEFT JOIN (SELECT comp_id, array_agg(atom_id_1 ORDER BY ord) a1, array_agg(atom_id_2 ORDER BY ord) a2,
                  array_agg(value_order ORDER BY ord) orders
           FROM chem_comp_bond GROUP BY comp_id) b USING (comp_id);
```

On the CCD of 2026-02-28 this builds all 49,612 components that have atoms
(214 marked `over_valence`; 215 with `zchem.strict_input = on`) and gives
exactly the molecules of `zchem ccd --lenient`; the statement takes about 6
seconds (Apple M-series, two parallel workers).

## Operators

| Operator | Meaning |
| --- | --- |
| `mol @> mol`, `mol <@ mol` | left contains right, left is contained in right |
| `mol @> qmol`, `qmol <@ mol` | the molecule matches the SMARTS |
| `mol = mol`, `<`, `>` ... | same canonical SMILES; an order for sorting, `GROUP BY`, unique indexes |
| `bfp % bfp` | Tanimoto similarity at least `zchem.tanimoto_threshold` (0.5) |
| `bfp # bfp` | Dice similarity at least `zchem.dice_threshold` (0.5) |
| `bfp <%> bfp`, `bfp <#> bfp` | Tanimoto and Dice distance, for `ORDER BY ... LIMIT` |
| `tfp % tfp`, `tfp # tfp`, `tfp <%> tfp`, `tfp <#> tfp` | the same for typed fingerprints; an error when the two differ in kind, parameter or size |

A molecule on the right of `@>` is matched the way RDKit matches a molecule
used as a pattern. Stereochemistry of the pattern counts only with
`SET zchem.do_chiral_sss = on`.

## Functions

- Conversion: `mol_from_smiles`, `try_mol_from_smiles`,
  `mol_from_rdkit_smiles` (SMILES written by RDKit), `mol_from_ccd`,
  `try_mol_from_ccd` (CCD components), `mol_warnings`, `mol_to_smiles(mol,
  canonical, isomeric)`, `mol_from_ctab`, `try_mol_from_ctab`,
  `mol_to_ctab(mol, v3000)`, `mol_embed(mol, seed)` (a 3D conformer with
  explicit hydrogens as a Mol block), `mol_to_svg(mol [, qmol | mol])` (a drawing,
  with the atoms a pattern matches marked), `qmol_from_smarts`, `is_valid_smiles`,
  `is_valid_ctab`, `is_valid_smarts`
- Standardization: `mol_fragments(mol)` (one row per connected component),
  `mol_largest_fragment(mol, prefer_organic, heavy_atoms_only)`, `mol_uncharge(mol, force)`, `mol_normalize(mol)`, `mol_charge_parent(mol)`,
  `mol_remove_stereo`, `mol_remove_isotopes`; RDKit's clean-up and its steps
  (`mol_cleanup`, `mol_disconnect_metals`, `mol_reionize`, `mol_remove_fragments`),
  its parents (`mol_parent(mol, kind, skip_standardize)` with kind `fragment`,
  `charge`, `isotope`, `stereo`, `tautomer` or `super`) and tautomers
  (`mol_canonical_tautomer(mol)`, `mol_tautomers(mol)` with one row each). A unique index on
  `mol_charge_parent(m)` treats salt forms and charge states of one compound
  as the same entry
- Maximum common substructure: `mol_mcs(mol, mol, ...)` returns it as SMARTS
  (cast to `qmol` to search with it), with RDKit's `FindMCS` options as
  named arguments
- Reactions: `mol_react(mol, reaction)` and `mol_react(mol, mol, reaction)`
  return one row per product for a reaction SMARTS; `is_valid_reaction`
- Search: `substruct(mol, mol | qmol)`, `substruct_count(mol, mol | qmol)`
- Stereo: `mol_cip(mol)`, CIP descriptors as text (`2:S 4-5:E`)
- Descriptors: `mol_amw`, `mol_exactmw`, `mol_formula`, `mol_logp`, `mol_mr`
  (Crippen), `mol_tpsa`, `mol_hba`, `mol_hbd`, `mol_numatoms`,
  `mol_numheavyatoms`, `mol_numheteroatoms`, `mol_numrotatablebonds`,
  `mol_numrings`, `mol_numaromaticrings`, `mol_fractioncsp3`,
  `mol_formal_charge`, `mol_numstereocenters`,
  `mol_numunspecifiedstereocenters`
- mordred: `mol_mordred(mol)` returns the 1,613 2D descriptors of mordred as
  an array parallel to `mordred_names()`; `mol_mordred(mol, name)` one of them
- Scaffolds: `mol_murckoscaffold(mol, generic)`; `mol_scaffold_tree(mol)`
  returns one row per level of the scaffold tree, from the Murcko scaffold
  down to one ring
- Fragments: `mol_brics(mol)`, the BRICS fragments as an array of SMILES
- Structural alerts: `mol_filter_matches(mol, catalog)` returns the entries of
  RDKit's filter catalogs that match, as `SET: entry`; the catalog is
  `PAINS` (the default), `BRENK`, `NIH`, `ZINC`, `CHEMBL`, `ALL` or one set
  (`PAINS_A`, `ChEMBL23_Glaxo`, ...)
- Hashes: `mol_molhash(mol, function)` with the names of RDKit's `rdMolHash`
  (`HetAtomTautomer`, `MurckoScaffold`, `AnonymousGraph`, ...): an expression
  index on it finds tautomers or scaffold classes
- Stereoisomers: `mol_stereoisomers(mol, max_isomers)`, one row per isomer of
  the centres and double bonds that are not set (64 at most by default,
  1024 at most)
- More descriptors: `mol_qed`, `mol_labuteasa`, `mol_balabanj`, `mol_bertzct`,
  `mol_hallkieralpha`, `mol_kappa1` to `mol_kappa3`, `mol_numspiroatoms`,
  `mol_numbridgeheadatoms`, `mol_numamidebonds`, `mol_sascore` (Ertl's
  synthetic accessibility score)
- Fingerprints: `featmorganbv_fp(mol, radius, nbits)`, `atompairbv_fp(mol,
  nbits)`, `torsionbv_fp(mol, nbits)`, `morganbv_fp(mol, radius, nbits)`, `rdkit_fp(mol, max_path,
  nbits)`, `pattern_fp(mol, nbits)`, `maccs_fp(mol)`, `bfp_size`,
  `bfp_popcount`, `tanimoto_sml`, `dice_sml`, `tanimoto_dist`, `dice_dist`
- `zchem_version()`

### Fingerprint sizes

A `bfp` holds the bytes of a fingerprint and nothing else: neither which
kind it is nor how many bits it has. `bfp_size` is the stored size, a
multiple of 8. The sizes the hashed fingerprints accept are multiples of 8,
so only `maccs_fp` differs: its 167 keys take 21 bytes and `bfp_size` says
168, as `bfp_size` of RDKit's cartridge does (the C and Python interfaces,
which keep the count, say 167). Bit 167 is never set, so no count and no
similarity changes.

The similarity functions, the operators and the GiST index refuse
fingerprints of different stored sizes. That is a check of lengths, not of
kinds: `maccs_fp` and a 168-bit `morganbv_fp` are compared without an
error, as `morganbv_fp` and `pattern_fp` of 2048 bits are, and the number
means nothing. Keep one kind and one size per column, or use `tfp`.

### Typed fingerprints

A `tfp` is a fingerprint that says what it is: the kind (`morgan`,
`featmorgan`, `rdkit`, `pattern`, `maccs`, `atompair`, `torsion`), the
radius or the longest path for the kinds that have one, and the number of
bits, in 8 bytes before the bits.

| `tfp` | `bfp` with the same bits |
| --- | --- |
| `morgan_tfp(mol, radius, nbits)` | `morganbv_fp` |
| `featmorgan_tfp(mol, radius, nbits)` | `featmorganbv_fp` |
| `rdkit_tfp(mol, max_path, nbits)` | `rdkit_fp` |
| `pattern_tfp(mol, nbits)` | `pattern_fp` |
| `atompair_tfp(mol, nbits)` | `atompairbv_fp` |
| `torsion_tfp(mol, nbits)` | `torsionbv_fp` |
| `maccs_tfp(mol)` | `maccs_fp` |

- `tfp_size` (167 for MACCS keys), `tfp_kind`, `tfp_param` (NULL for a
  kind without a parameter), `tfp_popcount`
- `tanimoto_sml`, `dice_sml`, `tanimoto_dist`, `dice_dist` and the
  operators `%`, `#`, `<%>`, `<#>`: as for `bfp`, and an error when the two
  fingerprints differ in kind, parameter or size
  (`fingerprints differ (maccs(167) and morgan(2,168))`)
- `=`, ordering and hashing compare the header first, then the bits:
  fingerprints of one kind, parameter and size sort together (the order
  between two headers is that of their bytes, not of the numbers)
- `fp::bfp` gives the bytes alone. `tfp_from_bfp(bfp, kind, param)` names a
  `bfp` a table already has, without computing it again:
  `tfp_from_bfp(fp, 'morgan', 2)`, `tfp_from_bfp(fp, 'maccs')`. Nothing can
  check that the name is true
- The text form is the call and the bytes in hexadecimal
  (`pattern(16):ff01`, `morgan(2,2048):...`); input that contradicts itself
  (bytes that do not fit the number of bits, bits set beyond it, MACCS keys
  of another size) is refused, and so is a radius, a longest path or a
  number of bits that the functions above do not accept

## Indexes

- `USING gist (mol_column)` serves `@>`, `<@` and `=` between molecules.
  Each row is indexed by a 2048-bit signature (RDKit's pattern fingerprint)
  and every candidate is checked again, so the index never changes an
  answer. A `qmol` is screened by what the SMARTS fixes: its graph, and the
  elements and bond orders written as such. `c1ccccc1C(=O)[OH]` narrows the
  scan almost like the molecule would; `[!#6]~*` narrows nothing and is
  checked against every row.
- `USING gist (bfp_column)` serves `%`, `#` and nearest-neighbour ordering
  by `<%>` and `<#>`. All fingerprints in one index must have the same size.
  The index only notices another size once it has more than one page, at a
  page split or a search; a `CHECK (bfp_size(fp) = 2048)` on the column
  refuses it at once.
- `USING gist (tfp_column)` serves the same for typed fingerprints. An
  index holds one kind, parameter and size, the one its operator class
  option `fingerprint` names in the text form of a `tfp` without the bits,
  and refuses every other fingerprint, whatever its own size; what it is
  searched for must be the same. Without the option that is
  `morgan(2,2048)`, what `morgan_tfp(mol)` makes:

  ```sql
  CREATE INDEX ON fps USING gist (fp);                                            -- morgan(2,2048)
  CREATE INDEX ON keys USING gist (fp gist_tfp_ops (fingerprint = 'maccs(167)'));
  ```

  A column with several kinds takes one partial index per kind
  (`... WHERE tfp_kind(fp) = 'maccs'`, and the same condition in the
  search).
- `mol` also has btree and hash operator classes (primary keys, unique
  indexes, `DISTINCT`, hash joins).

## Tests

```bash
cd pg
pixi run test                 # PostgreSQL 18 from conda-forge, throw-away cluster in work/pgtest
./test/run.sh --accept        # after a deliberate change: rewrite test/expected, then review the diff
```

`test/sql/index.sql` checks on the CCD sample of the library's golden test
that index scans return exactly what sequential scans return.
`test/ccd_check.sql` does the same on a whole corpus and prints timings:

```bash
pixi run -- ./test/run.sh --keep psql -X -v file=$PWD/../work/ccd_openeye.smi -f test/ccd_check.sql
```

On the 49,318 CCD molecules zchem's strict reading accepts (Apple M-series, one core): parse
and store 0.9 s, substructure index 3.4 s (31 MB), 300 molecule patterns
against all rows 100 s sequentially and 2.3 s through the index, 200
similarity searches 1.0 s sequentially and 0.5 s through the index; all
`mismatch` counts 0. With `-v smarts_file=FILE` the SMARTS of that file are
run as well: the 1,037 patterns zchem reads from RDKit's PAINS, fragment
and functional-group collections take 395 s sequentially and 79 s through
the index, with the same 1,093,224 hits.

## Design

`src/zchem_pg.c` is everything that touches the server: argument handling,
error reports, settings, the GiST support functions. `src/glue.zig` is the
chemistry, behind functions that take bytes and return a status. The split
is deliberate: PostgreSQL raises errors with `longjmp`, which must not
unwind through Zig code, so the Zig side never calls the server and the C
side raises every error.

The one exception is memory: `glue.zig` allocates from the `zchem` memory
context through `zpg_mem_alloc` and `zpg_mem_free` in `zchem_pg.c`, which
are written never to raise (`MCXT_ALLOC_NO_OOM`, and sizes the server would
refuse are refused first), so out of memory is an ordinary Zig error.

Per-backend caches in `glue.zig` keep the compiled pattern of the running
scan, the last canonical SMILES used for comparisons, and the compiled
fingerprint and Crippen tables.

## Limits

- A `mol` is dumped as SMILES with its enhanced stereo groups. Coordinates
  are kept in the stored value (`mol_to_ctab`, `mol_to_cxsmiles`) and by the
  binary protocol (`COPY ... WITH (FORMAT binary)`), but not by a plain-text
  `pg_dump`; keep `mol_to_cxsmiles(m)` in a text column if they matter.
- Long searches poll the server's interrupt flag, so `statement_timeout`
  and query cancel work inside a substructure match and a signature
  computation. Every other function that works on a stored molecule ends
  at an interrupt the next time it asks for working memory, which is often
  enough in practice (the subgraph counts of `mol_mordred` on an atom with
  a hundred neighbours would otherwise never end): the call is given up as
  if memory had run out, the interrupt is served, and if that was not a
  cancel the call is made again. The input functions are not covered.
  zchem's own limits on large input apply (see
  `docs/rdkit-differences.md`).
- Sizes are bounded so that recursion cannot exhaust the stack: a pattern
  has at most 4,096 atoms, a SMARTS 32,768 characters, 32 levels of `$(`
  and 1,024 terms per bracket. `substruct_count` counts up to 1,000. A
  Morgan fingerprint may use 1 GB of working memory, which only a lattice
  or cage of tens of thousands of atoms at a large radius reaches (a chain
  of 100,000 atoms at radius 32 takes 150 MB).
- btree entries are limited to about 2.7 kB by PostgreSQL, so a primary key
  or unique index on a `mol` column fails for molecules beyond roughly 350
  heavy atoms. Use `CREATE UNIQUE INDEX ON t (md5(m::text))` there.
- Equality, ordering and hashing of `mol` go through the canonical SMILES.
  After an upgrade of the extension that changes canonical SMILES, btree
  and hash indexes on `mol` columns must be rebuilt (`REINDEX`), as after a
  collation change.
- The chemistry code's memory (its caches and the working memory of each
  call) is a memory context of its own, `zchem`, under `TopMemoryContext`:
  `SELECT * FROM pg_backend_memory_contexts WHERE name = 'zchem'` shows
  what a session holds. Its allocations never raise; when memory runs out
  the function fails with "out of memory". After a first call it holds
  some tens of kilobytes, after mordred descriptors about 3 MB, and it does not grow
  with the number of rows.
- The stored form carries a version number, and a library refuses values
  of any other version ("stored molecule is damaged or was written by
  another version of zchem"), `m::text` included. A later version of the
  extension that changes the form therefore cannot convert values in
  place unless it says it still reads the old form; plan for a dump with
  the old version and a restore with the new one (the values are read
  again from SMILES, see the first point above), or keep
  `mol_to_cxsmiles(m)` in a text column and rebuild the `mol` column from
  it after the upgrade.
- Not there yet: tautomer-insensitive search,
  count fingerprints (`sfp`), molecule aggregates such as an MCS.
