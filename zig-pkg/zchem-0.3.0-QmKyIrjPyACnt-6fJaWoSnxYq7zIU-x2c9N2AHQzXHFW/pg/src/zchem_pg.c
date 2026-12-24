/*
 * PostgreSQL extension for zchem: molecule, pattern and fingerprint types,
 * substructure and similarity operators, and GiST support for both.
 *
 * Everything that talks to the server lives here. The chemistry is in Zig
 * (glue.zig) behind functions that take bytes and return a status, so that
 * no PostgreSQL error unwinds through Zig code.
 */

#include "postgres.h"

#include <math.h>

#include "access/gist.h"
#include "access/reloptions.h"
#include "access/stratnum.h"
#include "fmgr.h"
#include "funcapi.h"
#include "libpq/pqformat.h"
#include "miscadmin.h"
#include "nodes/miscnodes.h"
#include "port/pg_bitutils.h"
#include "catalog/pg_type.h"
#include "utils/array.h"
#include "utils/builtins.h"
#include "utils/guc.h"
#include "utils/memutils.h"
#include "varatt.h"

#ifdef PG_MODULE_MAGIC_EXT
PG_MODULE_MAGIC_EXT(.name = "zchem", .version = "0.3.0");
#else
PG_MODULE_MAGIC;
#endif

#ifndef pg_noreturn
#define pg_noreturn pg_attribute_noreturn()
#endif

/* --- glue.zig ----------------------------------------------------------- */

typedef struct ZBytes
{
	const uint8 *ptr;
	size_t		len;
} ZBytes;

enum
{
	ZPG_OK = 0,
	ZPG_INVALID_INPUT = 1,
	ZPG_OUT_OF_MEMORY = 2,
	ZPG_CORRUPT = 3,
	ZPG_UNSUPPORTED = 4,
	ZPG_INTERRUPTED = 5,
};

enum
{
	ZPG_QUERY_MOL = 0,
	ZPG_QUERY_SMARTS = 1,
};

extern void zpg_error(ZBytes *out);
extern void zpg_version(ZBytes *out);
extern size_t zpg_signature_bytes(void);
extern int	zpg_mol_from_smiles(const char *text, size_t len, int strict, ZBytes *out);
extern int	zpg_mol_from_rdkit_smiles(const char *text, size_t len, int strict, ZBytes *out);
extern int	zpg_mol_from_ccd(const char *text, size_t len, int strict, ZBytes *out);
extern int	zpg_mol_warnings(const uint8 *mol, size_t len, uint32 *out);
extern int	zpg_mol_fragments(const uint8 *mol, size_t len, uint32 *count, ZBytes *out);
extern int	zpg_mol_tautomers(const uint8 *mol, size_t len, uint32 *count, ZBytes *out);
extern int	zpg_mol_cip(const uint8 *mol, size_t len, ZBytes *out);
extern int	zpg_mol_brics(const uint8 *mol, size_t len, uint32 *count, ZBytes *out);
extern int	zpg_mol_filter_matches(const uint8 *mol, size_t len, const char *name, size_t name_len,
								   int interruptible, uint32 *count, ZBytes *out);
extern int	zpg_mol_molhash(const uint8 *mol, size_t len, const char *name, size_t name_len, ZBytes *out);
extern int	zpg_mol_stereoisomers(const uint8 *mol, size_t len, int max, uint32 *count, ZBytes *out);
extern int	zpg_mol_scaffold_tree(const uint8 *mol, size_t len, uint32 *count, ZBytes *out);
extern int	zpg_mol_from_ctab(const char *text, size_t len, int strict, ZBytes *out);

/* Columns of a component's atom and bond tables (glue.zig's TextColumn and
 * NumberColumn): one entry per row, NULL text or present = false for SQL
 * NULL. */
typedef struct ZTextColumn
{
	const char **ptr;
	const size_t *lens;
} ZTextColumn;

typedef struct ZIntColumn
{
	const int32 *values;
	const bool *present;
} ZIntColumn;

typedef struct ZFloatColumn
{
	const double *values;
	const bool *present;
} ZFloatColumn;

extern int	zpg_mol_from_ccd_columns(size_t n_atoms, ZTextColumn atom_id, ZTextColumn type_symbol,
									 const ZIntColumn *charge, const ZFloatColumn *ideal,
									 const ZFloatColumn *model, size_t n_bonds,
									 ZTextColumn bond_atom_1, ZTextColumn bond_atom_2,
									 ZTextColumn value_order, int strict, ZBytes *out);
extern int	zpg_mol_to_smiles(const uint8 *mol, size_t len, int canonical, int isomeric, int cx, ZBytes *out);
extern int	zpg_reaction_check(const char *text, size_t len, uint32 *n_reactants);
extern int	zpg_react(const char *text, size_t text_len, const uint8 *a, size_t a_len,
					  const uint8 *b, size_t b_len, uint32 *count, ZBytes *out);
extern int	zpg_mol_to_ctab(const uint8 *mol, size_t len, int v3000, ZBytes *out);
extern int	zpg_mol_mcs(const uint8 *a, size_t a_len, const uint8 *b, size_t b_len, int flags,
						int interruptible, ZBytes *out);
extern int	zpg_mol_embed(const uint8 *mol, size_t len, uint64 seed, ZBytes *out);
extern int	zpg_mol_to_svg(const uint8 *mol, size_t len, const uint8 *query, size_t query_len, int kind, ZBytes *out);
extern int	zpg_smarts_check(const char *text, size_t len);
extern int	zpg_mol_counts(const uint8 *mol, size_t len, uint32 *atoms, uint32 *bonds);
extern int	zpg_substruct(const uint8 *mol, size_t mol_len, const uint8 *query, size_t query_len,
						  int kind, int use_chirality, int count_mode, int interruptible, int *out);
extern int	zpg_mol_signature(const uint8 *mol, size_t len, int interruptible, ZBytes *out);
extern int	zpg_query_signature(const uint8 *query, size_t len, int kind, int interruptible, ZBytes *out);
extern int	zpg_mol_cmp(const uint8 *a, size_t a_len, const uint8 *b, size_t b_len, int *out);
extern int	zpg_mol_hash(const uint8 *mol, size_t len, uint32 *out);
extern int	zpg_descriptor(const uint8 *mol, size_t len, int which, double *out);
extern size_t zpg_mordred_count(void);
extern void zpg_mordred_name(size_t index, ZBytes *out);
extern int	zpg_mol_mordred(const uint8 *mol, size_t len, ZBytes *out);
extern int	zpg_standardize(const uint8 *mol, size_t len, int which, int flags, ZBytes *out);
extern int	zpg_mol_formula(const uint8 *mol, size_t len, ZBytes *out);
extern int	zpg_fingerprint(const uint8 *mol, size_t len, int kind, int param, int n_bits,
							int interruptible, ZBytes *out);

/* Lets a call be abandoned when an interrupt is pending: see ZPG_CHECK. */
extern void zpg_watch(int on);
extern int	zpg_watch_end(void);

/* Polled by long searches in the glue. */
bool		zpg_interrupt_pending(void);

bool
zpg_interrupt_pending(void)
{
	return InterruptPending;
}

/* --- settings ----------------------------------------------------------- */

static bool zchem_do_chiral_sss = false;
static bool zchem_strict_input = false;
static double zchem_tanimoto_threshold = 0.5;
static double zchem_dice_threshold = 0.5;

/* --- memory for the glue ---------------------------------------------- */

/*
 * Everything the Zig side allocates, its caches and the scratch memory of
 * each call, comes from this context: it shows up in
 * pg_backend_memory_contexts and pg_log_backend_memory_contexts, and counts
 * towards the backend's memory like the server's own.
 */
static MemoryContext zchem_memory = NULL;

void	   *zpg_mem_alloc(size_t size, size_t alignment);
void		zpg_mem_free(void *ptr);

/*
 * Called by Zig, so it must never raise. With MCXT_ALLOC_NO_OOM an
 * allocation returns NULL when memory runs out; the one check that still
 * raises is on the request size, so sizes it would refuse are refused here
 * first. MCXT_ALLOC_HUGE lifts the 1 GB limit of ordinary requests.
 */
void *
zpg_mem_alloc(size_t size, size_t alignment)
{
	const int	flags = MCXT_ALLOC_HUGE | MCXT_ALLOC_NO_OOM;

	if (size == 0)
		size = 1;
	/* MemoryContextAllocAligned asks for up to alignment + 1 extra bytes. */
	if (alignment > MaxAllocHugeSize / 2 || size > MaxAllocHugeSize - alignment - 1)
		return NULL;
	if (alignment <= MAXIMUM_ALIGNOF)
		return MemoryContextAllocExtended(zchem_memory, size, flags);
	return MemoryContextAllocAligned(zchem_memory, size, alignment, flags);
}

/* pfree raises only on a pointer it did not hand out: a bug, like a panic. */
void
zpg_mem_free(void *ptr)
{
	pfree(ptr);
}

void		_PG_init(void);

void
_PG_init(void)
{
	zchem_memory = AllocSetContextCreate(TopMemoryContext, "zchem", ALLOCSET_DEFAULT_SIZES);
	DefineCustomBoolVariable("zchem.do_chiral_sss",
							 "Substructure search takes the stereochemistry of the pattern into account.",
							 NULL,
							 &zchem_do_chiral_sss,
							 false,
							 PGC_USERSET, 0, NULL, NULL, NULL);
	DefineCustomBoolVariable("zchem.strict_input",
							 "Molecules that fail the valence and aromaticity checks are refused.",
							 "Off: they are kept as written and their atoms marked (mol_warnings). "
							 "Syntax errors are refused either way.",
							 &zchem_strict_input,
							 false,
							 PGC_USERSET, 0, NULL, NULL, NULL);
	DefineCustomRealVariable("zchem.tanimoto_threshold",
							 "Lowest Tanimoto similarity the % operator accepts.",
							 NULL,
							 &zchem_tanimoto_threshold,
							 0.5, 0.0, 1.0,
							 PGC_USERSET, 0, NULL, NULL, NULL);
	DefineCustomRealVariable("zchem.dice_threshold",
							 "Lowest Dice similarity the # operator accepts.",
							 NULL,
							 &zchem_dice_threshold,
							 0.5, 0.0, 1.0,
							 PGC_USERSET, 0, NULL, NULL, NULL);
	MarkGUCPrefixReserved("zchem");
}

/* --- helpers ------------------------------------------------------------ */

static int
status_errcode(int status)
{
	switch (status)
	{
		case ZPG_INVALID_INPUT:
			return ERRCODE_INVALID_TEXT_REPRESENTATION;
		case ZPG_OUT_OF_MEMORY:
			return ERRCODE_OUT_OF_MEMORY;
		case ZPG_CORRUPT:
			return ERRCODE_DATA_CORRUPTED;
		case ZPG_UNSUPPORTED:
			return ERRCODE_FEATURE_NOT_SUPPORTED;
		default:
			return ERRCODE_INTERNAL_ERROR;
	}
}

static pg_noreturn void
zpg_raise(int status)
{
	ZBytes		msg;

	zpg_error(&msg);
	ereport(ERROR,
			(errcode(status_errcode(status)),
			 errmsg("%.*s", (int) msg.len, (const char *) msg.ptr)));
}

/* Called by the Zig panic handler: see glue.zig. */
pg_noreturn void zpg_panic(const char *message, size_t len);

void
zpg_panic(const char *message, size_t len)
{
	ereport(FATAL,
			(errcode(ERRCODE_INTERNAL_ERROR),
			 errmsg("internal error in zchem: %.*s", (int) len, message),
			 errhint("This is a bug in zchem. The session was closed; other sessions are not affected.")));
	abort();
}

/*
 * Runs a glue call that gives up when the server has an interrupt pending.
 * The interrupt is handled here, outside Zig: a cancel or a termination
 * does not return; anything else (a configuration reload, say) does, and
 * the call starts over. `call` may use the variable `interruptible`, which
 * is cleared when interrupts are held off, so that the call can finish.
 *
 * A call gives up in one of two ways: a search that polls the flag returns
 * ZPG_INTERRUPTED, and any other work is refused its scratch memory while
 * the glue is watched (zpg_watch in glue.zig), whatever it then returns.
 */
#define ZPG_CHECK_INTERRUPTIBLE(call) \
	do { \
		int interruptible = INTERRUPTS_CAN_BE_PROCESSED() ? 1 : 0; \
		for (;;) \
		{ \
			int zpg_status_; \
			zpg_watch(interruptible); \
			zpg_status_ = (call); \
			if (zpg_watch_end()) \
				zpg_status_ = ZPG_INTERRUPTED; \
			if (zpg_status_ == ZPG_OK) \
				break; \
			if (zpg_status_ != ZPG_INTERRUPTED) \
				zpg_raise(zpg_status_); \
			CHECK_FOR_INTERRUPTS(); \
			if (InterruptPending) \
				interruptible = 0; \
		} \
	} while (0)

/* Every glue call can be abandoned that way. */
#define ZPG_CHECK(call) ZPG_CHECK_INTERRUPTIBLE(call)

/* Copies a result of the glue into a varlena in the current context. */
static struct varlena *
to_varlena(ZBytes bytes)
{
	struct varlena *out;

	if (bytes.len > MaxAllocSize - VARHDRSZ)
		ereport(ERROR,
				(errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
				 errmsg("value is too large")));
	out = (struct varlena *) palloc(VARHDRSZ + bytes.len);
	SET_VARSIZE(out, VARHDRSZ + bytes.len);
	if (bytes.len > 0)
		memcpy(VARDATA(out), bytes.ptr, bytes.len);
	return out;
}

static char *
to_cstring(ZBytes bytes)
{
	char	   *out = (char *) palloc(bytes.len + 1);

	if (bytes.len > 0)
		memcpy(out, bytes.ptr, bytes.len);
	out[bytes.len] = '\0';
	return out;
}

#define ARG_VARLENA(n)	((struct varlena *) PG_DETOAST_DATUM_PACKED(PG_GETARG_DATUM(n)))
#define V_DATA(v)		((const uint8 *) VARDATA_ANY(v))
#define V_LEN(v)		((size_t) VARSIZE_ANY_EXHDR(v))

/* --- mol: input and output ---------------------------------------------- */

typedef int (*MolReader) (const char *text, size_t len, int strict, ZBytes *out);

/*
 * Reads a molecule. Text that is not a valid molecule is a soft error when
 * the caller asked for one (pg_input_is_valid), NULL when `null_on_invalid`,
 * and an error otherwise.
 */
static bool
read_mol(FunctionCallInfo fcinfo, MolReader reader, const char *text, size_t len,
		 bool null_on_invalid, Datum *result)
{
	ZBytes		out;
	int			status = reader(text, len, zchem_strict_input, &out);

	if (status == ZPG_INVALID_INPUT)
	{
		ZBytes		msg;

		if (null_on_invalid)
			return false;
		zpg_error(&msg);
		errsave(fcinfo->context,
				(errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
				 errmsg("%.*s", (int) msg.len, (const char *) msg.ptr)));
		return false;
	}
	if (status != ZPG_OK)
		zpg_raise(status);
	*result = PointerGetDatum(to_varlena(out));
	return true;
}

PG_FUNCTION_INFO_V1(mol_in);
Datum
mol_in(PG_FUNCTION_ARGS)
{
	char	   *text = PG_GETARG_CSTRING(0);
	Datum		result;

	if (!read_mol(fcinfo, zpg_mol_from_smiles, text, strlen(text), false, &result))
		PG_RETURN_NULL();
	PG_RETURN_DATUM(result);
}

PG_FUNCTION_INFO_V1(mol_out);
Datum
mol_out(PG_FUNCTION_ARGS)
{
	struct varlena *mol = ARG_VARLENA(0);
	ZBytes		out;

	/* Stereo groups are part of the molecule; coordinates are not shown. */
	ZPG_CHECK(zpg_mol_to_smiles(V_DATA(mol), V_LEN(mol), 1, 1, 1, &out));
	PG_RETURN_CSTRING(to_cstring(out));
}

/* The binary protocol carries SMILES too: stored bytes are never taken
 * from a client. */
PG_FUNCTION_INFO_V1(mol_recv);
Datum
mol_recv(PG_FUNCTION_ARGS)
{
	StringInfo	buf = (StringInfo) PG_GETARG_POINTER(0);
	int			len;
	char	   *text = pq_getmsgtext(buf, buf->len - buf->cursor, &len);
	Datum		result;

	if (!read_mol(fcinfo, zpg_mol_from_smiles, text, len, false, &result))
		PG_RETURN_NULL();
	PG_RETURN_DATUM(result);
}

PG_FUNCTION_INFO_V1(mol_send);
Datum
mol_send(PG_FUNCTION_ARGS)
{
	struct varlena *mol = ARG_VARLENA(0);
	ZBytes		out;
	StringInfoData buf;

	/* The binary protocol is lossless: coordinates travel too. */
	ZPG_CHECK(zpg_mol_to_smiles(V_DATA(mol), V_LEN(mol), 1, 1, 2, &out));
	pq_begintypsend(&buf);
	pq_sendtext(&buf, (const char *) out.ptr, (int) out.len);
	PG_RETURN_BYTEA_P(pq_endtypsend(&buf));
}

PG_FUNCTION_INFO_V1(mol_from_smiles);
Datum
mol_from_smiles(PG_FUNCTION_ARGS)
{
	text	   *input = PG_GETARG_TEXT_PP(0);
	Datum		result;

	if (!read_mol(fcinfo, zpg_mol_from_smiles, VARDATA_ANY(input), VARSIZE_ANY_EXHDR(input), false, &result))
		PG_RETURN_NULL();
	PG_RETURN_DATUM(result);
}

PG_FUNCTION_INFO_V1(try_mol_from_smiles);
Datum
try_mol_from_smiles(PG_FUNCTION_ARGS)
{
	text	   *input = PG_GETARG_TEXT_PP(0);
	Datum		result;

	if (!read_mol(fcinfo, zpg_mol_from_smiles, VARDATA_ANY(input), VARSIZE_ANY_EXHDR(input), true, &result))
		PG_RETURN_NULL();
	PG_RETURN_DATUM(result);
}

PG_FUNCTION_INFO_V1(mol_from_rdkit_smiles);
Datum
mol_from_rdkit_smiles(PG_FUNCTION_ARGS)
{
	text	   *input = PG_GETARG_TEXT_PP(0);
	Datum		result;

	if (!read_mol(fcinfo, zpg_mol_from_rdkit_smiles, VARDATA_ANY(input), VARSIZE_ANY_EXHDR(input), false, &result))
		PG_RETURN_NULL();
	PG_RETURN_DATUM(result);
}

PG_FUNCTION_INFO_V1(mol_from_ctab);
Datum
mol_from_ctab(PG_FUNCTION_ARGS)
{
	text	   *input = PG_GETARG_TEXT_PP(0);
	Datum		result;

	if (!read_mol(fcinfo, zpg_mol_from_ctab, VARDATA_ANY(input), VARSIZE_ANY_EXHDR(input), false, &result))
		PG_RETURN_NULL();
	PG_RETURN_DATUM(result);
}

PG_FUNCTION_INFO_V1(try_mol_from_ctab);
Datum
try_mol_from_ctab(PG_FUNCTION_ARGS)
{
	text	   *input = PG_GETARG_TEXT_PP(0);
	Datum		result;

	if (!read_mol(fcinfo, zpg_mol_from_ctab, VARDATA_ANY(input), VARSIZE_ANY_EXHDR(input), true, &result))
		PG_RETURN_NULL();
	PG_RETURN_DATUM(result);
}

PG_FUNCTION_INFO_V1(mol_from_ccd);
Datum
mol_from_ccd(PG_FUNCTION_ARGS)
{
	text	   *input = PG_GETARG_TEXT_PP(0);
	Datum		result;

	if (!read_mol(fcinfo, zpg_mol_from_ccd, VARDATA_ANY(input), VARSIZE_ANY_EXHDR(input), false, &result))
		PG_RETURN_NULL();
	PG_RETURN_DATUM(result);
}

PG_FUNCTION_INFO_V1(try_mol_from_ccd);
Datum
try_mol_from_ccd(PG_FUNCTION_ARGS)
{
	text	   *input = PG_GETARG_TEXT_PP(0);
	Datum		result;

	if (!read_mol(fcinfo, zpg_mol_from_ccd, VARDATA_ANY(input), VARSIZE_ANY_EXHDR(input), true, &result))
		PG_RETURN_NULL();
	PG_RETURN_DATUM(result);
}

/*
 * A column argument of mol_from_ccd_columns. A NULL argument is an absent
 * column (n = -1); otherwise the array is flattened, and its length must be
 * `expected` when that is not -1.
 */
static int
column_arg(FunctionCallInfo fcinfo, int arg, Oid type, const char *name, int expected,
		   const char *against, Datum **values, bool **nulls)
{
	ArrayType  *arr;
	int			n;

	if (PG_ARGISNULL(arg))
	{
		*values = NULL;
		*nulls = NULL;
		return -1;
	}
	arr = PG_GETARG_ARRAYTYPE_P(arg);
	if (ARR_ELEMTYPE(arr) != type)
		ereport(ERROR, (errcode(ERRCODE_DATATYPE_MISMATCH),
						errmsg("%s has the wrong element type", name)));
	deconstruct_array_builtin(arr, type, values, nulls, &n);
	if (expected >= 0 && n != expected)
		ereport(ERROR, (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
						errmsg("%s has %d entries and %s %d", name, n, against, expected)));
	return n;
}

static ZTextColumn
text_column(Datum *values, bool *nulls, int n)
{
	ZTextColumn col;
	const char **ptr = palloc0(sizeof(char *) * Max(n, 1));
	size_t	   *lens = palloc0(sizeof(size_t) * Max(n, 1));

	for (int i = 0; i < n; i++)
	{
		if (nulls[i])
			continue;
		ptr[i] = VARDATA_ANY(DatumGetPointer(values[i]));
		lens[i] = VARSIZE_ANY_EXHDR(DatumGetPointer(values[i]));
	}
	col.ptr = ptr;
	col.lens = lens;
	return col;
}

static ZFloatColumn
float_column(Datum *values, bool *nulls, int n)
{
	ZFloatColumn col;
	double	   *v = palloc0(sizeof(double) * Max(n, 1));
	bool	   *present = palloc0(sizeof(bool) * Max(n, 1));

	for (int i = 0; i < n; i++)
	{
		present[i] = !nulls[i];
		if (!nulls[i])
			v[i] = DatumGetFloat8(values[i]);
	}
	col.values = v;
	col.present = present;
	return col;
}

/*
 * Reads a set of three coordinate columns starting at argument `arg`: all
 * three, or none.
 */
static bool
coord_columns(FunctionCallInfo fcinfo, int arg, const char *names[3], int n_atoms, ZFloatColumn out[3])
{
	int			given = 0;

	for (int k = 0; k < 3; k++)
		given += !PG_ARGISNULL(arg + k);
	if (given == 0)
		return false;
	if (given != 3)
		ereport(ERROR, (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
						errmsg("%s, %s and %s go together", names[0], names[1], names[2])));
	for (int k = 0; k < 3; k++)
	{
		Datum	   *values;
		bool	   *nulls;

		column_arg(fcinfo, arg + k, FLOAT8OID, names[k], n_atoms, "atom_id", &values, &nulls);
		out[k] = float_column(values, nulls, n_atoms);
	}
	return true;
}

/*
 * mol_from_ccd(atom_id, type_symbol, charge, bond_atom_1, bond_atom_2,
 * value_order, ideal_x, ideal_y, ideal_z, model_x, model_y, model_z): a
 * component from its chem_comp_atom and chem_comp_bond columns. Not
 * STRICT: only atom_id and type_symbol are required.
 */
static Datum
ccd_columns(FunctionCallInfo fcinfo, bool null_on_invalid)
{
	static const char *ideal_names[3] = {"ideal_x", "ideal_y", "ideal_z"};
	static const char *model_names[3] = {"model_x", "model_y", "model_z"};
	Datum	   *values;
	bool	   *nulls;
	int			n_atoms;
	int			n_bonds;
	ZTextColumn atom_id,
				type_symbol,
				bond_atom_1,
				bond_atom_2,
				value_order;
	ZIntColumn	charge;
	bool		has_charge = false;
	ZFloatColumn ideal[3],
				model[3];
	bool		has_ideal,
				has_model;
	ZBytes		out;
	int			status;

	if (PG_ARGISNULL(0) || PG_ARGISNULL(1))
		PG_RETURN_NULL();
	n_atoms = column_arg(fcinfo, 0, TEXTOID, "atom_id", -1, NULL, &values, &nulls);
	atom_id = text_column(values, nulls, n_atoms);
	column_arg(fcinfo, 1, TEXTOID, "type_symbol", n_atoms, "atom_id", &values, &nulls);
	type_symbol = text_column(values, nulls, n_atoms);
	if (column_arg(fcinfo, 2, INT4OID, "charge", n_atoms, "atom_id", &values, &nulls) >= 0)
	{
		int32	   *v = palloc0(sizeof(int32) * Max(n_atoms, 1));
		bool	   *present = palloc0(sizeof(bool) * Max(n_atoms, 1));

		for (int i = 0; i < n_atoms; i++)
		{
			present[i] = !nulls[i];
			if (!nulls[i])
				v[i] = DatumGetInt32(values[i]);
		}
		charge.values = v;
		charge.present = present;
		has_charge = true;
	}
	/*
	 * No bond columns: no bonds. A row with all three bond columns NULL is
	 * no bond either: array_agg over a left join gives one for a component
	 * without bonds.
	 */
	{
		Datum	   *bv[3];
		bool	   *bn[3];
		static const char *bond_names[3] = {"bond_atom_1", "bond_atom_2", "value_order"};
		int			n = column_arg(fcinfo, 3, TEXTOID, bond_names[0], -1, NULL, &bv[0], &bn[0]);
		int			kept = 0;

		for (int k = 1; k < 3; k++)
		{
			if (column_arg(fcinfo, 3 + k, TEXTOID, bond_names[k], Max(n, 0), bond_names[0], &bv[k], &bn[k]) < 0 && n > 0)
				ereport(ERROR, (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
								errmsg("%s is missing", bond_names[k])));
		}
		if (n < 0)
			n = 0;
		for (int i = 0; i < n; i++)
		{
			if (bn[0][i] && bn[1][i] && bn[2][i])
				continue;
			for (int k = 0; k < 3; k++)
			{
				bv[k][kept] = bv[k][i];
				bn[k][kept] = bn[k][i];
			}
			kept++;
		}
		n_bonds = kept;
		bond_atom_1 = text_column(bv[0], bn[0], n_bonds);
		bond_atom_2 = text_column(bv[1], bn[1], n_bonds);
		value_order = text_column(bv[2], bn[2], n_bonds);
	}
	has_ideal = coord_columns(fcinfo, 6, ideal_names, n_atoms, ideal);
	has_model = coord_columns(fcinfo, 9, model_names, n_atoms, model);

	status = zpg_mol_from_ccd_columns(n_atoms, atom_id, type_symbol,
									  has_charge ? &charge : NULL,
									  has_ideal ? ideal : NULL,
									  has_model ? model : NULL,
									  n_bonds, bond_atom_1, bond_atom_2, value_order,
									  zchem_strict_input, &out);
	if (status == ZPG_INVALID_INPUT)
	{
		ZBytes		msg;

		if (null_on_invalid)
			PG_RETURN_NULL();
		zpg_error(&msg);
		ereport(ERROR, (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
						errmsg("%.*s", (int) msg.len, (const char *) msg.ptr)));
	}
	if (status != ZPG_OK)
		zpg_raise(status);
	PG_RETURN_POINTER(to_varlena(out));
}

PG_FUNCTION_INFO_V1(mol_from_ccd_columns);
Datum
mol_from_ccd_columns(PG_FUNCTION_ARGS)
{
	return ccd_columns(fcinfo, false);
}

PG_FUNCTION_INFO_V1(try_mol_from_ccd_columns);
Datum
try_mol_from_ccd_columns(PG_FUNCTION_ARGS)
{
	return ccd_columns(fcinfo, true);
}

/* Bits of zpg_mol_warnings, in order. */
static const char *const warning_names[] = {"over_valence", "not_kekulized", "aromatic_outside_ring"};

PG_FUNCTION_INFO_V1(mol_warnings);
Datum
mol_warnings(PG_FUNCTION_ARGS)
{
	struct varlena *mol = ARG_VARLENA(0);
	uint32		bits;
	Datum		values[lengthof(warning_names)];
	int			n = 0;

	ZPG_CHECK(zpg_mol_warnings(V_DATA(mol), V_LEN(mol), &bits));
	for (int i = 0; i < (int) lengthof(warning_names); i++)
	{
		if (bits & (1u << i))
			values[n++] = CStringGetTextDatum(warning_names[i]);
	}
	PG_RETURN_ARRAYTYPE_P(construct_array_builtin(values, n, TEXTOID));
}

PG_FUNCTION_INFO_V1(mol_to_smiles);
Datum
mol_to_smiles(PG_FUNCTION_ARGS)
{
	struct varlena *mol = ARG_VARLENA(0);
	bool		canonical = PG_GETARG_BOOL(1);
	bool		isomeric = PG_GETARG_BOOL(2);
	ZBytes		out;

	ZPG_CHECK(zpg_mol_to_smiles(V_DATA(mol), V_LEN(mol), canonical, isomeric, 0, &out));
	PG_RETURN_TEXT_P(to_varlena(out));
}

PG_FUNCTION_INFO_V1(mol_to_cxsmiles);
Datum
mol_to_cxsmiles(PG_FUNCTION_ARGS)
{
	struct varlena *mol = ARG_VARLENA(0);
	ZBytes		out;

	ZPG_CHECK(zpg_mol_to_smiles(V_DATA(mol), V_LEN(mol), 1, 1, 2, &out));
	PG_RETURN_TEXT_P(to_varlena(out));
}

PG_FUNCTION_INFO_V1(mol_to_ctab);
Datum
mol_to_ctab(PG_FUNCTION_ARGS)
{
	struct varlena *mol = ARG_VARLENA(0);
	bool		v3000 = PG_GETARG_BOOL(1);
	ZBytes		out;

	ZPG_CHECK(zpg_mol_to_ctab(V_DATA(mol), V_LEN(mol), v3000, &out));
	PG_RETURN_TEXT_P(to_varlena(out));
}

/* mol_mcs(mol, mol, ...): the flags are those of zpg_mol_mcs. */
PG_FUNCTION_INFO_V1(mol_mcs);
Datum
mol_mcs(PG_FUNCTION_ARGS)
{
	struct varlena *a = ARG_VARLENA(0);
	struct varlena *b = ARG_VARLENA(1);
	int			flags = 0;
	ZBytes		out;

	for (int i = 0; i < 6; i++)
		if (PG_GETARG_BOOL(2 + i))
			flags |= 1 << i;
	ZPG_CHECK_INTERRUPTIBLE(zpg_mol_mcs(V_DATA(a), V_LEN(a), V_DATA(b), V_LEN(b), flags, interruptible, &out));
	PG_RETURN_TEXT_P(to_varlena(out));
}

PG_FUNCTION_INFO_V1(mol_embed);
Datum
mol_embed(PG_FUNCTION_ARGS)
{
	struct varlena *mol = ARG_VARLENA(0);
	uint64		seed = (uint64) PG_GETARG_INT64(1);
	ZBytes		out;

	ZPG_CHECK(zpg_mol_embed(V_DATA(mol), V_LEN(mol), seed, &out));
	PG_RETURN_TEXT_P(to_varlena(out));
}

PG_FUNCTION_INFO_V1(mol_to_svg);
Datum
mol_to_svg(PG_FUNCTION_ARGS)
{
	struct varlena *mol = ARG_VARLENA(0);
	ZBytes		out;

	ZPG_CHECK(zpg_mol_to_svg(V_DATA(mol), V_LEN(mol), NULL, 0, 0, &out));
	PG_RETURN_TEXT_P(to_varlena(out));
}

/* mol_to_svg(mol, qmol) and mol_to_svg(mol, mol): the matched atoms marked. */
static Datum
svg_highlighted(FunctionCallInfo fcinfo, int kind)
{
	struct varlena *mol = ARG_VARLENA(0);
	struct varlena *query = ARG_VARLENA(1);
	ZBytes		out;

	ZPG_CHECK(zpg_mol_to_svg(V_DATA(mol), V_LEN(mol), V_DATA(query), V_LEN(query), kind, &out));
	PG_RETURN_TEXT_P(to_varlena(out));
}

PG_FUNCTION_INFO_V1(mol_to_svg_qmol);
Datum
mol_to_svg_qmol(PG_FUNCTION_ARGS)
{
	return svg_highlighted(fcinfo, ZPG_QUERY_SMARTS);
}

PG_FUNCTION_INFO_V1(mol_to_svg_mol);
Datum
mol_to_svg_mol(PG_FUNCTION_ARGS)
{
	return svg_highlighted(fcinfo, ZPG_QUERY_MOL);
}

/* --- qmol: a SMARTS pattern, stored as written -------------------------- */

static bool
read_qmol(FunctionCallInfo fcinfo, const char *text, size_t len, Datum *result)
{
	int			status = zpg_smarts_check(text, len);
	ZBytes		bytes;

	if (status == ZPG_INVALID_INPUT)
	{
		ZBytes		msg;

		zpg_error(&msg);
		errsave(fcinfo->context,
				(errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
				 errmsg("%.*s", (int) msg.len, (const char *) msg.ptr)));
		return false;
	}
	if (status != ZPG_OK)
		zpg_raise(status);
	bytes.ptr = (const uint8 *) text;
	bytes.len = len;
	*result = PointerGetDatum(to_varlena(bytes));
	return true;
}

PG_FUNCTION_INFO_V1(qmol_in);
Datum
qmol_in(PG_FUNCTION_ARGS)
{
	char	   *text = PG_GETARG_CSTRING(0);
	Datum		result;

	if (!read_qmol(fcinfo, text, strlen(text), &result))
		PG_RETURN_NULL();
	PG_RETURN_DATUM(result);
}

PG_FUNCTION_INFO_V1(qmol_out);
Datum
qmol_out(PG_FUNCTION_ARGS)
{
	struct varlena *q = ARG_VARLENA(0);
	ZBytes		bytes = {V_DATA(q), V_LEN(q)};

	PG_RETURN_CSTRING(to_cstring(bytes));
}

PG_FUNCTION_INFO_V1(qmol_recv);
Datum
qmol_recv(PG_FUNCTION_ARGS)
{
	StringInfo	buf = (StringInfo) PG_GETARG_POINTER(0);
	int			len;
	char	   *text = pq_getmsgtext(buf, buf->len - buf->cursor, &len);
	Datum		result;

	if (!read_qmol(fcinfo, text, len, &result))
		PG_RETURN_NULL();
	PG_RETURN_DATUM(result);
}

PG_FUNCTION_INFO_V1(qmol_send);
Datum
qmol_send(PG_FUNCTION_ARGS)
{
	struct varlena *q = ARG_VARLENA(0);
	StringInfoData buf;

	pq_begintypsend(&buf);
	pq_sendtext(&buf, (const char *) V_DATA(q), (int) V_LEN(q));
	PG_RETURN_BYTEA_P(pq_endtypsend(&buf));
}

PG_FUNCTION_INFO_V1(qmol_from_smarts);
Datum
qmol_from_smarts(PG_FUNCTION_ARGS)
{
	text	   *input = PG_GETARG_TEXT_PP(0);
	Datum		result;

	if (!read_qmol(fcinfo, VARDATA_ANY(input), VARSIZE_ANY_EXHDR(input), &result))
		PG_RETURN_NULL();
	PG_RETURN_DATUM(result);
}

PG_FUNCTION_INFO_V1(is_valid_smiles);
Datum
is_valid_smiles(PG_FUNCTION_ARGS)
{
	text	   *input = PG_GETARG_TEXT_PP(0);
	ZBytes		out;
	int			status = zpg_mol_from_smiles(VARDATA_ANY(input), VARSIZE_ANY_EXHDR(input), zchem_strict_input, &out);

	if (status != ZPG_OK && status != ZPG_INVALID_INPUT)
		zpg_raise(status);
	PG_RETURN_BOOL(status == ZPG_OK);
}

PG_FUNCTION_INFO_V1(is_valid_ctab);
Datum
is_valid_ctab(PG_FUNCTION_ARGS)
{
	text	   *input = PG_GETARG_TEXT_PP(0);
	ZBytes		out;
	int			status = zpg_mol_from_ctab(VARDATA_ANY(input), VARSIZE_ANY_EXHDR(input), zchem_strict_input, &out);

	if (status != ZPG_OK && status != ZPG_INVALID_INPUT)
		zpg_raise(status);
	PG_RETURN_BOOL(status == ZPG_OK);
}

PG_FUNCTION_INFO_V1(is_valid_smarts);
Datum
is_valid_smarts(PG_FUNCTION_ARGS)
{
	text	   *input = PG_GETARG_TEXT_PP(0);
	int			status = zpg_smarts_check(VARDATA_ANY(input), VARSIZE_ANY_EXHDR(input));

	if (status != ZPG_OK && status != ZPG_INVALID_INPUT)
		zpg_raise(status);
	PG_RETURN_BOOL(status == ZPG_OK);
}

/* --- substructure search ------------------------------------------------ */

static int
substruct(struct varlena *mol, struct varlena *query, int kind, int count_mode)
{
	int			out;

	ZPG_CHECK_INTERRUPTIBLE(zpg_substruct(V_DATA(mol), V_LEN(mol), V_DATA(query), V_LEN(query),
										  kind, zchem_do_chiral_sss, count_mode, interruptible, &out));
	return out;
}

/* mol @> mol: the left molecule contains the right one. */
PG_FUNCTION_INFO_V1(mol_contains);
Datum
mol_contains(PG_FUNCTION_ARGS)
{
	PG_RETURN_BOOL(substruct(ARG_VARLENA(0), ARG_VARLENA(1), ZPG_QUERY_MOL, 0));
}

/* mol <@ mol */
PG_FUNCTION_INFO_V1(mol_contained);
Datum
mol_contained(PG_FUNCTION_ARGS)
{
	PG_RETURN_BOOL(substruct(ARG_VARLENA(1), ARG_VARLENA(0), ZPG_QUERY_MOL, 0));
}

/* mol @> qmol */
PG_FUNCTION_INFO_V1(mol_contains_qmol);
Datum
mol_contains_qmol(PG_FUNCTION_ARGS)
{
	PG_RETURN_BOOL(substruct(ARG_VARLENA(0), ARG_VARLENA(1), ZPG_QUERY_SMARTS, 0));
}

/* qmol <@ mol */
PG_FUNCTION_INFO_V1(qmol_contained);
Datum
qmol_contained(PG_FUNCTION_ARGS)
{
	PG_RETURN_BOOL(substruct(ARG_VARLENA(1), ARG_VARLENA(0), ZPG_QUERY_SMARTS, 0));
}

PG_FUNCTION_INFO_V1(mol_substruct_count);
Datum
mol_substruct_count(PG_FUNCTION_ARGS)
{
	PG_RETURN_INT32(substruct(ARG_VARLENA(0), ARG_VARLENA(1), ZPG_QUERY_MOL, 1));
}

PG_FUNCTION_INFO_V1(qmol_substruct_count);
Datum
qmol_substruct_count(PG_FUNCTION_ARGS)
{
	PG_RETURN_INT32(substruct(ARG_VARLENA(0), ARG_VARLENA(1), ZPG_QUERY_SMARTS, 1));
}

/* --- comparison --------------------------------------------------------- */

/*
 * A sort and a btree call these in a memory context that lives as long as
 * they do, so a copy made to read a compressed or out-of-line value is
 * freed here: left behind, a copy per comparison is many times the size of
 * the table.
 */
static int
mol_compare(FunctionCallInfo fcinfo)
{
	struct varlena *a = ARG_VARLENA(0);
	struct varlena *b = ARG_VARLENA(1);
	int			out;

	ZPG_CHECK(zpg_mol_cmp(V_DATA(a), V_LEN(a), V_DATA(b), V_LEN(b), &out));
	PG_FREE_IF_COPY(a, 0);
	PG_FREE_IF_COPY(b, 1);
	return out;
}

PG_FUNCTION_INFO_V1(mol_cmp);
Datum
mol_cmp(PG_FUNCTION_ARGS)
{
	PG_RETURN_INT32(mol_compare(fcinfo));
}

#define MOL_COMPARISON(name, test) \
	PG_FUNCTION_INFO_V1(name); \
	Datum \
	name(PG_FUNCTION_ARGS) \
	{ \
		PG_RETURN_BOOL(mol_compare(fcinfo) test); \
	}

MOL_COMPARISON(mol_eq, == 0)
MOL_COMPARISON(mol_ne, != 0)
MOL_COMPARISON(mol_lt, < 0)
MOL_COMPARISON(mol_le, <= 0)
MOL_COMPARISON(mol_gt, > 0)
MOL_COMPARISON(mol_ge, >= 0)

PG_FUNCTION_INFO_V1(mol_hash);
Datum
mol_hash(PG_FUNCTION_ARGS)
{
	struct varlena *mol = ARG_VARLENA(0);
	uint32		hash;

	ZPG_CHECK(zpg_mol_hash(V_DATA(mol), V_LEN(mol), &hash));
	PG_FREE_IF_COPY(mol, 0);
	PG_RETURN_UINT32(hash);
}

/* --- standardization ---------------------------------------------------- */

static Datum
standardize(FunctionCallInfo fcinfo, int which, int flags)
{
	struct varlena *mol = ARG_VARLENA(0);
	ZBytes		out;

	ZPG_CHECK(zpg_standardize(V_DATA(mol), V_LEN(mol), which, flags, &out));
	return PointerGetDatum(to_varlena(out));
}

/* The numbers are `Standardization` in glue.zig. */
PG_FUNCTION_INFO_V1(mol_largest_fragment);
Datum
mol_largest_fragment(PG_FUNCTION_ARGS)
{
	return standardize(fcinfo, 0, (PG_GETARG_BOOL(1) ? 1 : 0) | (PG_GETARG_BOOL(2) ? 2 : 0));
}

PG_FUNCTION_INFO_V1(mol_uncharge);
Datum
mol_uncharge(PG_FUNCTION_ARGS)
{
	return standardize(fcinfo, 1, PG_GETARG_BOOL(1) ? 1 : 0);
}

PG_FUNCTION_INFO_V1(mol_charge_parent);
Datum
mol_charge_parent(PG_FUNCTION_ARGS)
{
	return standardize(fcinfo, 2, 0);
}

PG_FUNCTION_INFO_V1(mol_remove_stereo);
Datum
mol_remove_stereo(PG_FUNCTION_ARGS)
{
	return standardize(fcinfo, 3, 0);
}

PG_FUNCTION_INFO_V1(mol_murckoscaffold);
Datum
mol_murckoscaffold(PG_FUNCTION_ARGS)
{
	return standardize(fcinfo, PG_GETARG_BOOL(1) ? 6 : 5, 0);
}

PG_FUNCTION_INFO_V1(mol_remove_isotopes);
Datum
mol_remove_isotopes(PG_FUNCTION_ARGS)
{
	return standardize(fcinfo, 4, 0);
}

/* Rows from molecules packed as zpg_mol_fragments packs them. */
static void
put_packed_mols(ReturnSetInfo *rsinfo, uint32 count, ZBytes packed)
{
	uint8	   *copy = (uint8 *) palloc(packed.len + 1);
	size_t		at = 0;

	/* The glue's buffer is reused by its next call. */
	memcpy(copy, packed.ptr, packed.len);
	for (uint32 i = 0; i < count; i++)
	{
		uint32		len;
		ZBytes		one;
		Datum		values[1];
		bool		nulls[1] = {false};

		memcpy(&len, copy + at, sizeof(len));
#ifdef WORDS_BIGENDIAN
		len = pg_bswap32(len);
#endif
		one.ptr = copy + at + 4;
		one.len = len;
		at += 4 + (size_t) len;
		values[0] = PointerGetDatum(to_varlena(one));
		tuplestore_putvalues(rsinfo->setResult, rsinfo->setDesc, values, nulls);
	}
}

/* mol_react(mol, text) and mol_react(mol, mol, text): one row per product. */
static Datum
react(FunctionCallInfo fcinfo, int n_mols)
{
	ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
	struct varlena *a = ARG_VARLENA(0);
	struct varlena *b = n_mols == 2 ? ARG_VARLENA(1) : NULL;
	text	   *rxn = PG_GETARG_TEXT_PP(n_mols);
	uint32		count;
	ZBytes		packed;

	InitMaterializedSRF(fcinfo, MAT_SRF_USE_EXPECTED_DESC);
	ZPG_CHECK(zpg_react(VARDATA_ANY(rxn), VARSIZE_ANY_EXHDR(rxn), V_DATA(a), V_LEN(a),
						b ? V_DATA(b) : NULL, b ? V_LEN(b) : 0, &count, &packed));
	put_packed_mols(rsinfo, count, packed);
	return (Datum) 0;
}

PG_FUNCTION_INFO_V1(mol_react);
Datum
mol_react(PG_FUNCTION_ARGS)
{
	return react(fcinfo, 1);
}

PG_FUNCTION_INFO_V1(mol_react2);
Datum
mol_react2(PG_FUNCTION_ARGS)
{
	return react(fcinfo, 2);
}

PG_FUNCTION_INFO_V1(is_valid_reaction);
Datum
is_valid_reaction(PG_FUNCTION_ARGS)
{
	text	   *rxn = PG_GETARG_TEXT_PP(0);
	uint32		n;
	int			status = zpg_reaction_check(VARDATA_ANY(rxn), VARSIZE_ANY_EXHDR(rxn), &n);

	if (status != ZPG_OK && status != ZPG_INVALID_INPUT)
		zpg_raise(status);
	PG_RETURN_BOOL(status == ZPG_OK);
}

PG_FUNCTION_INFO_V1(mol_normalize);
Datum
mol_normalize(PG_FUNCTION_ARGS)
{
	return standardize(fcinfo, 7, 0);
}

/* One row per connected component. */
PG_FUNCTION_INFO_V1(mol_fragments);
Datum
mol_fragments(PG_FUNCTION_ARGS)
{
	ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
	struct varlena *mol = ARG_VARLENA(0);
	uint32		count;
	ZBytes		packed;

	InitMaterializedSRF(fcinfo, MAT_SRF_USE_EXPECTED_DESC);
	ZPG_CHECK(zpg_mol_fragments(V_DATA(mol), V_LEN(mol), &count, &packed));
	put_packed_mols(rsinfo, count, packed);
	return (Datum) 0;
}

PG_FUNCTION_INFO_V1(mol_cleanup);
Datum
mol_cleanup(PG_FUNCTION_ARGS)
{
	return standardize(fcinfo, 8, 0);
}

PG_FUNCTION_INFO_V1(mol_disconnect_metals);
Datum
mol_disconnect_metals(PG_FUNCTION_ARGS)
{
	return standardize(fcinfo, 9, 0);
}

PG_FUNCTION_INFO_V1(mol_reionize);
Datum
mol_reionize(PG_FUNCTION_ARGS)
{
	return standardize(fcinfo, 10, 0);
}

PG_FUNCTION_INFO_V1(mol_remove_fragments);
Datum
mol_remove_fragments(PG_FUNCTION_ARGS)
{
	return standardize(fcinfo, 11, 0);
}

PG_FUNCTION_INFO_V1(mol_canonical_tautomer);
Datum
mol_canonical_tautomer(PG_FUNCTION_ARGS)
{
	return standardize(fcinfo, 12, 0);
}

/* RDKit's parents; the numbers after 13 follow `Standardization`. */
PG_FUNCTION_INFO_V1(mol_parent);
Datum
mol_parent(PG_FUNCTION_ARGS)
{
	static const char *const kinds[] = {"fragment", "charge", "isotope", "stereo", "tautomer", "super"};
	char	   *kind = text_to_cstring(PG_GETARG_TEXT_PP(1));

	for (int i = 0; i < (int) lengthof(kinds); i++)
		if (strcmp(kind, kinds[i]) == 0)
			return standardize(fcinfo, 13 + i, PG_GETARG_BOOL(2) ? 1 : 0);
	ereport(ERROR,
			(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
			 errmsg("unknown parent \"%s\"", kind),
			 errhint("One of fragment, charge, isotope, stereo, tautomer, super.")));
	PG_RETURN_NULL();
}

/* One row per tautomer. */
PG_FUNCTION_INFO_V1(mol_tautomers);
Datum
mol_tautomers(PG_FUNCTION_ARGS)
{
	ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
	struct varlena *mol = ARG_VARLENA(0);
	uint32		count;
	ZBytes		packed;

	InitMaterializedSRF(fcinfo, MAT_SRF_USE_EXPECTED_DESC);
	ZPG_CHECK(zpg_mol_tautomers(V_DATA(mol), V_LEN(mol), &count, &packed));
	put_packed_mols(rsinfo, count, packed);
	return (Datum) 0;
}

/* A text[] of count length-prefixed strings, as the glue packs them. */
static ArrayType *
packed_text_array(uint32 count, ZBytes packed)
{
	Datum	   *values = (Datum *) palloc(sizeof(Datum) * (count + 1));
	size_t		at = 0;

	for (uint32 i = 0; i < count; i++)
	{
		uint32		len;

		memcpy(&len, packed.ptr + at, sizeof(len));
#ifdef WORDS_BIGENDIAN
		len = pg_bswap32(len);
#endif
		values[i] = PointerGetDatum(cstring_to_text_with_len((const char *) packed.ptr + at + 4, (int) len));
		at += 4 + (size_t) len;
	}
	return construct_array_builtin(values, (int) count, TEXTOID);
}

/* mol_brics(mol): the BRICS fragments as sorted SMILES. */
PG_FUNCTION_INFO_V1(mol_brics);
Datum
mol_brics(PG_FUNCTION_ARGS)
{
	struct varlena *mol = ARG_VARLENA(0);
	uint32		count;
	ZBytes		packed;

	ZPG_CHECK(zpg_mol_brics(V_DATA(mol), V_LEN(mol), &count, &packed));
	PG_RETURN_ARRAYTYPE_P(packed_text_array(count, packed));
}

/* mol_filter_matches(mol, catalog): the matching entries, "SET: entry". */
PG_FUNCTION_INFO_V1(mol_filter_matches);
Datum
mol_filter_matches(PG_FUNCTION_ARGS)
{
	struct varlena *mol = ARG_VARLENA(0);
	text	   *name = PG_GETARG_TEXT_PP(1);
	uint32		count;
	ZBytes		packed;

	/* The glue gives up between two sets when an interrupt is pending. */
	ZPG_CHECK_INTERRUPTIBLE(zpg_mol_filter_matches(V_DATA(mol), V_LEN(mol), VARDATA_ANY(name), VARSIZE_ANY_EXHDR(name),
												   interruptible, &count, &packed));
	PG_RETURN_ARRAYTYPE_P(packed_text_array(count, packed));
}

/* mol_molhash(mol, function): one of RDKit's rdMolHash functions. */
PG_FUNCTION_INFO_V1(mol_molhash);
Datum
mol_molhash(PG_FUNCTION_ARGS)
{
	struct varlena *mol = ARG_VARLENA(0);
	text	   *name = PG_GETARG_TEXT_PP(1);
	ZBytes		out;

	ZPG_CHECK(zpg_mol_molhash(V_DATA(mol), V_LEN(mol), VARDATA_ANY(name), VARSIZE_ANY_EXHDR(name), &out));
	PG_RETURN_TEXT_P(to_varlena(out));
}

/* One row per stereoisomer. */
PG_FUNCTION_INFO_V1(mol_stereoisomers);
Datum
mol_stereoisomers(PG_FUNCTION_ARGS)
{
	ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
	struct varlena *mol = ARG_VARLENA(0);
	uint32		count;
	ZBytes		packed;

	InitMaterializedSRF(fcinfo, MAT_SRF_USE_EXPECTED_DESC);
	ZPG_CHECK(zpg_mol_stereoisomers(V_DATA(mol), V_LEN(mol), PG_GETARG_INT32(1), &count, &packed));
	put_packed_mols(rsinfo, count, packed);
	return (Datum) 0;
}

/* One row per level of the scaffold tree. */
PG_FUNCTION_INFO_V1(mol_scaffold_tree);
Datum
mol_scaffold_tree(PG_FUNCTION_ARGS)
{
	ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
	struct varlena *mol = ARG_VARLENA(0);
	uint32		count;
	ZBytes		packed;

	InitMaterializedSRF(fcinfo, MAT_SRF_USE_EXPECTED_DESC);
	ZPG_CHECK(zpg_mol_scaffold_tree(V_DATA(mol), V_LEN(mol), &count, &packed));
	put_packed_mols(rsinfo, count, packed);
	return (Datum) 0;
}

PG_FUNCTION_INFO_V1(mol_cip);
Datum
mol_cip(PG_FUNCTION_ARGS)
{
	struct varlena *mol = ARG_VARLENA(0);
	ZBytes		out;

	ZPG_CHECK(zpg_mol_cip(V_DATA(mol), V_LEN(mol), &out));
	PG_RETURN_TEXT_P(to_varlena(out));
}

/* mordred_names(): text[] of the descriptor names, in mordred's order. */
PG_FUNCTION_INFO_V1(mordred_names);
Datum
mordred_names(PG_FUNCTION_ARGS)
{
	int			n = (int) zpg_mordred_count();
	Datum	   *values = (Datum *) palloc(sizeof(Datum) * n);

	for (int i = 0; i < n; i++)
	{
		ZBytes		name;

		zpg_mordred_name((size_t) i, &name);
		values[i] = PointerGetDatum(cstring_to_text_with_len((const char *) name.ptr, (int) name.len));
	}
	PG_RETURN_ARRAYTYPE_P(construct_array_builtin(values, n, TEXTOID));
}

/* mol_mordred(mol): float8[] parallel to mordred_names(), NULL where
 * mordred has no value. */
PG_FUNCTION_INFO_V1(mol_mordred);
Datum
mol_mordred(PG_FUNCTION_ARGS)
{
	struct varlena *mol = ARG_VARLENA(0);
	ZBytes		out;
	int			n;
	Datum	   *values;
	bool	   *nulls;
	int			dims[1];
	int			lbs[1] = {1};

	ZPG_CHECK(zpg_mol_mordred(V_DATA(mol), V_LEN(mol), &out));
	n = (int) (out.len / sizeof(double));
	values = (Datum *) palloc(sizeof(Datum) * n);
	nulls = (bool *) palloc(sizeof(bool) * n);
	for (int i = 0; i < n; i++)
	{
		double		x;

		memcpy(&x, out.ptr + (size_t) i * sizeof(double), sizeof(double));
		nulls[i] = isnan(x);
		values[i] = Float8GetDatum(nulls[i] ? 0.0 : x);
	}
	dims[0] = n;
	PG_RETURN_ARRAYTYPE_P(construct_md_array(values, nulls, 1, dims, lbs, FLOAT8OID,
											 sizeof(float8), FLOAT8PASSBYVAL, TYPALIGN_DOUBLE));
}

/*
 * mol_mordred(mol, name): one descriptor by name; NULL for a name mordred
 * does not have and where it has no value. In C, not SQL over the two
 * functions above: an SQL body finds them by name on the search path of
 * whoever runs it, which is not the caller's when an index, a materialized
 * view or a restore evaluates the call, nor when the extension's schema is
 * not on the path.
 */
PG_FUNCTION_INFO_V1(mol_mordred_named);
Datum
mol_mordred_named(PG_FUNCTION_ARGS)
{
	struct varlena *mol = ARG_VARLENA(0);
	text	   *wanted = PG_GETARG_TEXT_PP(1);
	size_t		wanted_len = VARSIZE_ANY_EXHDR(wanted);
	size_t		n = zpg_mordred_count();
	size_t		at;
	ZBytes		out;
	double		x;

	for (at = 0; at < n; at++)
	{
		ZBytes		name;

		zpg_mordred_name(at, &name);
		if (name.len == wanted_len && memcmp(name.ptr, VARDATA_ANY(wanted), wanted_len) == 0)
			break;
	}
	if (at == n)
		PG_RETURN_NULL();
	ZPG_CHECK(zpg_mol_mordred(V_DATA(mol), V_LEN(mol), &out));
	if ((at + 1) * sizeof(double) > out.len)
		PG_RETURN_NULL();
	memcpy(&x, out.ptr + at * sizeof(double), sizeof(double));
	if (isnan(x))
		PG_RETURN_NULL();
	PG_RETURN_FLOAT8(x);
}

/* --- descriptors -------------------------------------------------------- */

static double
descriptor(FunctionCallInfo fcinfo, int which)
{
	struct varlena *mol = ARG_VARLENA(0);
	double		out;

	ZPG_CHECK(zpg_descriptor(V_DATA(mol), V_LEN(mol), which, &out));
	return out;
}

#define MOL_FLOAT_DESCRIPTOR(name, which) \
	PG_FUNCTION_INFO_V1(name); \
	Datum \
	name(PG_FUNCTION_ARGS) \
	{ \
		PG_RETURN_FLOAT8(descriptor(fcinfo, which)); \
	}

#define MOL_INT_DESCRIPTOR(name, which) \
	PG_FUNCTION_INFO_V1(name); \
	Datum \
	name(PG_FUNCTION_ARGS) \
	{ \
		PG_RETURN_INT32((int32) descriptor(fcinfo, which)); \
	}

/* The numbers are `Descriptor` in glue.zig. */
MOL_FLOAT_DESCRIPTOR(mol_amw, 0)
MOL_FLOAT_DESCRIPTOR(mol_exactmw, 1)
MOL_FLOAT_DESCRIPTOR(mol_logp, 2)
MOL_FLOAT_DESCRIPTOR(mol_mr, 3)
MOL_FLOAT_DESCRIPTOR(mol_tpsa, 4)
MOL_INT_DESCRIPTOR(mol_hba, 5)
MOL_INT_DESCRIPTOR(mol_hbd, 6)
MOL_INT_DESCRIPTOR(mol_numatoms, 7)
MOL_INT_DESCRIPTOR(mol_numheavyatoms, 8)
MOL_INT_DESCRIPTOR(mol_numrotatablebonds, 9)
MOL_INT_DESCRIPTOR(mol_numrings, 10)
MOL_INT_DESCRIPTOR(mol_numaromaticrings, 11)
MOL_INT_DESCRIPTOR(mol_numheteroatoms, 12)
MOL_FLOAT_DESCRIPTOR(mol_fractioncsp3, 13)
MOL_INT_DESCRIPTOR(mol_formal_charge, 14)
MOL_INT_DESCRIPTOR(mol_numstereocenters, 15)
MOL_INT_DESCRIPTOR(mol_numunspecifiedstereocenters, 16)
MOL_FLOAT_DESCRIPTOR(mol_qed, 17)
MOL_FLOAT_DESCRIPTOR(mol_sascore, 28)
MOL_FLOAT_DESCRIPTOR(mol_labuteasa, 18)
MOL_FLOAT_DESCRIPTOR(mol_balabanj, 19)
MOL_FLOAT_DESCRIPTOR(mol_bertzct, 20)
MOL_FLOAT_DESCRIPTOR(mol_hallkieralpha, 21)
MOL_FLOAT_DESCRIPTOR(mol_kappa1, 22)
MOL_FLOAT_DESCRIPTOR(mol_kappa2, 23)
MOL_FLOAT_DESCRIPTOR(mol_kappa3, 24)
MOL_INT_DESCRIPTOR(mol_numspiroatoms, 25)
MOL_INT_DESCRIPTOR(mol_numbridgeheadatoms, 26)
MOL_INT_DESCRIPTOR(mol_numamidebonds, 27)

PG_FUNCTION_INFO_V1(mol_formula);
Datum
mol_formula(PG_FUNCTION_ARGS)
{
	struct varlena *mol = ARG_VARLENA(0);
	ZBytes		out;

	ZPG_CHECK(zpg_mol_formula(V_DATA(mol), V_LEN(mol), &out));
	PG_RETURN_TEXT_P(to_varlena(out));
}

PG_FUNCTION_INFO_V1(zchem_version);
Datum
zchem_version(PG_FUNCTION_ARGS)
{
	ZBytes		out;

	zpg_version(&out);
	PG_RETURN_TEXT_P(to_varlena(out));
}

/* --- bfp: a bit-vector fingerprint --------------------------------------
 *
 * Stored as its bytes, bit i being bit i % 8 of byte i / 8. The text form
 * is hexadecimal, two digits per byte (the FPS convention).
 *
 * The value has no header: the type is binary coercible with bytea, and
 * its comparison and hash functions are bytea's. So the number of bits is
 * not stored, and sizes are byte counts times 8 (168 for the 167 MACCS
 * keys, whose last bit is never set; see "Fingerprint sizes" in README.md).
 */

static int
hex_value(char c)
{
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'a' && c <= 'f')
		return c - 'a' + 10;
	if (c >= 'A' && c <= 'F')
		return c - 'A' + 10;
	return -1;
}

PG_FUNCTION_INFO_V1(bfp_in);
Datum
bfp_in(PG_FUNCTION_ARGS)
{
	char	   *text = PG_GETARG_CSTRING(0);
	size_t		len;
	struct varlena *out;
	uint8	   *bytes;

	if (text[0] == '\\' && text[1] == 'x')
		text += 2;
	len = strlen(text);
	if (len % 2 != 0)
		ereturn(fcinfo->context, (Datum) 0,
				(errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
				 errmsg("invalid fingerprint: odd number of hexadecimal digits")));
	out = (struct varlena *) palloc(VARHDRSZ + len / 2);
	SET_VARSIZE(out, VARHDRSZ + len / 2);
	bytes = (uint8 *) VARDATA(out);
	for (size_t i = 0; i < len / 2; i++)
	{
		int			hi = hex_value(text[2 * i]);
		int			lo = hex_value(text[2 * i + 1]);

		if (hi < 0 || lo < 0)
			ereturn(fcinfo->context, (Datum) 0,
					(errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
					 errmsg("invalid fingerprint: not a hexadecimal digit")));
		bytes[i] = (uint8) (hi << 4 | lo);
	}
	PG_RETURN_POINTER(out);
}

PG_FUNCTION_INFO_V1(bfp_out);
Datum
bfp_out(PG_FUNCTION_ARGS)
{
	static const char digits[] = "0123456789abcdef";
	struct varlena *fp = ARG_VARLENA(0);
	const uint8 *bytes = V_DATA(fp);
	size_t		len = V_LEN(fp);
	char	   *out = (char *) palloc(2 * len + 1);

	for (size_t i = 0; i < len; i++)
	{
		out[2 * i] = digits[bytes[i] >> 4];
		out[2 * i + 1] = digits[bytes[i] & 0xf];
	}
	out[2 * len] = '\0';
	PG_RETURN_CSTRING(out);
}

PG_FUNCTION_INFO_V1(bfp_recv);
Datum
bfp_recv(PG_FUNCTION_ARGS)
{
	StringInfo	buf = (StringInfo) PG_GETARG_POINTER(0);
	int			len = buf->len - buf->cursor;
	struct varlena *out = (struct varlena *) palloc(VARHDRSZ + len);

	SET_VARSIZE(out, VARHDRSZ + len);
	pq_copymsgbytes(buf, VARDATA(out), len);
	PG_RETURN_POINTER(out);
}

PG_FUNCTION_INFO_V1(bfp_send);
Datum
bfp_send(PG_FUNCTION_ARGS)
{
	struct varlena *fp = ARG_VARLENA(0);
	StringInfoData buf;

	pq_begintypsend(&buf);
	pq_sendbytes(&buf, V_DATA(fp), (int) V_LEN(fp));
	PG_RETURN_BYTEA_P(pq_endtypsend(&buf));
}

static Datum
fingerprint(FunctionCallInfo fcinfo, int kind, int param, int n_bits)
{
	struct varlena *mol = ARG_VARLENA(0);
	ZBytes		out;

	ZPG_CHECK_INTERRUPTIBLE(zpg_fingerprint(V_DATA(mol), V_LEN(mol), kind, param, n_bits, interruptible, &out));
	return PointerGetDatum(to_varlena(out));
}

/* The numbers are `FingerprintKind` in glue.zig. */
PG_FUNCTION_INFO_V1(morganbv_fp);
Datum
morganbv_fp(PG_FUNCTION_ARGS)
{
	return fingerprint(fcinfo, 0, PG_GETARG_INT32(1), PG_GETARG_INT32(2));
}

PG_FUNCTION_INFO_V1(rdkit_fp);
Datum
rdkit_fp(PG_FUNCTION_ARGS)
{
	return fingerprint(fcinfo, 1, PG_GETARG_INT32(1), PG_GETARG_INT32(2));
}

PG_FUNCTION_INFO_V1(pattern_fp);
Datum
pattern_fp(PG_FUNCTION_ARGS)
{
	return fingerprint(fcinfo, 2, 0, PG_GETARG_INT32(1));
}

PG_FUNCTION_INFO_V1(atompairbv_fp);
Datum
atompairbv_fp(PG_FUNCTION_ARGS)
{
	return fingerprint(fcinfo, 4, 0, PG_GETARG_INT32(1));
}

PG_FUNCTION_INFO_V1(torsionbv_fp);
Datum
torsionbv_fp(PG_FUNCTION_ARGS)
{
	return fingerprint(fcinfo, 5, 0, PG_GETARG_INT32(1));
}

PG_FUNCTION_INFO_V1(featmorganbv_fp);
Datum
featmorganbv_fp(PG_FUNCTION_ARGS)
{
	return fingerprint(fcinfo, 6, PG_GETARG_INT32(1), PG_GETARG_INT32(2));
}

PG_FUNCTION_INFO_V1(maccs_fp);
Datum
maccs_fp(PG_FUNCTION_ARGS)
{
	return fingerprint(fcinfo, 3, 0, 0);
}

/* --- bit counting ------------------------------------------------------- */

static inline uint64
load64(const uint8 *p)
{
	uint64		v;

	memcpy(&v, p, sizeof(v));
	return v;
}

/* Number of bits set in both. */
static uint32
bits_common(const uint8 *a, const uint8 *b, size_t len)
{
	uint32		n = 0;
	size_t		i = 0;

	for (; i + 8 <= len; i += 8)
		n += pg_popcount64(load64(a + i) & load64(b + i));
	for (; i < len; i++)
		n += pg_number_of_ones[a[i] & b[i]];
	return n;
}

/* Number of bits set in `a` and not in `b`. */
static uint32
bits_missing(const uint8 *a, const uint8 *b, size_t len)
{
	uint32		n = 0;
	size_t		i = 0;

	for (; i + 8 <= len; i += 8)
		n += pg_popcount64(load64(a + i) & ~load64(b + i));
	for (; i < len; i++)
		n += pg_number_of_ones[a[i] & (uint8) ~b[i]];
	return n;
}

static uint32
bits_differing(const uint8 *a, const uint8 *b, size_t len)
{
	uint32		n = 0;
	size_t		i = 0;

	for (; i + 8 <= len; i += 8)
		n += pg_popcount64(load64(a + i) ^ load64(b + i));
	for (; i < len; i++)
		n += pg_number_of_ones[a[i] ^ b[i]];
	return n;
}

static inline uint32
bits_set(const uint8 *a, size_t len)
{
	return (uint32) pg_popcount((const char *) a, (int) len);
}

static void
require_same_size(size_t a, size_t b)
{
	if (a != b)
		ereport(ERROR,
				(errcode(ERRCODE_DATA_EXCEPTION),
				 errmsg("fingerprints have different sizes (%zu and %zu bits)", a * 8, b * 8)));
}

static double
tanimoto_from(uint32 a, uint32 b, uint32 both)
{
	uint32		either = a + b - both;

	return either == 0 ? 0.0 : (double) both / (double) either;
}

static double
dice_from(uint32 a, uint32 b, uint32 both)
{
	return a + b == 0 ? 0.0 : 2.0 * (double) both / (double) (a + b);
}

typedef double (*Similarity) (uint32 a, uint32 b, uint32 both);

static double
bfp_similarity(struct varlena *a, struct varlena *b, Similarity measure)
{
	size_t		len = V_LEN(a);

	require_same_size(len, V_LEN(b));
	return measure(bits_set(V_DATA(a), len), bits_set(V_DATA(b), len),
				   bits_common(V_DATA(a), V_DATA(b), len));
}

PG_FUNCTION_INFO_V1(tanimoto_sml);
Datum
tanimoto_sml(PG_FUNCTION_ARGS)
{
	PG_RETURN_FLOAT8(bfp_similarity(ARG_VARLENA(0), ARG_VARLENA(1), tanimoto_from));
}

PG_FUNCTION_INFO_V1(dice_sml);
Datum
dice_sml(PG_FUNCTION_ARGS)
{
	PG_RETURN_FLOAT8(bfp_similarity(ARG_VARLENA(0), ARG_VARLENA(1), dice_from));
}

PG_FUNCTION_INFO_V1(tanimoto_dist);
Datum
tanimoto_dist(PG_FUNCTION_ARGS)
{
	PG_RETURN_FLOAT8(1.0 - bfp_similarity(ARG_VARLENA(0), ARG_VARLENA(1), tanimoto_from));
}

PG_FUNCTION_INFO_V1(dice_dist);
Datum
dice_dist(PG_FUNCTION_ARGS)
{
	PG_RETURN_FLOAT8(1.0 - bfp_similarity(ARG_VARLENA(0), ARG_VARLENA(1), dice_from));
}

/* bfp % bfp */
PG_FUNCTION_INFO_V1(tanimoto_sml_op);
Datum
tanimoto_sml_op(PG_FUNCTION_ARGS)
{
	PG_RETURN_BOOL(bfp_similarity(ARG_VARLENA(0), ARG_VARLENA(1), tanimoto_from) >= zchem_tanimoto_threshold);
}

/* bfp # bfp */
PG_FUNCTION_INFO_V1(dice_sml_op);
Datum
dice_sml_op(PG_FUNCTION_ARGS)
{
	PG_RETURN_BOOL(bfp_similarity(ARG_VARLENA(0), ARG_VARLENA(1), dice_from) >= zchem_dice_threshold);
}

PG_FUNCTION_INFO_V1(bfp_size);
Datum
bfp_size(PG_FUNCTION_ARGS)
{
	PG_RETURN_INT32((int32) (V_LEN(ARG_VARLENA(0)) * 8));
}

PG_FUNCTION_INFO_V1(bfp_popcount);
Datum
bfp_popcount(PG_FUNCTION_ARGS)
{
	struct varlena *fp = ARG_VARLENA(0);

	PG_RETURN_INT32((int32) bits_set(V_DATA(fp), V_LEN(fp)));
}

/* --- tfp: a fingerprint that says what it is ----------------------------
 *
 * The bytes of a bfp behind a header of TFP_HEADER bytes:
 *
 *   0     layout version (TFP_VERSION)
 *   1     kind, a `FingerprintKind` of glue.zig
 *   2-3   parameter (radius or longest path; 0 for kinds without one)
 *   4-7   number of bits
 *
 * the numbers with the low byte first. Bits beyond the number of bits are
 * zero. The text form is the call that makes the value and the bytes in
 * hexadecimal: `morgan(2,2048):...`, `maccs(167):...`. Two fingerprints
 * are compared only when their headers are equal. Stored values outlive
 * the code: a change to the layout needs a new version number here, and
 * the kinds keep their numbers.
 */

#define TFP_VERSION		1
#define TFP_HEADER		8
#define TFP_MAX_BITS	65536	/* `max_fp_bits` in glue.zig */
#define TFP_MACCS		3
#define TFP_MACCS_BITS	167
#define TFP_RDKIT		1
#define TFP_MAX_RADIUS	32		/* the limits of `zpg_fingerprint` in glue.zig */
#define TFP_MAX_PATH	16

typedef struct TfpKind
{
	const char *name;
	const char *param;			/* what the parameter is, NULL without one */
} TfpKind;

/* By `FingerprintKind`. */
static const TfpKind tfp_kinds[] = {
	{"morgan", "radius"},
	{"rdkit", "longest path"},
	{"pattern", NULL},
	{"maccs", NULL},
	{"atompair", NULL},
	{"torsion", NULL},
	{"featmorgan", "radius"},
};

static inline uint32
tfp_param_of(const uint8 *value)
{
	return (uint32) value[2] | (uint32) value[3] << 8;
}

static inline uint32
tfp_bits_of(const uint8 *value)
{
	return (uint32) value[4] | (uint32) value[5] << 8 | (uint32) value[6] << 16 | (uint32) value[7] << 24;
}

static struct varlena *
tfp_alloc(int kind, uint32 param, uint32 bits, size_t n_bytes)
{
	struct varlena *out = (struct varlena *) palloc0(VARHDRSZ + TFP_HEADER + n_bytes);
	uint8	   *value = (uint8 *) VARDATA(out);

	SET_VARSIZE(out, VARHDRSZ + TFP_HEADER + n_bytes);
	value[0] = TFP_VERSION;
	value[1] = (uint8) kind;
	value[2] = (uint8) param;
	value[3] = (uint8) (param >> 8);
	value[4] = (uint8) bits;
	value[5] = (uint8) (bits >> 8);
	value[6] = (uint8) (bits >> 16);
	value[7] = (uint8) (bits >> 24);
	return out;
}

/* What is wrong with a value that comes from outside, or NULL. */
static const char *
tfp_fault(const uint8 *value, size_t len)
{
	uint32		bits;

	if (len < TFP_HEADER)
		return "shorter than its header";
	if (value[0] != TFP_VERSION)
		return "unknown layout version";
	if (value[1] >= lengthof(tfp_kinds))
		return "unknown kind";
	if (tfp_kinds[value[1]].param == NULL && tfp_param_of(value) != 0)
		return "this kind has no parameter";
	/* Only what the functions that compute fingerprints can make. */
	if (value[1] == TFP_RDKIT && (tfp_param_of(value) < 1 || tfp_param_of(value) > TFP_MAX_PATH))
		return "longest path out of range";
	if (tfp_kinds[value[1]].param != NULL && tfp_param_of(value) > TFP_MAX_RADIUS)
		return "radius out of range";
	bits = tfp_bits_of(value);
	if (bits < 1 || bits > TFP_MAX_BITS)
		return "number of bits out of range";
	if (value[1] == TFP_MACCS && bits != TFP_MACCS_BITS)
		return "MACCS keys have 167 bits";
	if (value[1] != TFP_MACCS && bits % 8 != 0)
		return "number of bits is not a multiple of 8";
	if (len - TFP_HEADER != (bits + 7) / 8)
		return "number of bits and number of bytes disagree";
	if (bits % 8 != 0 && value[len - 1] >> (bits % 8) != 0)
		return "bits beyond the number of bits are set";
	return NULL;
}

#define TFP_DESCRIPTION 64

/* `morgan(2,2048)`: the kind, its parameter and the number of bits. */
static void
tfp_describe(const uint8 *value, size_t len, char *out)
{
	if (len < TFP_HEADER || value[1] >= lengthof(tfp_kinds))
		snprintf(out, TFP_DESCRIPTION, "?");
	else if (tfp_kinds[value[1]].param != NULL)
		snprintf(out, TFP_DESCRIPTION, "%s(%u,%u)", tfp_kinds[value[1]].name, tfp_param_of(value), tfp_bits_of(value));
	else
		snprintf(out, TFP_DESCRIPTION, "%s(%u)", tfp_kinds[value[1]].name, tfp_bits_of(value));
}

static void
require_same_tfp(const uint8 *a, size_t a_len, const uint8 *b, size_t b_len)
{
	char		left[TFP_DESCRIPTION];
	char		right[TFP_DESCRIPTION];

	if (a_len == b_len && a_len >= TFP_HEADER && memcmp(a, b, TFP_HEADER) == 0)
		return;
	tfp_describe(a, a_len, left);
	tfp_describe(b, b_len, right);
	ereport(ERROR,
			(errcode(ERRCODE_DATA_EXCEPTION),
			 errmsg("fingerprints differ (%s and %s)", left, right)));
}

static int
tfp_kind_named(const char *name, size_t len)
{
	for (int i = 0; i < (int) lengthof(tfp_kinds); i++)
	{
		if (strlen(tfp_kinds[i].name) == len && memcmp(tfp_kinds[i].name, name, len) == 0)
			return i;
	}
	return -1;
}

/* Reads decimal digits up to `end`; false without digits or above `max`. */
static bool
tfp_number(const char **text, char end, uint32 max, uint32 *out)
{
	const char *p = *text;
	uint64		n = 0;

	if (*p < '0' || *p > '9')
		return false;
	for (; *p >= '0' && *p <= '9'; p++)
	{
		n = n * 10 + (uint64) (*p - '0');
		if (n > max)
			return false;
	}
	if (*p != end)
		return false;
	*text = p + 1;
	*out = (uint32) n;
	return true;
}

PG_FUNCTION_INFO_V1(tfp_in);
Datum
tfp_in(PG_FUNCTION_ARGS)
{
	const char *text = PG_GETARG_CSTRING(0);
	const char *open = strchr(text, '(');
	const char *p;
	const char *fault = NULL;
	int			kind = open == NULL ? -1 : tfp_kind_named(text, (size_t) (open - text));
	uint32		param = 0;
	uint32		bits = 0;
	struct varlena *out = NULL;

	if (kind < 0)
		fault = "expected KIND(...):HEX with a known kind";
	else
	{
		p = open + 1;
		if ((tfp_kinds[kind].param != NULL && !tfp_number(&p, ',', 0xffff, &param)) ||
			!tfp_number(&p, ')', TFP_MAX_BITS, &bits) || *p != ':')
			fault = "expected KIND(...):HEX";
		else
		{
			size_t		digits = strlen(++p);
			uint8	   *bytes;

			if (digits % 2 != 0)
				fault = "odd number of hexadecimal digits";
			else
			{
				out = tfp_alloc(kind, param, bits, digits / 2);
				bytes = (uint8 *) VARDATA(out) + TFP_HEADER;
				for (size_t i = 0; i < digits / 2 && fault == NULL; i++)
				{
					int			hi = hex_value(p[2 * i]);
					int			lo = hex_value(p[2 * i + 1]);

					if (hi < 0 || lo < 0)
						fault = "not a hexadecimal digit";
					else
						bytes[i] = (uint8) (hi << 4 | lo);
				}
				if (fault == NULL)
					fault = tfp_fault((const uint8 *) VARDATA(out), TFP_HEADER + digits / 2);
			}
		}
	}
	if (fault != NULL)
		ereturn(fcinfo->context, (Datum) 0,
				(errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
				 errmsg("invalid fingerprint: %s", fault)));
	PG_RETURN_POINTER(out);
}

PG_FUNCTION_INFO_V1(tfp_out);
Datum
tfp_out(PG_FUNCTION_ARGS)
{
	static const char digits[] = "0123456789abcdef";
	struct varlena *fp = ARG_VARLENA(0);
	const uint8 *value = V_DATA(fp);
	size_t		len = V_LEN(fp);
	size_t		n_bytes = len < TFP_HEADER ? 0 : len - TFP_HEADER;
	char	   *out = (char *) palloc(TFP_DESCRIPTION + 1 + 2 * n_bytes + 1);
	size_t		at;

	tfp_describe(value, len, out);
	at = strlen(out);
	out[at++] = ':';
	for (size_t i = 0; i < n_bytes; i++)
	{
		out[at++] = digits[value[TFP_HEADER + i] >> 4];
		out[at++] = digits[value[TFP_HEADER + i] & 0xf];
	}
	out[at] = '\0';
	PG_RETURN_CSTRING(out);
}

PG_FUNCTION_INFO_V1(tfp_recv);
Datum
tfp_recv(PG_FUNCTION_ARGS)
{
	StringInfo	buf = (StringInfo) PG_GETARG_POINTER(0);
	int			len = buf->len - buf->cursor;
	struct varlena *out = (struct varlena *) palloc(VARHDRSZ + len);
	const char *fault;

	SET_VARSIZE(out, VARHDRSZ + len);
	pq_copymsgbytes(buf, VARDATA(out), len);
	fault = tfp_fault((const uint8 *) VARDATA(out), (size_t) len);
	if (fault != NULL)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_BINARY_REPRESENTATION),
				 errmsg("invalid fingerprint: %s", fault)));
	PG_RETURN_POINTER(out);
}

PG_FUNCTION_INFO_V1(tfp_send);
Datum
tfp_send(PG_FUNCTION_ARGS)
{
	struct varlena *fp = ARG_VARLENA(0);
	StringInfoData buf;

	pq_begintypsend(&buf);
	pq_sendbytes(&buf, V_DATA(fp), (int) V_LEN(fp));
	PG_RETURN_BYTEA_P(pq_endtypsend(&buf));
}

/* glue.zig checks the parameter and the size before it returns bytes. */
static Datum
typed_fingerprint(FunctionCallInfo fcinfo, int kind, int param, int n_bits)
{
	struct varlena *mol = ARG_VARLENA(0);
	struct varlena *result;
	ZBytes		out;

	ZPG_CHECK_INTERRUPTIBLE(zpg_fingerprint(V_DATA(mol), V_LEN(mol), kind, param, n_bits, interruptible, &out));
	result = tfp_alloc(kind, (uint32) param, kind == TFP_MACCS ? TFP_MACCS_BITS : (uint32) n_bits, out.len);
	memcpy((uint8 *) VARDATA(result) + TFP_HEADER, out.ptr, out.len);
	return PointerGetDatum(result);
}

PG_FUNCTION_INFO_V1(morgan_tfp);
Datum
morgan_tfp(PG_FUNCTION_ARGS)
{
	return typed_fingerprint(fcinfo, 0, PG_GETARG_INT32(1), PG_GETARG_INT32(2));
}

PG_FUNCTION_INFO_V1(rdkit_tfp);
Datum
rdkit_tfp(PG_FUNCTION_ARGS)
{
	return typed_fingerprint(fcinfo, 1, PG_GETARG_INT32(1), PG_GETARG_INT32(2));
}

PG_FUNCTION_INFO_V1(pattern_tfp);
Datum
pattern_tfp(PG_FUNCTION_ARGS)
{
	return typed_fingerprint(fcinfo, 2, 0, PG_GETARG_INT32(1));
}

PG_FUNCTION_INFO_V1(maccs_tfp);
Datum
maccs_tfp(PG_FUNCTION_ARGS)
{
	return typed_fingerprint(fcinfo, TFP_MACCS, 0, 0);
}

PG_FUNCTION_INFO_V1(atompair_tfp);
Datum
atompair_tfp(PG_FUNCTION_ARGS)
{
	return typed_fingerprint(fcinfo, 4, 0, PG_GETARG_INT32(1));
}

PG_FUNCTION_INFO_V1(torsion_tfp);
Datum
torsion_tfp(PG_FUNCTION_ARGS)
{
	return typed_fingerprint(fcinfo, 5, 0, PG_GETARG_INT32(1));
}

PG_FUNCTION_INFO_V1(featmorgan_tfp);
Datum
featmorgan_tfp(PG_FUNCTION_ARGS)
{
	return typed_fingerprint(fcinfo, 6, PG_GETARG_INT32(1), PG_GETARG_INT32(2));
}

/*
 * tfp_from_bfp(bfp, kind, param): a bfp under the name of what made it. A
 * bfp has whole bytes, so the size is theirs, except for MACCS keys. Not
 * strict: the parameter is NULL for the kinds without one.
 */
PG_FUNCTION_INFO_V1(tfp_from_bfp);
Datum
tfp_from_bfp(PG_FUNCTION_ARGS)
{
	struct varlena *fp;
	char	   *name;
	int			kind;
	int32		param = 0;
	struct varlena *out;
	const char *fault;

	if (PG_ARGISNULL(0) || PG_ARGISNULL(1))
		PG_RETURN_NULL();
	fp = ARG_VARLENA(0);
	name = text_to_cstring(PG_GETARG_TEXT_PP(1));
	kind = tfp_kind_named(name, strlen(name));
	if (kind < 0)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
				 errmsg("unknown fingerprint kind \"%s\"", name),
				 errhint("The kinds are morgan, featmorgan, rdkit, pattern, maccs, atompair and torsion.")));
	if (tfp_kinds[kind].param != NULL)
	{
		if (PG_ARGISNULL(2))
			ereport(ERROR,
					(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
					 errmsg("a %s fingerprint needs its %s", name, tfp_kinds[kind].param)));
		param = PG_GETARG_INT32(2);
		if (param < 0 || param > 0xffff)
			ereport(ERROR,
					(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
					 errmsg("%s out of range", tfp_kinds[kind].param)));
	}
	else if (!PG_ARGISNULL(2))
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
				 errmsg("a %s fingerprint has no parameter", name)));
	if (V_LEN(fp) > TFP_MAX_BITS / 8)
		ereport(ERROR,
				(errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
				 errmsg("fingerprint is larger than %d bits", TFP_MAX_BITS)));
	out = tfp_alloc(kind, (uint32) param,
					kind == TFP_MACCS ? TFP_MACCS_BITS : (uint32) (V_LEN(fp) * 8), V_LEN(fp));
	memcpy((uint8 *) VARDATA(out) + TFP_HEADER, V_DATA(fp), V_LEN(fp));
	fault = tfp_fault((const uint8 *) VARDATA(out), TFP_HEADER + V_LEN(fp));
	if (fault != NULL)
		ereport(ERROR,
				(errcode(ERRCODE_DATA_EXCEPTION),
				 errmsg("not a %s fingerprint: %s", name, fault)));
	PG_RETURN_POINTER(out);
}

/* The bytes without the header. */
PG_FUNCTION_INFO_V1(tfp_to_bfp);
Datum
tfp_to_bfp(PG_FUNCTION_ARGS)
{
	struct varlena *fp = ARG_VARLENA(0);
	size_t		len = V_LEN(fp) - TFP_HEADER;
	struct varlena *out = (struct varlena *) palloc(VARHDRSZ + len);

	SET_VARSIZE(out, VARHDRSZ + len);
	memcpy(VARDATA(out), V_DATA(fp) + TFP_HEADER, len);
	PG_RETURN_POINTER(out);
}

PG_FUNCTION_INFO_V1(tfp_size);
Datum
tfp_size(PG_FUNCTION_ARGS)
{
	PG_RETURN_INT32((int32) tfp_bits_of(V_DATA(ARG_VARLENA(0))));
}

PG_FUNCTION_INFO_V1(tfp_kind);
Datum
tfp_kind(PG_FUNCTION_ARGS)
{
	PG_RETURN_TEXT_P(cstring_to_text(tfp_kinds[V_DATA(ARG_VARLENA(0))[1]].name));
}

/* The radius or the longest path; NULL for a kind without a parameter. */
PG_FUNCTION_INFO_V1(tfp_param);
Datum
tfp_param(PG_FUNCTION_ARGS)
{
	const uint8 *value = V_DATA(ARG_VARLENA(0));

	if (tfp_kinds[value[1]].param == NULL)
		PG_RETURN_NULL();
	PG_RETURN_INT32((int32) tfp_param_of(value));
}

PG_FUNCTION_INFO_V1(tfp_popcount);
Datum
tfp_popcount(PG_FUNCTION_ARGS)
{
	struct varlena *fp = ARG_VARLENA(0);

	PG_RETURN_INT32((int32) bits_set(V_DATA(fp) + TFP_HEADER, V_LEN(fp) - TFP_HEADER));
}

static double
tfp_similarity(struct varlena *a, struct varlena *b, Similarity measure)
{
	size_t		len = V_LEN(a) - TFP_HEADER;
	const uint8 *x = V_DATA(a) + TFP_HEADER;
	const uint8 *y = V_DATA(b) + TFP_HEADER;

	require_same_tfp(V_DATA(a), V_LEN(a), V_DATA(b), V_LEN(b));
	return measure(bits_set(x, len), bits_set(y, len), bits_common(x, y, len));
}

PG_FUNCTION_INFO_V1(tfp_tanimoto_sml);
Datum
tfp_tanimoto_sml(PG_FUNCTION_ARGS)
{
	PG_RETURN_FLOAT8(tfp_similarity(ARG_VARLENA(0), ARG_VARLENA(1), tanimoto_from));
}

PG_FUNCTION_INFO_V1(tfp_dice_sml);
Datum
tfp_dice_sml(PG_FUNCTION_ARGS)
{
	PG_RETURN_FLOAT8(tfp_similarity(ARG_VARLENA(0), ARG_VARLENA(1), dice_from));
}

PG_FUNCTION_INFO_V1(tfp_tanimoto_dist);
Datum
tfp_tanimoto_dist(PG_FUNCTION_ARGS)
{
	PG_RETURN_FLOAT8(1.0 - tfp_similarity(ARG_VARLENA(0), ARG_VARLENA(1), tanimoto_from));
}

PG_FUNCTION_INFO_V1(tfp_dice_dist);
Datum
tfp_dice_dist(PG_FUNCTION_ARGS)
{
	PG_RETURN_FLOAT8(1.0 - tfp_similarity(ARG_VARLENA(0), ARG_VARLENA(1), dice_from));
}

/* tfp % tfp */
PG_FUNCTION_INFO_V1(tfp_tanimoto_sml_op);
Datum
tfp_tanimoto_sml_op(PG_FUNCTION_ARGS)
{
	PG_RETURN_BOOL(tfp_similarity(ARG_VARLENA(0), ARG_VARLENA(1), tanimoto_from) >= zchem_tanimoto_threshold);
}

/* tfp # tfp */
PG_FUNCTION_INFO_V1(tfp_dice_sml_op);
Datum
tfp_dice_sml_op(PG_FUNCTION_ARGS)
{
	PG_RETURN_BOOL(tfp_similarity(ARG_VARLENA(0), ARG_VARLENA(1), dice_from) >= zchem_dice_threshold);
}

/* --- GiST: keys are bit strings -----------------------------------------
 *
 * Both operator classes keep a bit string per entry: for mol the screening
 * signature, for bfp the fingerprint itself. The key of an inner entry is
 * the union (bitwise or) of everything below it, so the tree functions are
 * shared; only `consistent` differs. A tfp is the key as it is, header
 * included: the keys of one tree have one header (`header` below is its
 * length, 0 for the other classes), and then the union keeps it and no
 * count of bits sees it. `gtfp_compress` is what keeps other headers out:
 * the checks here only run once a tree has more than one page.
 */

static void
require_same_keys(const uint8 *a, size_t a_len, const uint8 *b, size_t b_len, size_t header)
{
	if (header == 0)
		require_same_size(a_len, b_len);
	else
		require_same_tfp(a, a_len, b, b_len);
}

#define KEY(entry)		((struct varlena *) PG_DETOAST_DATUM((entry).key))

static Datum
bits_union(FunctionCallInfo fcinfo, size_t header)
{
	GistEntryVector *entryvec = (GistEntryVector *) PG_GETARG_POINTER(0);
	int		   *size = (int *) PG_GETARG_POINTER(1);
	struct varlena *first = KEY(entryvec->vector[0]);
	size_t		len = VARSIZE(first) - VARHDRSZ;
	struct varlena *out = (struct varlena *) palloc(VARSIZE(first));
	uint8	   *bits = (uint8 *) VARDATA(out);

	memcpy(out, first, VARSIZE(first));
	for (int i = 1; i < entryvec->n; i++)
	{
		struct varlena *key = KEY(entryvec->vector[i]);
		const uint8 *other = (const uint8 *) VARDATA(key);

		require_same_keys(bits, len, other, VARSIZE(key) - VARHDRSZ, header);
		for (size_t k = 0; k < len; k++)
			bits[k] |= other[k];
	}
	*size = VARSIZE(out);
	PG_RETURN_POINTER(out);
}

PG_FUNCTION_INFO_V1(zbits_union);
Datum
zbits_union(PG_FUNCTION_ARGS)
{
	return bits_union(fcinfo, 0);
}

PG_FUNCTION_INFO_V1(gtfp_union);
Datum
gtfp_union(PG_FUNCTION_ARGS)
{
	return bits_union(fcinfo, TFP_HEADER);
}

PG_FUNCTION_INFO_V1(zbits_same);
Datum
zbits_same(PG_FUNCTION_ARGS)
{
	struct varlena *a = (struct varlena *) PG_DETOAST_DATUM(PG_GETARG_DATUM(0));
	struct varlena *b = (struct varlena *) PG_DETOAST_DATUM(PG_GETARG_DATUM(1));
	bool	   *result = (bool *) PG_GETARG_POINTER(2);

	*result = VARSIZE(a) == VARSIZE(b) &&
		memcmp(VARDATA(a), VARDATA(b), VARSIZE(a) - VARHDRSZ) == 0;
	PG_RETURN_POINTER(result);
}

/* Cost of adding an entry below a node: the bits its key would gain. */
static Datum
bits_penalty(FunctionCallInfo fcinfo, size_t header)
{
	GISTENTRY  *orig = (GISTENTRY *) PG_GETARG_POINTER(0);
	GISTENTRY  *added = (GISTENTRY *) PG_GETARG_POINTER(1);
	float	   *penalty = (float *) PG_GETARG_POINTER(2);
	struct varlena *a = KEY(*orig);
	struct varlena *b = KEY(*added);
	size_t		len = VARSIZE(a) - VARHDRSZ;

	require_same_keys((const uint8 *) VARDATA(a), len, (const uint8 *) VARDATA(b), VARSIZE(b) - VARHDRSZ, header);
	*penalty = (float) bits_missing((const uint8 *) VARDATA(b), (const uint8 *) VARDATA(a), len);
	PG_RETURN_POINTER(penalty);
}

PG_FUNCTION_INFO_V1(zbits_penalty);
Datum
zbits_penalty(PG_FUNCTION_ARGS)
{
	return bits_penalty(fcinfo, 0);
}

PG_FUNCTION_INFO_V1(gtfp_penalty);
Datum
gtfp_penalty(PG_FUNCTION_ARGS)
{
	return bits_penalty(fcinfo, TFP_HEADER);
}

typedef struct SplitCost
{
	OffsetNumber pos;
	int32		cost;
} SplitCost;

static int
compare_split_cost(const void *a, const void *b)
{
	int32		ca = ((const SplitCost *) a)->cost;
	int32		cb = ((const SplitCost *) b)->cost;

	return (ca < cb) - (ca > cb);
}

/* Favours the smaller side, more so the more lopsided the split is. */
#define WISH_F(a, b, c) (double) (-(double) (((a) - (b)) * ((a) - (b)) * ((a) - (b))) * (c))

/*
 * Splits a page: the two entries furthest apart become the seeds, and the
 * rest go to the side whose union they change least, the clearest cases
 * first.
 */
static Datum
bits_picksplit(FunctionCallInfo fcinfo, size_t header)
{
	GistEntryVector *entryvec = (GistEntryVector *) PG_GETARG_POINTER(0);
	GIST_SPLITVEC *v = (GIST_SPLITVEC *) PG_GETARG_POINTER(1);
	OffsetNumber maxoff = entryvec->n - 1;
	OffsetNumber seed_left = FirstOffsetNumber;
	OffsetNumber seed_right = OffsetNumberNext(FirstOffsetNumber);
	int32		widest = -1;
	const uint8 **keys = (const uint8 **) palloc(sizeof(uint8 *) * (maxoff + 1));
	size_t		len = 0;
	struct varlena *union_left;
	struct varlena *union_right;
	uint8	   *bits_left;
	uint8	   *bits_right;
	SplitCost  *costs;

	for (OffsetNumber k = FirstOffsetNumber; k <= maxoff; k = OffsetNumberNext(k))
	{
		struct varlena *key = KEY(entryvec->vector[k]);

		keys[k] = (const uint8 *) VARDATA(key);
		if (k == FirstOffsetNumber)
			len = VARSIZE(key) - VARHDRSZ;
		else
			require_same_keys(keys[FirstOffsetNumber], len, keys[k], VARSIZE(key) - VARHDRSZ, header);
	}

	for (OffsetNumber k = FirstOffsetNumber; k < maxoff; k = OffsetNumberNext(k))
	{
		for (OffsetNumber j = OffsetNumberNext(k); j <= maxoff; j = OffsetNumberNext(j))
		{
			int32		distance = (int32) bits_differing(keys[k], keys[j], len);

			if (distance > widest)
			{
				widest = distance;
				seed_left = k;
				seed_right = j;
			}
		}
	}

	v->spl_left = (OffsetNumber *) palloc(sizeof(OffsetNumber) * (maxoff + 2));
	v->spl_right = (OffsetNumber *) palloc(sizeof(OffsetNumber) * (maxoff + 2));
	v->spl_nleft = 0;
	v->spl_nright = 0;

	union_left = (struct varlena *) palloc(VARHDRSZ + len);
	union_right = (struct varlena *) palloc(VARHDRSZ + len);
	SET_VARSIZE(union_left, VARHDRSZ + len);
	SET_VARSIZE(union_right, VARHDRSZ + len);
	bits_left = (uint8 *) VARDATA(union_left);
	bits_right = (uint8 *) VARDATA(union_right);
	memcpy(bits_left, keys[seed_left], len);
	memcpy(bits_right, keys[seed_right], len);

	costs = (SplitCost *) palloc(sizeof(SplitCost) * (maxoff + 1));
	for (OffsetNumber j = FirstOffsetNumber; j <= maxoff; j = OffsetNumberNext(j))
	{
		int32		to_left = (int32) bits_differing(keys[j], bits_left, len);
		int32		to_right = (int32) bits_differing(keys[j], bits_right, len);

		costs[j].pos = j;
		costs[j].cost = abs(to_left - to_right);
	}
	qsort(costs + FirstOffsetNumber, maxoff, sizeof(SplitCost), compare_split_cost);

	for (OffsetNumber k = FirstOffsetNumber; k <= maxoff; k = OffsetNumberNext(k))
	{
		OffsetNumber j = costs[k].pos;
		bool		left;

		if (j == seed_left)
			left = true;
		else if (j == seed_right)
			left = false;
		else
		{
			double		to_left = bits_missing(keys[j], bits_left, len);
			double		to_right = bits_missing(keys[j], bits_right, len);

			left = to_left < to_right + WISH_F(v->spl_nleft, v->spl_nright, 0.1);
		}

		if (left)
		{
			for (size_t i = 0; i < len; i++)
				bits_left[i] |= keys[j][i];
			v->spl_left[v->spl_nleft++] = j;
		}
		else
		{
			for (size_t i = 0; i < len; i++)
				bits_right[i] |= keys[j][i];
			v->spl_right[v->spl_nright++] = j;
		}
	}

	v->spl_ldatum = PointerGetDatum(union_left);
	v->spl_rdatum = PointerGetDatum(union_right);
	PG_RETURN_POINTER(v);
}

PG_FUNCTION_INFO_V1(zbits_picksplit);
Datum
zbits_picksplit(PG_FUNCTION_ARGS)
{
	return bits_picksplit(fcinfo, 0);
}

PG_FUNCTION_INFO_V1(gtfp_picksplit);
Datum
gtfp_picksplit(PG_FUNCTION_ARGS)
{
	return bits_picksplit(fcinfo, TFP_HEADER);
}

/* --- GiST for mol ------------------------------------------------------- */

#define MOL_CONTAINS_STRATEGY		1	/* column @> mol */
#define MOL_CONTAINED_STRATEGY		2	/* column <@ mol */
#define MOL_EQUAL_STRATEGY			3	/* column = mol */
#define MOL_CONTAINS_QMOL_STRATEGY	4	/* column @> qmol */

/* A leaf stores the signature of the molecule instead of the molecule. */
PG_FUNCTION_INFO_V1(gmol_compress);
Datum
gmol_compress(PG_FUNCTION_ARGS)
{
	GISTENTRY  *entry = (GISTENTRY *) PG_GETARG_POINTER(0);
	GISTENTRY  *out;
	struct varlena *mol;
	ZBytes		signature;

	if (!entry->leafkey)
		PG_RETURN_POINTER(entry);

	mol = (struct varlena *) PG_DETOAST_DATUM_PACKED(entry->key);
	ZPG_CHECK_INTERRUPTIBLE(zpg_mol_signature(V_DATA(mol), V_LEN(mol), interruptible, &signature));
	out = (GISTENTRY *) palloc(sizeof(GISTENTRY));
	gistentryinit(*out, PointerGetDatum(to_varlena(signature)),
				  entry->rel, entry->page, entry->offset, false);
	PG_RETURN_POINTER(out);
}

/* Signature of the pattern a scan searches for, kept for the scan. */
typedef struct QuerySignature
{
	size_t		mol_len;
	uint8	   *mol;
	size_t		len;
	uint8	   *bits;
} QuerySignature;

static QuerySignature *
query_signature(FunctionCallInfo fcinfo, struct varlena *query, int kind)
{
	QuerySignature *cache = (QuerySignature *) fcinfo->flinfo->fn_extra;
	ZBytes		signature;

	if (cache != NULL && cache->mol_len == V_LEN(query) &&
		memcmp(cache->mol, V_DATA(query), cache->mol_len) == 0)
		return cache;

	ZPG_CHECK_INTERRUPTIBLE(zpg_query_signature(V_DATA(query), V_LEN(query), kind, interruptible, &signature));
	if (cache == NULL)
	{
		cache = (QuerySignature *) MemoryContextAllocZero(fcinfo->flinfo->fn_mcxt, sizeof(QuerySignature));
		fcinfo->flinfo->fn_extra = cache;
	}
	else
	{
		pfree(cache->mol);
		pfree(cache->bits);
		cache->mol = NULL;
		cache->bits = NULL;
		cache->mol_len = 0;
	}
	cache->bits = (uint8 *) MemoryContextAlloc(fcinfo->flinfo->fn_mcxt, signature.len);
	memcpy(cache->bits, signature.ptr, signature.len);
	cache->len = signature.len;
	cache->mol = (uint8 *) MemoryContextAlloc(fcinfo->flinfo->fn_mcxt, V_LEN(query) + 1);
	memcpy(cache->mol, V_DATA(query), V_LEN(query));
	cache->mol_len = V_LEN(query);
	return cache;
}

PG_FUNCTION_INFO_V1(gmol_consistent);
Datum
gmol_consistent(PG_FUNCTION_ARGS)
{
	GISTENTRY  *entry = (GISTENTRY *) PG_GETARG_POINTER(0);
	StrategyNumber strategy = (StrategyNumber) PG_GETARG_UINT16(2);
	bool	   *recheck = (bool *) PG_GETARG_POINTER(4);
	struct varlena *key = KEY(*entry);
	const uint8 *bits = (const uint8 *) VARDATA(key);
	size_t		len = VARSIZE(key) - VARHDRSZ;
	QuerySignature *query;

	/* The signature only rules rows out. */
	*recheck = true;

	query = query_signature(fcinfo, ARG_VARLENA(1),
							strategy == MOL_CONTAINS_QMOL_STRATEGY ? ZPG_QUERY_SMARTS : ZPG_QUERY_MOL);
	require_same_size(len, query->len);

	switch (strategy)
	{
		case MOL_CONTAINS_QMOL_STRATEGY:
			/* The signature of a SMARTS holds what every match must have;
			 * it may be empty, and then every row is a candidate. */
		case MOL_CONTAINS_STRATEGY:
			/* Whatever contains the pattern has all its bits, and so does
			 * the union above it. */
			PG_RETURN_BOOL(bits_missing(query->bits, bits, len) == 0);
		case MOL_CONTAINED_STRATEGY:
			/* A union says nothing about whether one member is a subset. */
			if (!GIST_LEAF(entry))
				PG_RETURN_BOOL(true);
			PG_RETURN_BOOL(bits_missing(bits, query->bits, len) == 0);
		case MOL_EQUAL_STRATEGY:
			if (!GIST_LEAF(entry))
				PG_RETURN_BOOL(bits_missing(query->bits, bits, len) == 0);
			PG_RETURN_BOOL(memcmp(bits, query->bits, len) == 0);
		default:
			elog(ERROR, "unknown strategy number: %d", strategy);
	}
	PG_RETURN_BOOL(false);
}

/* --- GiST for bfp and tfp ----------------------------------------------- */

#define BFP_TANIMOTO_STRATEGY		1	/* column % bfp */
#define BFP_DICE_STRATEGY			2	/* column # bfp */
#define BFP_TANIMOTO_DIST_STRATEGY	3	/* column <%> bfp */
#define BFP_DICE_DIST_STRATEGY		4	/* column <#> bfp */

/*
 * Similarity of the query to an entry: exact on a leaf, and on an inner
 * entry the most any fingerprint below it can reach. A fingerprint x below
 * a union u shares at most c = |q & u| bits with q, and both measures grow
 * with the shared bits and shrink with |x| >= c.
 */
static double
bfp_entry_similarity(GISTENTRY *entry, struct varlena *query, bool tanimoto, size_t header)
{
	struct varlena *key = KEY(*entry);
	const uint8 *bits = (const uint8 *) VARDATA(key);
	size_t		len = VARSIZE(key) - VARHDRSZ;
	uint32		q;
	uint32		both;
	const uint8 *wanted = V_DATA(query) + header;

	require_same_keys(bits, len, V_DATA(query), V_LEN(query), header);
	bits += header;
	len -= header;
	q = bits_set(wanted, len);
	both = bits_common(wanted, bits, len);
	if (GIST_LEAF(entry))
	{
		uint32		x = bits_set(bits, len);

		return tanimoto ? tanimoto_from(q, x, both) : dice_from(q, x, both);
	}
	if (q == 0)
		return 0.0;
	return tanimoto ? (double) both / (double) q : dice_from(q, both, both);
}

static Datum
bits_consistent(FunctionCallInfo fcinfo, size_t header)
{
	GISTENTRY  *entry = (GISTENTRY *) PG_GETARG_POINTER(0);
	struct varlena *query = ARG_VARLENA(1);
	StrategyNumber strategy = (StrategyNumber) PG_GETARG_UINT16(2);
	bool	   *recheck = (bool *) PG_GETARG_POINTER(4);

	*recheck = false;
	switch (strategy)
	{
		case BFP_TANIMOTO_STRATEGY:
			PG_RETURN_BOOL(bfp_entry_similarity(entry, query, true, header) >= zchem_tanimoto_threshold);
		case BFP_DICE_STRATEGY:
			PG_RETURN_BOOL(bfp_entry_similarity(entry, query, false, header) >= zchem_dice_threshold);
		default:
			elog(ERROR, "unknown strategy number: %d", strategy);
	}
	PG_RETURN_BOOL(false);
}

PG_FUNCTION_INFO_V1(gbfp_consistent);
Datum
gbfp_consistent(PG_FUNCTION_ARGS)
{
	return bits_consistent(fcinfo, 0);
}

PG_FUNCTION_INFO_V1(gtfp_consistent);
Datum
gtfp_consistent(PG_FUNCTION_ARGS)
{
	return bits_consistent(fcinfo, TFP_HEADER);
}

/*
 * What a tfp index holds: the operator class option `fingerprint`, written
 * as the text form of a tfp without its bits (`morgan(2,2048)`).
 *
 * The tree functions cannot be what refuses another kind of fingerprint:
 * GiST calls none of them while the root is the only page, so a small index
 * would take anything, and the first page split, on some later row, would
 * be what fails. Every key passes `compress`, whatever the size of the tree.
 */
typedef struct TfpGistOptions
{
	int32		vl_len_;		/* varlena header (do not touch directly!) */
	int			fingerprint;	/* offset of the string */
} TfpGistOptions;

#define TFP_GIST_DEFAULT "morgan(2,2048)"

/* The header `text` describes, or what is wrong with the text. */
static const char *
tfp_header_described(const char *text, uint8 *header)
{
	const char *open = strchr(text, '(');
	const char *p;
	int			kind = open == NULL ? -1 : tfp_kind_named(text, (size_t) (open - text));
	uint32		param = 0;
	uint32		bits = 0;
	struct varlena *value;
	const char *fault;

	if (kind < 0)
		return "expected KIND(...) with a known kind";
	p = open + 1;
	if ((tfp_kinds[kind].param != NULL && !tfp_number(&p, ',', 0xffff, &param)) ||
		!tfp_number(&p, ')', TFP_MAX_BITS, &bits) || *p != '\0')
		return tfp_kinds[kind].param != NULL ? "expected KIND(PARAMETER,BITS)" : "expected KIND(BITS)";
	/* A fingerprint with no bit set has every fault the header can have. */
	value = tfp_alloc(kind, param, bits, (bits + 7) / 8);
	fault = tfp_fault((const uint8 *) VARDATA(value), TFP_HEADER + (bits + 7) / 8);
	memcpy(header, VARDATA(value), TFP_HEADER);
	pfree(value);
	return fault;
}

static void
tfp_gist_validate(const char *value)
{
	uint8		header[TFP_HEADER];
	const char *fault = tfp_header_described(value, header);

	if (fault != NULL)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
				 errmsg("invalid value for \"fingerprint\": %s", fault),
				 errhint("Write the kind, its parameter and the number of bits as tfp does, for example morgan(2,2048) or maccs(167).")));
}

PG_FUNCTION_INFO_V1(gtfp_options);
Datum
gtfp_options(PG_FUNCTION_ARGS)
{
	local_relopts *relopts = (local_relopts *) PG_GETARG_POINTER(0);

	init_local_reloptions(relopts, sizeof(TfpGistOptions));
	add_local_string_reloption(relopts, "fingerprint",
							   "kind, parameter and number of bits of the fingerprints in the index",
							   TFP_GIST_DEFAULT, tfp_gist_validate, NULL,
							   offsetof(TfpGistOptions, fingerprint));
	PG_RETURN_VOID();
}

/* Stores a fingerprint as it is, if it is what the index holds. */
PG_FUNCTION_INFO_V1(gtfp_compress);
Datum
gtfp_compress(PG_FUNCTION_ARGS)
{
	GISTENTRY  *entry = (GISTENTRY *) PG_GETARG_POINTER(0);
	uint8	   *wanted = (uint8 *) fcinfo->flinfo->fn_extra;
	struct varlena *key;

	if (!entry->leafkey)
		PG_RETURN_POINTER(entry);

	if (wanted == NULL)
	{
		const char *text = TFP_GIST_DEFAULT;
		const char *fault;

		if (PG_HAS_OPCLASS_OPTIONS())
		{
			TfpGistOptions *options = (TfpGistOptions *) PG_GET_OPCLASS_OPTIONS();

			text = GET_STRING_RELOPTION(options, fingerprint);
		}
		wanted = (uint8 *) MemoryContextAlloc(fcinfo->flinfo->fn_mcxt, TFP_HEADER);
		fault = tfp_header_described(text, wanted);
		if (fault != NULL)
			elog(ERROR, "operator class option \"fingerprint\" is \"%s\": %s", text, fault);
		fcinfo->flinfo->fn_extra = wanted;
	}

	key = (struct varlena *) PG_DETOAST_DATUM_PACKED(entry->key);
	if (V_LEN(key) < TFP_HEADER || memcmp(V_DATA(key), wanted, TFP_HEADER) != 0)
	{
		char		found[TFP_DESCRIPTION];
		char		held[TFP_DESCRIPTION];

		tfp_describe(V_DATA(key), V_LEN(key), found);
		tfp_describe(wanted, TFP_HEADER, held);
		ereport(ERROR,
				(errcode(ERRCODE_DATA_EXCEPTION),
				 errmsg("fingerprint is %s, the index holds %s", found, held),
				 errhint("An index holds one kind of fingerprint, which the operator class option says: USING gist (column gist_tfp_ops (fingerprint = '%s')). For several kinds in one column, give each a partial index.", found)));
	}
	PG_RETURN_POINTER(entry);
}

/* The key is the fingerprint, so an index-only scan can return it. */
PG_FUNCTION_INFO_V1(gtfp_fetch);
Datum
gtfp_fetch(PG_FUNCTION_ARGS)
{
	PG_RETURN_POINTER(PG_GETARG_POINTER(0));
}

static Datum
bits_distance(FunctionCallInfo fcinfo, size_t header)
{
	GISTENTRY  *entry = (GISTENTRY *) PG_GETARG_POINTER(0);
	struct varlena *query = ARG_VARLENA(1);
	StrategyNumber strategy = (StrategyNumber) PG_GETARG_UINT16(2);
	bool	   *recheck = (bool *) PG_GETARG_POINTER(4);

	*recheck = false;
	switch (strategy)
	{
		case BFP_TANIMOTO_DIST_STRATEGY:
			PG_RETURN_FLOAT8(1.0 - bfp_entry_similarity(entry, query, true, header));
		case BFP_DICE_DIST_STRATEGY:
			PG_RETURN_FLOAT8(1.0 - bfp_entry_similarity(entry, query, false, header));
		default:
			elog(ERROR, "unknown strategy number: %d", strategy);
	}
	PG_RETURN_FLOAT8(0.0);
}

PG_FUNCTION_INFO_V1(gbfp_distance);
Datum
gbfp_distance(PG_FUNCTION_ARGS)
{
	return bits_distance(fcinfo, 0);
}

PG_FUNCTION_INFO_V1(gtfp_distance);
Datum
gtfp_distance(PG_FUNCTION_ARGS)
{
	return bits_distance(fcinfo, TFP_HEADER);
}
