/* Compiled with the IUPAC InChI library when zchem is built with
 * -Dinchi=PATH (see build.zig): the library version and the sizes of the
 * structures src/inchi.zig declares, so that a mismatch is caught by a
 * test rather than by corrupted memory. */

#include <stddef.h>

#include "bcf_s.h"
#include "inchi_api.h"

/* util.c: the integer average mass the library measures isotopic shifts
 * from (what GetStructFromINCHI's isotopic_mass is relative to). */
int get_atomic_mass(const char *elname);

const char *zchem_inchi_version(void) { return CURRENT_VER; }

int zchem_inchi_average_mass(const char *elname) { return get_atomic_mass(elname); }

size_t zchem_inchi_sizeof(int which) {
    switch (which) {
    case 0: return sizeof(inchi_Atom);
    case 1: return sizeof(inchi_Stereo0D);
    case 2: return sizeof(inchi_Input);
    case 3: return sizeof(inchi_Output);
    case 4: return sizeof(inchi_InputINCHI);
    case 5: return sizeof(inchi_OutputStruct);
    default: return 0;
    }
}
