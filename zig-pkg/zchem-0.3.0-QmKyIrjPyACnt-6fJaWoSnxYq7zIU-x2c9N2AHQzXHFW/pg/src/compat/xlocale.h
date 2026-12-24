/*
 * glibc 2.26 removed <xlocale.h>; what it declared is in <locale.h>. A
 * PostgreSQL built against an older glibc (conda-forge's is) still includes
 * it from c.h. Only on the include path when building for Linux.
 */
#include <locale.h>
