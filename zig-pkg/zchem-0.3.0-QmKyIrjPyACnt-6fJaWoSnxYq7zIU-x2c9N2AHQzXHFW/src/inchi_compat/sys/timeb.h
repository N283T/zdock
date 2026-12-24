/* Stand-in for <sys/timeb.h>, which the InChI library's ichicano.c includes
 * unconditionally but, compiled with COMPILE_ANSI_ONLY (see build.zig),
 * never uses. The macOS headers Zig ships for cross-compilation do not
 * have it; build.zig puts this directory on the include path for macOS
 * targets only. */
