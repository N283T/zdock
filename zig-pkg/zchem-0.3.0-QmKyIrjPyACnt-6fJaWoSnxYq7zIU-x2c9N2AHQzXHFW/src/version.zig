//! The version of zchem, the one place it is written in Zig code.
//! `build.zig` refuses to build when it differs from `build.zig.zon`; a
//! release also changes `python/pyproject.toml` (and `python/uv.lock`), the
//! module magic in `pg/src/zchem_pg.c` and, when the extension's SQL
//! changed, `default_version` in `pg/zchem.control` with an upgrade script
//! `pg/sql/zchem--OLD--NEW.sql` that `build.zig` installs.

pub const string = "0.3.0";
