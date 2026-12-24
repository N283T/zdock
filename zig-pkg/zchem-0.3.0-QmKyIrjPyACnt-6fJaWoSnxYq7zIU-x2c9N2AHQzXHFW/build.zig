const std = @import("std");

comptime {
    // One version: `src/version.zig` is what the code reports.
    if (!std.mem.eql(u8, @import("build.zig.zon").version, @import("src/version.zig").string))
        @compileError("build.zig.zon and src/version.zig name different versions");
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const library = b.addModule("zchem", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    const inchi_source = b.option([]const u8, "inchi", "Path to an IUPAC InChI source tree (1.07.x) to build zchem.inchi with");
    const inchi_library = addInchi(b, inchi_source, library, target, optimize);

    const exe = b.addExecutable(.{
        .name = "zchem",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "zchem", .module = library }},
        }),
    });
    b.installArtifact(exe);

    const run = b.addRunArtifact(exe);
    run.step.dependOn(b.getInstallStep());
    run.addPassthruArgs();
    b.step("run", "Run zchem").dependOn(&run.step);

    const test_filters = b.option([]const []const u8, "test-filter", "Run only the tests whose names contain this text") orelse &.{};
    const tests = b.addTest(.{ .root_module = library, .filters = test_filters });
    const test_step = b.step("test", "Run library tests and the command line tool's own tests");
    test_step.dependOn(&b.addRunArtifact(tests).step);
    // The tests in `src/main.zig` and the `src/cli_*.zig` files it imports.
    const cli_tests = b.addTest(.{ .root_module = exe.root_module, .filters = test_filters });
    test_step.dependOn(&b.addRunArtifact(cli_tests).step);
    // The test executable as a file, to run on another machine: with
    // `-Dtarget=aarch64-linux-musl` it runs in a Linux container
    // (`scripts/check_linux.py`).
    const install_tests = b.addInstallArtifact(tests, .{ .dest_sub_path = "zchem-test" });
    b.step("test-bin", "Install the library tests as zig-out/bin/zchem-test without running them").dependOn(&install_tests.step);

    addPgExtension(b, library, target, optimize);
    addCLibrary(b, target, optimize, inchi_library);
    addWasm(b, optimize, inchi_source);
    addGuide(b, library, exe, target, optimize);
}

/// `zig build test-guide` compiles and runs the Zig examples of the user
/// guide (`docs/guide/examples/zig`, one `test` block each) against the
/// `zchem` module. `zig build check-docs` builds the command line tool, the
/// C library and the wasm module and runs `scripts/check_guide.py`: every
/// `console` block of `docs/guide` is executed and its output compared, and
/// every excerpt is compared with its source file.
fn addGuide(
    b: *std.Build,
    library: *std.Build.Module,
    exe: *std.Build.Step.Compile,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
) void {
    // `-Dguide=NAME` runs only `docs/guide/examples/zig/NAME.zig`.
    const only = b.option([]const u8, "guide", "Run one guide example (a file name without .zig) instead of all");
    const root = if (only) |name| b.fmt("docs/guide/examples/zig/{s}.zig", .{name}) else "docs/guide/examples/zig/all.zig";
    const examples = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path(root),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zchem", .module = library }},
    }) });
    b.step("test-guide", "Compile and run the Zig examples of the user guide").dependOn(&b.addRunArtifact(examples).step);

    const step = b.step("check-docs", "Run every example of the user guide (scripts/check_guide.py)");
    const python = b.findProgram(.{ .names = &.{"python3"} }) orelse {
        step.dependOn(&b.addFail("check-docs needs python3 on PATH").step);
        return;
    };
    const run = b.addSystemCommand(&.{ python, "scripts/check_guide.py", "--bin" });
    run.addDirectoryArg2(exe.getEmittedBinDirectory(), .{});
    run.setCwd(b.path("."));
    // The C, Python and JavaScript examples need the libraries installed.
    for ([_][]const u8{ "lib", "wasm" }) |name| {
        if (b.top_level_steps.get(name)) |top| run.step.dependOn(&top.step);
    }
    step.dependOn(&run.step);

    // `zig build test-cli`: the command line tool's handling of its input
    // and output files, exit statuses and messages (scripts/check_cli.py).
    const cli_step = b.step("test-cli", "Check the command line tool's exit statuses and messages (scripts/check_cli.py)");
    const cli_run = b.addSystemCommand(&.{ python, "scripts/check_cli.py", "--bin" });
    cli_run.addDirectoryArg2(exe.getEmittedBinDirectory(), .{});
    cli_run.setCwd(b.path("."));
    cli_step.dependOn(&cli_run.step);
}

/// `-Dinchi=PATH`: InChI and InChIKey (`zchem.inchi`) through the IUPAC InChI
/// library, compiled from its source tree at PATH (a checkout of
/// https://github.com/IUPAC-InChI/InChI, 1.07.2 or later, the directory that
/// holds `INCHI-1-SRC`) into a static library linked into the `zchem`
/// module. Without the option nothing of it is built, and `zchem.inchi`
/// returns `error.InchiNotAvailable` (`zchem.inchi.available` is false).
fn addInchi(b: *std.Build, source: ?[]const u8, library: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) ?*std.Build.Step.Compile {
    const options = b.addOptions();
    options.addOption(bool, "inchi", source != null);
    library.addOptions("zchem_options", options);
    const root = source orelse return null;

    const src = b.pathJoin(&.{ root, "INCHI-1-SRC" });
    const base = b.pathJoin(&.{ src, "INCHI_BASE", "src" });
    const api = b.pathJoin(&.{ src, "INCHI_API", "libinchi", "src" });
    const wasm = target.result.cpu.arch.isWasm();
    const module = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true, .pic = if (wasm) null else true });
    // The library's own build (INCHI_API/libinchi/src/CMakeLists.txt) uses
    // these defines; its code has undefined behaviour that Zig's default
    // C sanitizer would trap on in Debug builds.
    const flags = [_][]const u8{ "-std=gnu11", "-fno-strict-aliasing", "-fno-sanitize=undefined", "-w" };
    module.addCMacro("TARGET_API_LIB", "");
    module.addCMacro("COMPILE_ANSI_ONLY", "");
    module.addIncludePath(.{ .cwd_relative = base });
    if (target.result.os.tag.isDarwin()) module.addIncludePath(b.path("src/inchi_compat"));
    module.addCSourceFiles(.{ .root = .{ .cwd_relative = base }, .files = &inchi_base_files, .flags = &flags });
    module.addCSourceFiles(.{ .root = .{ .cwd_relative = api }, .files = &inchi_api_files, .flags = &flags });
    // Version and struct sizes, so that the Zig declarations can be checked.
    module.addCSourceFile(.{ .file = b.path("src/inchi_shim.c"), .flags = &flags });
    const lib = b.addLibrary(.{ .name = "inchi", .linkage = .static, .root_module = module });
    library.link_libc = true;
    library.linkLibrary(lib);
    return lib;
}

/// `INCHI_BASE/src` files of the library's CMake build, without
/// `inchi_gui.c` (the Windows GUI). The IXA interface (`libinchi/src/ixa`)
/// is left out as well; zchem uses the classic structure API only.
const inchi_base_files = [_][]const u8{
    "bcf_s.c",    "ichi_bns.c",    "ichi_io.c",          "ichican2.c", "ichicano.c", "ichicans.c",
    "ichierr.c",  "ichiisot.c",    "ichimak2.c",         "ichimake.c", "ichimap1.c", "ichimap2.c",
    "ichimap4.c", "ichinorm.c",    "ichiparm.c",         "ichiprt1.c", "ichiprt2.c", "ichiprt3.c",
    "ichiqueu.c", "ichiread.c",    "ichiring.c",         "ichirvr1.c", "ichirvr2.c", "ichirvr3.c",
    "ichirvr4.c", "ichirvr5.c",    "ichirvr6.c",         "ichirvr7.c", "ichisort.c", "ichister.c",
    "ichitaut.c", "ikey_base26.c", "ikey_dll.c",         "mol2atom.c", "mol_fmt1.c", "mol_fmt2.c",
    "mol_fmt3.c", "mol_fmt4.c",    "permutation_util.c", "readinch.c", "runichi.c",  "runichi2.c",
    "runichi3.c", "runichi4.c",    "sha2.c",             "strutil.c",  "util.c",
};

/// `INCHI_API/libinchi/src` files: the structure, InChI and InChIKey API.
const inchi_api_files = [_][]const u8{
    "ichilnct.c", "inchi_dll.c", "inchi_dll_a.c", "inchi_dll_a2.c", "inchi_dll_b.c", "inchi_dll_main.c",
};

/// `zig build lib`: `libzchem` as a static and a shared library with the C
/// interface of `include/zchem.h`. `zig build test-c` runs `capi/test.c`
/// against the static one.
fn addCLibrary(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, inchi_library: ?*std.Build.Step.Compile) void {
    const step = b.step("lib", "Build libzchem (C interface) and install it with include/zchem.h");
    var static: ?*std.Build.Step.Compile = null;
    // `c_api.zig` includes `root.zig` by path, so it needs its own options:
    // the C interface has InChI when the build has (`-Dinchi=PATH`), and
    // `libinchi.a` is installed next to `libzchem.a`, which needs it.
    const options = b.addOptions();
    options.addOption(bool, "inchi", inchi_library != null);
    if (inchi_library) |inchi| step.dependOn(&b.addInstallArtifact(inchi, .{}).step);
    for ([_]std.builtin.LinkMode{ .static, .dynamic }) |linkage| {
        const lib = b.addLibrary(.{
            .name = "zchem",
            .linkage = linkage,
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/c_api.zig"),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
                // A static library may end up in a shared one.
                .pic = true,
            }),
        });
        lib.root_module.addOptions("zchem_options", options);
        if (inchi_library) |inchi| {
            lib.root_module.linkLibrary(inchi);
        }
        step.dependOn(&b.addInstallArtifact(lib, .{}).step);
        if (linkage == .static) static = lib;
    }
    step.dependOn(&b.addInstallHeaderFile(b.path("include/zchem.h"), "zchem.h").step);

    const test_module = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true });
    test_module.addCSourceFile(.{ .file = b.path("capi/test.c"), .flags = &.{ "-std=c99", "-Wall", "-Wextra", "-Werror" } });
    test_module.addIncludePath(b.path("include"));
    test_module.linkLibrary(static.?);
    const test_exe = b.addExecutable(.{ .name = "zchem-c-test", .root_module = test_module });
    b.step("test-c", "Run the tests of the C interface").dependOn(&b.addRunArtifact(test_exe).step);
}

/// `zig build pg -Dpg-config=/path/to/pg_config`: the PostgreSQL extension
/// (see `pg/README.md`), built against the server that `pg_config` belongs
/// to. The files end up in `zig-out/pg`, laid out like an installation:
/// `lib/zchem.{so,dylib}` and `share/extension/zchem.control`, `zchem--*.sql`.
fn addPgExtension(
    b: *std.Build,
    library: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
) void {
    const step = b.step("pg", "Build the PostgreSQL extension (needs -Dpg-config)");
    const pg_config = b.option([]const u8, "pg-config", "pg_config of the PostgreSQL to build the extension for") orelse {
        step.dependOn(&b.addFail("the pg step needs -Dpg-config=/path/to/pg_config").step);
        return;
    };
    const include_dir = std.mem.trim(u8, b.run(&.{ pg_config, "--includedir-server" }), " \r\n");

    const module = b.createModule(.{
        .root_source_file = b.path("pg/src/glue.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "zchem", .module = library }},
    });
    module.addIncludePath(.{ .cwd_relative = include_dir });
    if (target.result.os.tag == .linux) module.addIncludePath(b.path("pg/src/compat"));
    module.addCSourceFile(.{
        .file = b.path("pg/src/zchem_pg.c"),
        .flags = &.{ "-std=gnu11", "-fno-strict-aliasing", "-fwrapv", "-Wall", "-Wmissing-prototypes" },
    });

    const lib = b.addLibrary(.{ .name = "zchem", .linkage = .dynamic, .root_module = module });
    // The server's own symbols are resolved when it loads the module.
    lib.linker_allow_shlib_undefined = true;

    // PostgreSQL loads `zchem` plus the platform's suffix, without `lib`.
    const suffix = if (target.result.os.tag.isDarwin()) ".dylib" else target.result.dynamicLibSuffix();
    const install_lib = b.addInstallFileWithDir(lib.getEmittedBin(), .{ .custom = "pg/lib" }, b.fmt("zchem{s}", .{suffix}));
    step.dependOn(&install_lib.step);
    step.dependOn(&b.addInstallFileWithDir(b.path("pg/zchem.control"), .{ .custom = "pg/share/extension" }, "zchem.control").step);
    // The first version and the scripts that bring it up to the current one:
    // `CREATE EXTENSION` runs them in turn, `ALTER EXTENSION zchem UPDATE`
    // the ones an installation lacks.
    for ([_][]const u8{ "zchem--0.1.sql", "zchem--0.1--0.2.sql", "zchem--0.2--0.3.sql" }) |name| {
        step.dependOn(&b.addInstallFileWithDir(b.path(b.fmt("pg/sql/{s}", .{name})), .{ .custom = "pg/share/extension" }, name).step);
    }
}

/// `zig build wasm`: `zig-out/wasm/zchem.wasm`, the library for browsers and
/// Node (`src/wasm_api.zig`, wrapped by `web/zchem.js`). Built for
/// `wasm32-freestanding`, `ReleaseSmall` unless `-Doptimize` says otherwise.
/// `-Dwasm-profile=small` leaves out the RDKit descriptor list,
/// fingerprints, standardization and 3D embedding; `-Dwasm-mordred` adds
/// mordred's 2D descriptors. `zig build test-wasm` runs `web/test.mjs` with
/// Node against the build.
fn addWasm(b: *std.Build, optimize: std.lang.Optimize, inchi_source: ?[]const u8) void {
    const Profile = enum { full, small };
    const profile = b.option(Profile, "wasm-profile", "Features of the wasm build: full (default) or small") orelse .full;
    const mordred = b.option(bool, "wasm-mordred", "Include mordred's 2D descriptors in the wasm build") orelse false;
    const wasm_optimize: std.lang.Optimize = if (b.user_input_options.contains("optimize")) optimize else .small;
    // InChI is C that needs a C library: with it the module is built for
    // WASI (as a reactor: no `main`, the exports are called as before) and
    // imports a few `wasi_snapshot_preview1` functions, which `web/zchem.js`
    // supplies.
    const inchi = (b.option(bool, "wasm-inchi", "Include InChI in the wasm build (needs -Dinchi=PATH)") orelse false) and inchi_source != null;
    const wasm_target = b.resolveTargetQuery(.{ .cpu_arch = .wasm32, .os_tag = if (inchi) .wasi else .freestanding });

    const options = b.addOptions();
    options.addOption(bool, "full", profile == .full);
    options.addOption(bool, "mordred", mordred);
    options.addOption(bool, "inchi", inchi);

    const exe = b.addExecutable(.{
        .name = "zchem",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/wasm_api.zig"),
            .target = wasm_target,
            .optimize = wasm_optimize,
            .single_threaded = true,
            .imports = &.{.{ .name = "wasm_options", .module = options.createModule() }},
        }),
    });
    _ = addInchi(b, if (inchi) inchi_source else null, exe.root_module, wasm_target, wasm_optimize);
    if (inchi) exe.wasi_exec_model = .reactor;
    exe.entry = .disabled;
    exe.rdynamic = true;
    // Deep recursion (canonical ranking, ring perception) needs more than
    // the default 1 MiB of stack.
    exe.stack_size = 8 * 1024 * 1024;
    const install = b.addInstallArtifact(exe, .{ .dest_dir = .{ .override = .{ .custom = "wasm" } } });
    const step = b.step("wasm", "Build zig-out/wasm/zchem.wasm (WebAssembly for browsers and Node)");
    step.dependOn(&install.step);

    const test_step = b.step("test-wasm", "Build the wasm module and run web/test.mjs with Node");
    const node = b.findProgram(.{ .names = &.{"node"} }) orelse {
        test_step.dependOn(&b.addSystemCommand(&.{ "echo", "test-wasm: node is not on PATH, skipping the wasm tests" }).step);
        return;
    };
    const run = b.addSystemCommand(&.{ node, "web/test.mjs" });
    run.step.dependOn(&install.step);
    run.step.dependOn(b.getInstallStep());
    test_step.dependOn(&run.step);
}
