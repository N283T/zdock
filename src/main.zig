//! `zdock` CLI:
//!   zdock vina   -r receptor.pdb (-l ligand.sdf | --ligands library.sdf) [options]
//!   zdock matcha -r receptor.pdb -l ligand.sdf (--esm-weights model.safetensors | --esm-emb emb.npy) [options]
//!   zdock esm2   --weights model.safetensors --seq <AA...> -o out.npy [--gpu|--cpu]
//!   zdock gnina  -r receptor.pdb -l ligand.sdf [--gpu|--cpu] [options]

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const zdock = @import("zdock");

const usage =
    \\zdock - pure-Zig AutoDock Vina / smina, LigandPro/Matcha, ESM2-35M & GNINA 3D CNN
    \\
    \\Usage:
    \\  zdock vina   -r receptor.pdb (-l ligand.sdf | --ligands library.sdf) [-o out.sdf] [options]
    \\  zdock matcha -r receptor.pdb -l ligand.sdf (--esm-weights model.safetensors | --esm-emb emb.npy) [options]
    \\  zdock esm2   --weights model.safetensors --seq <AA...> -o out.npy [--gpu|--cpu]
    \\  zdock gnina  -r receptor.pdb -l ligand.sdf [--gpu|--cpu] [options]
    \\
    \\Vina options:
    \\  -r, --receptor PATH       Receptor PDB file (heavy atoms)
    \\  -l, --ligand PATH         Ligand SDF file (with 3D coords)
    \\  --ligands PATH            Multi-record SDF library for grid-reused virtual screening
    \\  -o, --out PATH            Output docked poses SDF
    \\  --center x,y,z            Search box center (Å)
    \\  --size sx,sy,sz           Search box dimensions (Å, default 20,20,20)
    \\  --autobox-ligand PATH     Center & size box from reference ligand SDF (+4 Å pad)
    \\  --exhaustiveness N        Number of independent ILS runs (default 8)
    \\  --num-modes N             Max clustered output poses (default 9)
    \\  --seed N                  RNG seed (default 42)
    \\  --threads N               Worker threads (default auto)
    \\  --score-only              Evaluate exact Vina score (or fast grid score with --ligands)
    \\  --local-only              Exact local BFGS minimization from input pose
    \\  --score-gnina             Also score poses with GNINA 3D CNN
    \\  --gnina-weights-dir PATH  Dir with GNINA .safetensors (default ~/.cache/zdock/gnina/safetensors)
    \\  --cnn NAME                GNINA model or 'default' 5-model ensemble (default: default)
    \\  --device auto|cuda|metal|cpu  Select compute backend (default: auto; --gpu/--cpu aliases)
    \\  --json PATH               Write summary/score breakdown as JSON
    \\
    \\Matcha options:
    \\  -r, --receptor PATH       Receptor PDB file
    \\  -l, --ligand PATH         Ligand SDF file (with 3D coords)
    \\  --esm-weights PATH        Standalone ESM2-t12-35M safetensors (zero Python deps!)
    \\  --esm-emb PATH            Precomputed residue embeddings (.npy float32 [N_res, 480])
    \\  --weights-dir PATH        Dir with stage{1,2,3}/model.safetensors (default ~/.cache/zdock/matcha)
    \\  -o, --out PATH            Output docked pose SDF (ranked when --num-poses > 1)
    \\  --chains A,B              Filter receptor PDB to listed chain IDs
    \\  --center x,y,z            Optional pocket center (Å) to initialize ligand centroid
    \\  --autobox-ligand PATH     Set initial pocket center from reference ligand SDF
    \\  --stage 1|2|3|all         Run single stage or full 3-stage pipeline (default all)
    \\  --num-steps N             Euler ODE steps per stage (default 10)
    \\  --num-poses, --n-samples N  Number of pose samples (default 1)
    \\  --blind                   Randomize initial pose (tr~N(0,tr_std), SO(3), SO(2) torsions)
    \\  --tr-std FLOAT            Translation prior std (Å) for --blind (default 5.0)
    \\  --seed N                  RNG seed for --blind pose randomization (default 42)
    \\  --t FLOAT                 Timestep t for --forward-only (default 0.0)
    \\  --forward-only            Run a single forwardStep and exit (requires --stage 1|2|3)
    \\  --device auto|cuda|metal|cpu  Select compute backend (default: auto; --gpu/--cpu aliases)
    \\  --refine-vina             Run exact local Vina BFGS refinement on Matcha output
    \\  --score-gnina             Score & rank output pose(s) with GNINA 3D CNN
    \\  --gnina-weights-dir PATH  Dir with GNINA .safetensors (default ~/.cache/zdock/gnina/safetensors)
    \\  --cnn NAME                GNINA model or 'default' 5-model ensemble (default: default)
    \\  --include-hetatm          Include HETATM records when parsing receptor PDB
    \\  --dump-json PATH          Dump velocities / final poses / timings / PoseBusters as JSON
    \\
    \\ESM2-35M options:
    \\  --weights PATH            ESM2-t12-35M safetensors path
    \\  --seq AA...               Protein amino acid sequence
    \\  -o, --out PATH            Output float32 .npy path [L, 480]
    \\  --device auto|cuda|metal|cpu  Select compute backend (default: auto; --gpu/--cpu aliases)
    \\
    \\GNINA options:
    \\  -r, --receptor PATH       Receptor PDB file
    \\  -l, --ligand PATH         Ligand SDF file (with 3D coords)
    \\  --weights-dir PATH        Dir with GNINA .safetensors (default ~/.cache/zdock/gnina/safetensors)
    \\  --cnn NAME                Model name or 'default' 5-model ensemble (default: default)
    \\  --device auto|cuda|metal|cpu  Select compute backend (default: auto; --gpu/--cpu aliases)
    \\  --dump-grid PATH          Dump computed [28, 48, 48, 48] float32 grid as .npy
    \\  --json PATH               Write CNNscore / CNNaffinity / CNNvariance as JSON
    \\
;

fn parseVec3(s: []const u8) !zdock.pdb_io.Vec3 {
    var it = std.mem.splitScalar(u8, s, ',');
    const xs = it.next() orelse return error.InvalidVec3;
    const ys = it.next() orelse return error.InvalidVec3;
    const zs = it.next() orelse return error.InvalidVec3;
    if (it.next() != null) return error.InvalidVec3;
    return .{
        try std.fmt.parseFloat(f64, std.mem.trim(u8, xs, " ")),
        try std.fmt.parseFloat(f64, std.mem.trim(u8, ys, " ")),
        try std.fmt.parseFloat(f64, std.mem.trim(u8, zs, " ")),
    };
}

fn expandTilde(allocator: Allocator, path: []const u8, env_home: ?[]const u8) ![]u8 {
    if (std.mem.startsWith(u8, path, "~/")) {
        if (env_home) |h| {
            return try std.fmt.allocPrint(allocator, "{s}/{s}", .{ h, path[2..] });
        }
    }
    return try allocator.dupe(u8, path);
}

fn nowMs(io: Io) f64 {
    const ts = Io.Clock.awake.now(io);
    return @as(f64, @floatFromInt(ts.nanoseconds)) * 1e-6;
}

fn writeJsonVec3(out: *std.ArrayList(u8), alloc: Allocator, v: [3]f32) !void {
    try out.print(alloc, "[{d:.8},{d:.8},{d:.8}]", .{ v[0], v[1], v[2] });
}

fn writeJsonSliceF32(out: *std.ArrayList(u8), alloc: Allocator, vals: []const f32) !void {
    try out.append(alloc, '[');
    for (vals, 0..) |v, i| {
        if (i > 0) try out.append(alloc, ',');
        try out.print(alloc, "{d:.8}", .{v});
    }
    try out.append(alloc, ']');
}

fn runVinaLibrary(
    init: std.process.Init,
    allocator: Allocator,
    stdout: *Io.Writer,
    rec: *const zdock.pdb_io.Receptor,
    rec_types: []const zdock.vina_types.XsType,
    lib_path: []const u8,
    autobox_path: ?[]const u8,
    center: ?zdock.pdb_io.Vec3,
    size: zdock.pdb_io.Vec3,
    json_path: ?[]const u8,
    local_only: bool,
) !u8 {
    const mols = try zdock.pdb_io.loadMultiLigandSdfFile(allocator, lib_path);
    defer zdock.pdb_io.freeMols(allocator, mols);
    if (mols.len == 0) {
        try stdout.writeAll("No valid ligands found in library SDF.\n");
        return 2;
    }

    var box_center: zdock.pdb_io.Vec3 = center orelse zdock.pdb_io.molCenter(&mols[0]);
    var box_size = size;
    if (autobox_path) |ap| {
        var ref_mol = try zdock.pdb_io.loadLigandSdfFile(allocator, ap);
        defer ref_mol.deinit();
        const rc = ref_mol.coords.?;
        var lo = rc[0];
        var hi = rc[0];
        for (rc[1..]) |pt| {
            inline for (0..3) |k| {
                if (pt[k] < lo[k]) lo[k] = pt[k];
                if (pt[k] > hi[k]) hi[k] = pt[k];
            }
        }
        const pad: f64 = 4.0;
        box_center = .{ 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]) };
        box_size = .{ @max(14.0, (hi[0] - lo[0]) + 2.0 * pad), @max(14.0, (hi[1] - lo[1]) + 2.0 * pad), @max(14.0, (hi[2] - lo[2]) + 2.0 * pad) };
    }

    // Build ONE shared 3D AffinityGrid covering ALL 17 XS atom types once.
    var all_types: [zdock.vina_types.XsType.count]zdock.vina_types.XsType = undefined;
    for (0..zdock.vina_types.XsType.count) |ti| all_types[ti] = @fromBackingInt(@intCast(ti));
    const tg0 = nowMs(init.io);
    var aff_grid = try zdock.grid.AffinityGrid.build(allocator, rec.atoms, rec_types, &all_types, .{ .center = box_center, .size = box_size }, 0.375);
    defer aff_grid.deinit();
    const grid_ms = nowMs(init.io) - tg0;

    // Pre-featurize types & torsion trees so scoring measures pure screening throughput.
    const LigEntry = struct {
        idx: usize,
        n_atoms: usize,
        types: []zdock.vina_types.XsType,
        tree: zdock.torsion_tree.TorsionTree,
        affinity: f64,
    };
    const entries = try allocator.alloc(LigEntry, mols.len);
    var n_built: usize = 0;
    defer {
        for (0..n_built) |i| {
            allocator.free(entries[i].types);
            entries[i].tree.deinit();
        }
        allocator.free(entries);
    }
    for (mols, 0..) |*m, idx| {
        const lt = try zdock.vina_types.typeLigand(allocator, m);
        errdefer allocator.free(lt);
        const tr = try zdock.torsion_tree.TorsionTree.build(allocator, m);
        entries[idx] = .{
            .idx = idx,
            .n_atoms = m.atoms.items.len,
            .types = lt,
            .tree = tr,
            .affinity = 0.0,
        };
        n_built = idx + 1;
    }

    const ts0 = nowMs(init.io);
    if (local_only) {
        for (entries) |*e| {
            const p = try zdock.search.refineLocal(allocator, rec, rec_types, &e.tree, e.types, 40);
            defer allocator.free(p.coords);
            e.affinity = p.score.affinity;
        }
    } else {
        for (entries) |*e| {
            const coords = mols[e.idx].coords.?;
            var e_inter: f64 = 0.0;
            for (coords, e.types) |c, t| {
                e_inter += aff_grid.evalPoint(t, c, null);
            }
            const norm = 1.0 + zdock.vina_score.w_rot * @as(f64, @floatFromInt(e.tree.nTorsions()));
            e.affinity = e_inter / norm;
        }
    }
    const score_ms = nowMs(init.io) - ts0;
    const lig_per_s = if (score_ms > 0.0) @as(f64, @floatFromInt(mols.len)) / (score_ms * 1e-3) else 0.0;

    std.mem.sort(LigEntry, entries, {}, struct {
        fn less(_: void, a: LigEntry, b: LigEntry) bool {
            return a.affinity < b.affinity;
        }
    }.less);

    try stdout.print("Screened {d} ligand(s) (mode={s}) | grid={d:.1} ms | score={d:.2} ms ({d:.0} lig/s)\n", .{
        mols.len, if (local_only) "local-only" else "grid-score", grid_ms, score_ms, lig_per_s,
    });
    const show = @min(entries.len, 10);
    try stdout.writeAll("rank | idx  | affinity (kcal/mol) | n_rot | n_atoms\n");
    for (entries[0..show], 0..) |e, rk| {
        try stdout.print("{d:4} | {d:4} | {d:19.4} | {d:5} | {d}\n", .{
            rk + 1, e.idx, e.affinity, e.tree.nTorsions(), e.n_atoms,
        });
    }
    if (json_path) |jp| {
        const j = try std.fmt.allocPrint(allocator,
            \\{{"n_ligands":{d},"mode":"{s}","grid_ms":{d:.3},"score_ms":{d:.3},"lig_per_s":{d:.2},"best_affinity":{d:.6},"best_idx":{d}}}
            \\
        , .{ mols.len, if (local_only) "local-only" else "grid-score", grid_ms, score_ms, lig_per_s, entries[0].affinity, entries[0].idx });
        defer allocator.free(j);
        try zdock.pdb_io.writeFile(jp, j);
    }
    return 0;
}

fn runVina(
    init: std.process.Init,
    allocator: Allocator,
    stdout: *Io.Writer,
    stderr: *Io.Writer,
    args: []const [:0]const u8,
) !u8 {
    var receptor_path: ?[]const u8 = null;
    var ligand_path: ?[]const u8 = null;
    var ligands_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var autobox_path: ?[]const u8 = null;
    var json_path: ?[]const u8 = null;
    var gnina_dir_arg: ?[]const u8 = null;
    var cnn_name: []const u8 = "default";
    var center: ?zdock.pdb_io.Vec3 = null;
    var size: zdock.pdb_io.Vec3 = .{ 20.0, 20.0, 20.0 };
    var cfg: zdock.search.SearchConfig = .{};
    var score_only = false;
    var local_only = false;
    var score_gnina = false;
    var device_mode: zdock.metal_matcha.DeviceMode = .auto;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "-r") or std.mem.eql(u8, a, "--receptor")) {
            i += 1;
            receptor_path = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "-l") or std.mem.eql(u8, a, "--ligand")) {
            i += 1;
            ligand_path = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--ligands")) {
            i += 1;
            ligands_path = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "-o") or std.mem.eql(u8, a, "--out")) {
            i += 1;
            out_path = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--center")) {
            i += 1;
            center = try parseVec3(if (i < args.len) args[i] else return error.MissingArg);
        } else if (std.mem.eql(u8, a, "--size")) {
            i += 1;
            size = try parseVec3(if (i < args.len) args[i] else return error.MissingArg);
        } else if (std.mem.eql(u8, a, "--autobox-ligand")) {
            i += 1;
            autobox_path = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--exhaustiveness")) {
            i += 1;
            cfg.exhaustiveness = try std.fmt.parseInt(usize, if (i < args.len) args[i] else return error.MissingArg, 10);
        } else if (std.mem.eql(u8, a, "--num-modes")) {
            i += 1;
            cfg.num_modes = try std.fmt.parseInt(usize, if (i < args.len) args[i] else return error.MissingArg, 10);
        } else if (std.mem.eql(u8, a, "--seed")) {
            i += 1;
            cfg.seed = try std.fmt.parseInt(u64, if (i < args.len) args[i] else return error.MissingArg, 10);
        } else if (std.mem.eql(u8, a, "--threads")) {
            i += 1;
            cfg.threads = try std.fmt.parseInt(usize, if (i < args.len) args[i] else return error.MissingArg, 10);
        } else if (std.mem.eql(u8, a, "--mc-steps")) {
            i += 1;
            cfg.mc_steps = try std.fmt.parseInt(usize, if (i < args.len) args[i] else return error.MissingArg, 10);
        } else if (std.mem.eql(u8, a, "--score-only")) {
            score_only = true;
        } else if (std.mem.eql(u8, a, "--local-only")) {
            local_only = true;
        } else if (std.mem.eql(u8, a, "--score-gnina")) {
            score_gnina = true;
        } else if (std.mem.eql(u8, a, "--gnina-weights-dir")) {
            i += 1;
            gnina_dir_arg = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--cnn")) {
            i += 1;
            cnn_name = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--device")) {
            i += 1;
            const dv = if (i < args.len) args[i] else return error.MissingArg;
            device_mode = zdock.metal_matcha.DeviceMode.parse(dv) orelse {
                try stderr.print("zdock: invalid --device '{s}' (expected auto|cuda|metal|cpu)\n", .{dv});
                return 2;
            };
        } else if (std.mem.eql(u8, a, "--gpu")) {
            device_mode = .auto;
        } else if (std.mem.eql(u8, a, "--cpu")) {
            device_mode = .cpu;
        } else if (std.mem.eql(u8, a, "--json")) {
            i += 1;
            json_path = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            try stdout.writeAll(usage);
            return 0;
        } else {
            try stderr.print("zdock vina: unknown option '{s}'\n", .{a});
            return 2;
        }
    }

    const rpath = receptor_path orelse {
        try stderr.writeAll("zdock vina: -r/--receptor is required\n");
        return 2;
    };
    var rec = try zdock.pdb_io.loadPdbFile(allocator, rpath, false);
    defer rec.deinit();
    const rec_types = try zdock.vina_types.typeReceptor(allocator, &rec);
    defer allocator.free(rec_types);

    if (ligands_path) |lp| {
        return try runVinaLibrary(init, allocator, stdout, &rec, rec_types, lp, autobox_path, center, size, json_path, local_only);
    }

    const lpath = ligand_path orelse {
        try stderr.writeAll("zdock vina: -l/--ligand or --ligands is required\n");
        return 2;
    };
    var lig = try zdock.pdb_io.loadLigandSdfFile(allocator, lpath);
    defer lig.deinit();
    const lig_types = try zdock.vina_types.typeLigand(allocator, &lig);
    defer allocator.free(lig_types);

    var tree = try zdock.torsion_tree.TorsionTree.build(allocator, &lig);
    defer tree.deinit();

    var mtl_opt: ?zdock.metal_matcha.MetalContext = if (score_gnina and device_mode != .cpu) zdock.metal_matcha.MetalContext.initDevice(device_mode) else null;
    defer if (mtl_opt) |*m| m.deinit();
    const mtl_ptr: ?*const zdock.metal_matcha.MetalContext = if (mtl_opt) |*m| m else null;

    var gnina_opt: ?zdock.gnina.GninaEnsemble = null;
    defer if (gnina_opt) |*g| g.deinit();
    if (score_gnina) {
        const gd = try expandTilde(allocator, gnina_dir_arg orelse "~/.cache/zdock/gnina/safetensors", init.environ_map.get("HOME"));
        defer allocator.free(gd);
        gnina_opt = try zdock.gnina.GninaEnsemble.loadWithMetal(allocator, gd, cnn_name, mtl_ptr);
    }

    const ref_coords = lig.coords.?;

    if (score_only) {
        const sr = zdock.vina_score.scoreExact(rec.atoms, rec_types, ref_coords, lig_types, tree.intra_pairs, tree.nTorsions(), null);
        const pb = try zdock.posebusters.evaluate(allocator, &lig, ref_coords, ref_coords, rec.atoms);
        const gn: ?zdock.gnina.ScoreResult = if (gnina_opt) |*g| try g.scoreComplex(allocator, rec.atoms, &lig, ref_coords, lig_types) else null;
        try stdout.print("Affinity: {d:.5} kcal/mol\n", .{sr.affinity});
        try stdout.print("Intermolecular: {d:.5} kcal/mol | Intramolecular: {d:.5} kcal/mol | N_rot: {d}\n", .{ sr.e_inter, sr.e_intra, sr.n_rot });
        try stdout.print("Terms (inter): gauss1={d:.5} gauss2={d:.5} repulsion={d:.5} hydrophobic={d:.5} hbond={d:.5}\n", .{
            sr.inter_terms.gauss1, sr.inter_terms.gauss2, sr.inter_terms.repulsion, sr.inter_terms.hydrophobic, sr.inter_terms.hbond,
        });
        if (gn) |gv| {
            try stdout.print("GNINA ({s}): CNNscore={d:.5} CNNaffinity={d:.5} CNNvar={d:.5}\n", .{ cnn_name, gv.cnn_score, gv.cnn_affinity, gv.cnn_variance });
        }
        try stdout.print("PoseBusters: {d}/{d}\n", .{ pb.passedCount(), zdock.posebusters.Result.total_checks });
        if (json_path) |jp| {
            const j = if (gn) |gv|
                try std.fmt.allocPrint(allocator,
                    \\{{"affinity":{d:.8},"e_inter":{d:.8},"e_intra":{d:.8},"n_rot":{d},"n_rec_atoms":{d},"n_lig_atoms":{d},"inter_terms":{{"gauss1":{d:.8},"gauss2":{d:.8},"repulsion":{d:.8},"hydrophobic":{d:.8},"hbond":{d:.8}}},"cnn_score":{d:.6},"cnn_affinity":{d:.6},"cnn_variance":{d:.6},"pb_passed":{d},"pb_total":{d}}}
                    \\
                , .{
                    sr.affinity,           sr.e_inter,            sr.e_intra,               sr.n_rot,                              rec.atoms.len,        lig.atoms.items.len,
                    sr.inter_terms.gauss1, sr.inter_terms.gauss2, sr.inter_terms.repulsion, sr.inter_terms.hydrophobic,            sr.inter_terms.hbond, gv.cnn_score,
                    gv.cnn_affinity,       gv.cnn_variance,       pb.passedCount(),         zdock.posebusters.Result.total_checks,
                })
            else
                try std.fmt.allocPrint(allocator,
                    \\{{"affinity":{d:.8},"e_inter":{d:.8},"e_intra":{d:.8},"n_rot":{d},"n_rec_atoms":{d},"n_lig_atoms":{d},"inter_terms":{{"gauss1":{d:.8},"gauss2":{d:.8},"repulsion":{d:.8},"hydrophobic":{d:.8},"hbond":{d:.8}}},"pb_passed":{d},"pb_total":{d}}}
                    \\
                , .{
                    sr.affinity,                           sr.e_inter,            sr.e_intra,               sr.n_rot,                   rec.atoms.len,        lig.atoms.items.len,
                    sr.inter_terms.gauss1,                 sr.inter_terms.gauss2, sr.inter_terms.repulsion, sr.inter_terms.hydrophobic, sr.inter_terms.hbond, pb.passedCount(),
                    zdock.posebusters.Result.total_checks,
                });
            defer allocator.free(j);
            try zdock.pdb_io.writeFile(jp, j);
        }
        return 0;
    }

    var poses: []zdock.search.DockedPose = undefined;
    defer zdock.search.freePoses(allocator, poses);

    if (local_only) {
        const p = try zdock.search.refineLocal(allocator, &rec, rec_types, &tree, lig_types, cfg.bfgs_max_iter);
        poses = try allocator.alloc(zdock.search.DockedPose, 1);
        poses[0] = p;
    } else {
        var box_center: zdock.pdb_io.Vec3 = center orelse zdock.pdb_io.molCenter(&lig);
        var box_size = size;
        if (autobox_path) |ap| {
            var ref_mol = try zdock.pdb_io.loadLigandSdfFile(allocator, ap);
            defer ref_mol.deinit();
            const rc = ref_mol.coords.?;
            var lo = rc[0];
            var hi = rc[0];
            for (rc[1..]) |pt| {
                inline for (0..3) |k| {
                    if (pt[k] < lo[k]) lo[k] = pt[k];
                    if (pt[k] > hi[k]) hi[k] = pt[k];
                }
            }
            const pad: f64 = 4.0;
            box_center = .{ 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]) };
            box_size = .{ @max(14.0, (hi[0] - lo[0]) + 2.0 * pad), @max(14.0, (hi[1] - lo[1]) + 2.0 * pad), @max(14.0, (hi[2] - lo[2]) + 2.0 * pad) };
        }
        try stdout.print("Docking {d} heavy atoms ({d} torsions) against {d} receptor atoms | box center=({d:.2},{d:.2},{d:.2}) size=({d:.2},{d:.2},{d:.2}) | exh={d}\n", .{
            lig.atoms.items.len, tree.nTorsions(), rec.atoms.len, box_center[0], box_center[1], box_center[2], box_size[0], box_size[1], box_size[2], cfg.exhaustiveness,
        });
        poses = try zdock.search.dock(allocator, &rec, rec_types, &tree, lig_types, .{ .center = box_center, .size = box_size }, cfg);
    }

    if (gnina_opt != null) {
        try stdout.writeAll("mode | affinity (kcal/mol) | e_inter | e_intra | rmsd_to_ref (Å) | CNNscore | CNNaff | PB\n");
    } else {
        try stdout.writeAll("mode | affinity (kcal/mol) | e_inter | e_intra | rmsd_to_ref (Å) | PB\n");
    }
    var sdf_buf: std.ArrayList(u8) = .empty;
    defer sdf_buf.deinit(allocator);
    for (poses, 0..) |p, idx| {
        const r = zdock.pdb_io.rmsd(p.coords, ref_coords);
        const pb = try zdock.posebusters.evaluate(allocator, &lig, p.coords, ref_coords, rec.atoms);
        const gn: ?zdock.gnina.ScoreResult = if (gnina_opt) |*g| try g.scoreComplex(allocator, rec.atoms, &lig, p.coords, lig_types) else null;
        if (gn) |gv| {
            try stdout.print("{d:4} | {d:19.4} | {d:7.3} | {d:7.3} | {d:15.3} | {d:8.4} | {d:6.3} | {d}/{d}\n", .{
                idx + 1, p.score.affinity, p.score.e_inter, p.score.e_intra, r, gv.cnn_score, gv.cnn_affinity, pb.passedCount(), zdock.posebusters.Result.total_checks,
            });
        } else {
            try stdout.print("{d:4} | {d:19.4} | {d:7.3} | {d:7.3} | {d:15.3} | {d}/{d}\n", .{
                idx + 1, p.score.affinity, p.score.e_inter, p.score.e_intra, r, pb.passedCount(), zdock.posebusters.Result.total_checks,
            });
        }
        if (out_path != null) {
            var b_aff: [32]u8 = undefined;
            var b_inter: [32]u8 = undefined;
            var b_intra: [32]u8 = undefined;
            var b_rmsd: [32]u8 = undefined;
            var b_pb: [16]u8 = undefined;
            var b_cs: [32]u8 = undefined;
            var b_ca: [32]u8 = undefined;
            var b_name: [32]u8 = undefined;
            var props_list: std.ArrayList(zdock.pdb_io.SdfProp) = .empty;
            defer props_list.deinit(allocator);
            try props_list.append(allocator, .{ .name = "vina_affinity", .value = try std.fmt.bufPrint(&b_aff, "{d:.5}", .{p.score.affinity}) });
            try props_list.append(allocator, .{ .name = "vina_e_inter", .value = try std.fmt.bufPrint(&b_inter, "{d:.5}", .{p.score.e_inter}) });
            try props_list.append(allocator, .{ .name = "vina_e_intra", .value = try std.fmt.bufPrint(&b_intra, "{d:.5}", .{p.score.e_intra}) });
            try props_list.append(allocator, .{ .name = "rmsd_to_ref", .value = try std.fmt.bufPrint(&b_rmsd, "{d:.4}", .{r}) });
            try props_list.append(allocator, .{ .name = "posebusters_passed", .value = try std.fmt.bufPrint(&b_pb, "{d}/{d}", .{ pb.passedCount(), zdock.posebusters.Result.total_checks }) });
            if (gn) |gv| {
                try props_list.append(allocator, .{ .name = "CNNscore", .value = try std.fmt.bufPrint(&b_cs, "{d:.5}", .{gv.cnn_score}) });
                try props_list.append(allocator, .{ .name = "CNNaffinity", .value = try std.fmt.bufPrint(&b_ca, "{d:.5}", .{gv.cnn_affinity}) });
            }
            try zdock.pdb_io.appendSdfRecord(allocator, &sdf_buf, &lig, p.coords, try std.fmt.bufPrint(&b_name, "mode_{d}", .{idx + 1}), props_list.items);
        }
    }
    if (out_path) |op| {
        try zdock.pdb_io.writeFile(op, sdf_buf.items);
        try stdout.print("Wrote {d} pose(s) to {s}\n", .{ poses.len, op });
    }
    if (json_path) |jp| {
        if (poses.len > 0) {
            const p = poses[0];
            const r = zdock.pdb_io.rmsd(p.coords, ref_coords);
            const pb = try zdock.posebusters.evaluate(allocator, &lig, p.coords, ref_coords, rec.atoms);
            const j = try std.fmt.allocPrint(allocator,
                \\{{"best_affinity":{d:.6},"e_inter":{d:.6},"e_intra":{d:.6},"rmsd_to_ref":{d:.6},"pb_passed":{d},"pb_total":{d},"n_modes":{d}}}
                \\
            , .{ p.score.affinity, p.score.e_inter, p.score.e_intra, r, pb.passedCount(), zdock.posebusters.Result.total_checks, poses.len });
            defer allocator.free(j);
            try zdock.pdb_io.writeFile(jp, j);
        }
    }
    return 0;
}

fn runEsm2(
    init: std.process.Init,
    allocator: Allocator,
    stdout: *Io.Writer,
    stderr: *Io.Writer,
    args: []const [:0]const u8,
) !u8 {
    var weights_arg: ?[]const u8 = null;
    var seq_arg: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var device_mode: zdock.metal_matcha.DeviceMode = .auto;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--weights")) {
            i += 1;
            weights_arg = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--seq")) {
            i += 1;
            seq_arg = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "-o") or std.mem.eql(u8, a, "--out")) {
            i += 1;
            out_path = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--device")) {
            i += 1;
            const dv = if (i < args.len) args[i] else return error.MissingArg;
            device_mode = zdock.metal_matcha.DeviceMode.parse(dv) orelse {
                try stderr.print("zdock: invalid --device '{s}' (expected auto|cuda|metal|cpu)\n", .{dv});
                return 2;
            };
        } else if (std.mem.eql(u8, a, "--gpu")) {
            device_mode = .auto;
        } else if (std.mem.eql(u8, a, "--cpu")) {
            device_mode = .cpu;
        } else if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            try stdout.writeAll(usage);
            return 0;
        } else {
            try stderr.print("zdock esm2: unknown option '{s}'\n", .{a});
            return 2;
        }
    }

    const wpath = try expandTilde(allocator, weights_arg orelse "~/.cache/zdock/esm2_t12_35m/model.safetensors", init.environ_map.get("HOME"));
    defer allocator.free(wpath);
    const seq = seq_arg orelse {
        try stderr.writeAll("zdock esm2: --seq <AA...> is required\n");
        return 2;
    };

    var mtl_opt: ?zdock.metal_matcha.MetalContext = if (device_mode != .cpu) zdock.metal_matcha.MetalContext.initDevice(device_mode) else null;
    defer if (mtl_opt) |*m| m.deinit();
    const mtl_ptr: ?*const zdock.metal_matcha.MetalContext = if (mtl_opt) |*m| m else null;
    const backend_name: []const u8 = if (mtl_ptr) |m| m.backendName() else "cpu";

    var model = try zdock.esm2_t12.Esm2T12Model.load(allocator, wpath, mtl_ptr);
    defer model.deinit();

    const t0 = nowMs(init.io);
    const emb = try model.encodeSequence(seq);
    defer allocator.free(emb);
    const elapsed_ms = nowMs(init.io) - t0;

    try stdout.print("ESM2-35M ({s}): encoded {d} aa -> [{d}, {d}] in {d:.2} ms\n", .{
        backend_name, seq.len, seq.len, zdock.esm2_t12.HIDDEN_DIM, elapsed_ms,
    });
    if (out_path) |op| {
        const shape = [_]usize{ seq.len, zdock.esm2_t12.HIDDEN_DIM };
        try zdock.safetensors.saveNpyF32(allocator, op, &shape, emb);
        try stdout.print("Wrote {s}\n", .{op});
    }
    return 0;
}

fn runGnina(
    init: std.process.Init,
    allocator: Allocator,
    stdout: *Io.Writer,
    stderr: *Io.Writer,
    args: []const [:0]const u8,
) !u8 {
    var receptor_path: ?[]const u8 = null;
    var ligand_path: ?[]const u8 = null;
    var weights_dir_arg: ?[]const u8 = null;
    var cnn_name: []const u8 = "default";
    var dump_grid_path: ?[]const u8 = null;
    var json_path: ?[]const u8 = null;
    var device_mode: zdock.metal_matcha.DeviceMode = .auto;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "-r") or std.mem.eql(u8, a, "--receptor")) {
            i += 1;
            receptor_path = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "-l") or std.mem.eql(u8, a, "--ligand")) {
            i += 1;
            ligand_path = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--weights-dir")) {
            i += 1;
            weights_dir_arg = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--cnn")) {
            i += 1;
            cnn_name = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--device")) {
            i += 1;
            const dv = if (i < args.len) args[i] else return error.MissingArg;
            device_mode = zdock.metal_matcha.DeviceMode.parse(dv) orelse {
                try stderr.print("zdock: invalid --device '{s}' (expected auto|cuda|metal|cpu)\n", .{dv});
                return 2;
            };
        } else if (std.mem.eql(u8, a, "--gpu")) {
            device_mode = .auto;
        } else if (std.mem.eql(u8, a, "--cpu")) {
            device_mode = .cpu;
        } else if (std.mem.eql(u8, a, "--dump-grid")) {
            i += 1;
            dump_grid_path = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--json")) {
            i += 1;
            json_path = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            try stdout.writeAll(usage);
            return 0;
        } else {
            try stderr.print("zdock gnina: unknown option '{s}'\n", .{a});
            return 2;
        }
    }

    const rpath = receptor_path orelse {
        try stderr.writeAll("zdock gnina: -r/--receptor is required\n");
        return 2;
    };
    const lpath = ligand_path orelse {
        try stderr.writeAll("zdock gnina: -l/--ligand is required\n");
        return 2;
    };
    const wdir = try expandTilde(allocator, weights_dir_arg orelse "~/.cache/zdock/gnina/safetensors", init.environ_map.get("HOME"));
    defer allocator.free(wdir);

    var rec = try zdock.pdb_io.loadPdbFile(allocator, rpath, false);
    defer rec.deinit();
    var lig = try zdock.pdb_io.loadLigandSdfFile(allocator, lpath);
    defer lig.deinit();
    const lig_types = try zdock.vina_types.typeLigand(allocator, &lig);
    defer allocator.free(lig_types);

    var mtl_opt: ?zdock.metal_matcha.MetalContext = if (device_mode != .cpu) zdock.metal_matcha.MetalContext.initDevice(device_mode) else null;
    defer if (mtl_opt) |*m| m.deinit();
    const mtl_ptr: ?*const zdock.metal_matcha.MetalContext = if (mtl_opt) |*m| m else null;

    var ens = try zdock.gnina.GninaEnsemble.loadWithMetal(allocator, wdir, cnn_name, mtl_ptr);
    defer ens.deinit();
    const backend_name: []const u8 = if (ens.gpu != null) (if (mtl_ptr) |m| m.backendName() else "metal") else "cpu";

    var grid_ms: f64 = 0.0;
    var infer_ms: f64 = 0.0;
    var sr: zdock.gnina.ScoreResult = undefined;

    if (dump_grid_path != null or ens.gpu == null) {
        const grid = try allocator.alloc(f32, zdock.gnina.GRID_TOTAL);
        defer allocator.free(grid);
        const tg0 = nowMs(init.io);
        zdock.gnina.buildGrid(grid, rec.atoms, &lig, lig.coords.?, lig_types, null);
        grid_ms = nowMs(init.io) - tg0;
        if (dump_grid_path) |gp| {
            const shape = [_]usize{ zdock.gnina.NUM_CHANNELS, zdock.gnina.GRID_DIM, zdock.gnina.GRID_DIM, zdock.gnina.GRID_DIM };
            try zdock.safetensors.saveNpyF32(allocator, gp, &shape, grid);
        }
        const ti0 = nowMs(init.io);
        sr = try ens.scoreGrid(allocator, grid);
        infer_ms = nowMs(init.io) - ti0;
    } else {
        const ti0 = nowMs(init.io);
        sr = try ens.scoreComplex(allocator, rec.atoms, &lig, lig.coords.?, lig_types);
        infer_ms = nowMs(init.io) - ti0;
    }

    try stdout.print("GNINA ({s}, {s}, {d} model(s)): CNNscore={d:.5} CNNaffinity={d:.5} CNNvariance={d:.5} (grid={d:.1}ms infer={d:.1}ms)\n", .{
        cnn_name, backend_name, ens.models.len, sr.cnn_score, sr.cnn_affinity, sr.cnn_variance, grid_ms, infer_ms,
    });
    if (json_path) |jp| {
        const j = try std.fmt.allocPrint(allocator,
            \\{{"cnn":"{s}","backend":"{s}","n_models":{d},"cnn_score":{d:.8},"cnn_affinity":{d:.8},"cnn_variance":{d:.8},"grid_ms":{d:.3},"infer_ms":{d:.3}}}
            \\
        , .{ cnn_name, backend_name, ens.models.len, sr.cnn_score, sr.cnn_affinity, sr.cnn_variance, grid_ms, infer_ms });
        defer allocator.free(j);
        try zdock.pdb_io.writeFile(jp, j);
    }
    return 0;
}

fn runMatcha(
    init: std.process.Init,
    allocator: Allocator,
    stdout: *Io.Writer,
    stderr: *Io.Writer,
    args: []const [:0]const u8,
) !u8 {
    var receptor_path: ?[]const u8 = null;
    var ligand_path: ?[]const u8 = null;
    var esm_emb_path: ?[]const u8 = null;
    var esm_weights_arg: ?[]const u8 = null;
    var weights_dir_arg: ?[]const u8 = null;
    var gnina_dir_arg: ?[]const u8 = null;
    var cnn_name: []const u8 = "default";
    var out_path: ?[]const u8 = null;
    var chains_arg: ?[]const u8 = null;
    var autobox_path: ?[]const u8 = null;
    var dump_json_path: ?[]const u8 = null;
    var center_override: ?zdock.pdb_io.Vec3 = null;
    var stage_arg: []const u8 = "all";
    var num_steps: usize = 10;
    var n_samples: usize = 1;
    var blind = false;
    var tr_std: f32 = 5.0;
    var seed: u64 = 42;
    var t_val: f32 = 0.0;
    var forward_only = false;
    var device_mode: zdock.metal_matcha.DeviceMode = .auto;
    var refine_vina = false;
    var score_gnina = false;
    var include_hetatm = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "-r") or std.mem.eql(u8, a, "--receptor")) {
            i += 1;
            receptor_path = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "-l") or std.mem.eql(u8, a, "--ligand")) {
            i += 1;
            ligand_path = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--esm-emb")) {
            i += 1;
            esm_emb_path = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--esm-weights")) {
            i += 1;
            esm_weights_arg = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--weights-dir")) {
            i += 1;
            weights_dir_arg = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--gnina-weights-dir")) {
            i += 1;
            gnina_dir_arg = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--cnn")) {
            i += 1;
            cnn_name = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "-o") or std.mem.eql(u8, a, "--out")) {
            i += 1;
            out_path = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--chains")) {
            i += 1;
            chains_arg = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--center")) {
            i += 1;
            center_override = try parseVec3(if (i < args.len) args[i] else return error.MissingArg);
        } else if (std.mem.eql(u8, a, "--autobox-ligand")) {
            i += 1;
            autobox_path = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--stage")) {
            i += 1;
            stage_arg = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "--num-steps")) {
            i += 1;
            num_steps = try std.fmt.parseInt(usize, if (i < args.len) args[i] else return error.MissingArg, 10);
        } else if (std.mem.eql(u8, a, "--n-samples") or std.mem.eql(u8, a, "--num-poses")) {
            i += 1;
            n_samples = try std.fmt.parseInt(usize, if (i < args.len) args[i] else return error.MissingArg, 10);
        } else if (std.mem.eql(u8, a, "--blind")) {
            blind = true;
        } else if (std.mem.eql(u8, a, "--tr-std")) {
            i += 1;
            tr_std = try std.fmt.parseFloat(f32, if (i < args.len) args[i] else return error.MissingArg);
        } else if (std.mem.eql(u8, a, "--seed")) {
            i += 1;
            seed = try std.fmt.parseInt(u64, if (i < args.len) args[i] else return error.MissingArg, 10);
        } else if (std.mem.eql(u8, a, "--t")) {
            i += 1;
            t_val = try std.fmt.parseFloat(f32, if (i < args.len) args[i] else return error.MissingArg);
        } else if (std.mem.eql(u8, a, "--forward-only")) {
            forward_only = true;
        } else if (std.mem.eql(u8, a, "--device")) {
            i += 1;
            const dv = if (i < args.len) args[i] else return error.MissingArg;
            device_mode = zdock.metal_matcha.DeviceMode.parse(dv) orelse {
                try stderr.print("zdock: invalid --device '{s}' (expected auto|cuda|metal|cpu)\n", .{dv});
                return 2;
            };
        } else if (std.mem.eql(u8, a, "--gpu")) {
            device_mode = .auto;
        } else if (std.mem.eql(u8, a, "--cpu")) {
            device_mode = .cpu;
        } else if (std.mem.eql(u8, a, "--refine-vina")) {
            refine_vina = true;
        } else if (std.mem.eql(u8, a, "--score-gnina")) {
            score_gnina = true;
        } else if (std.mem.eql(u8, a, "--include-hetatm")) {
            include_hetatm = true;
        } else if (std.mem.eql(u8, a, "--dump-json")) {
            i += 1;
            dump_json_path = if (i < args.len) args[i] else return error.MissingArg;
        } else if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            try stdout.writeAll(usage);
            return 0;
        } else {
            try stderr.print("zdock matcha: unknown option '{s}'\n", .{a});
            return 2;
        }
    }

    const rpath = receptor_path orelse {
        try stderr.writeAll("zdock matcha: -r/--receptor is required\n");
        return 2;
    };
    const lpath = ligand_path orelse {
        try stderr.writeAll("zdock matcha: -l/--ligand is required\n");
        return 2;
    };
    if (esm_emb_path == null and esm_weights_arg == null) {
        try stderr.writeAll("zdock matcha: provide --esm-weights <esm2_35m.safetensors> (standalone) or --esm-emb <emb.npy>\n");
        return 2;
    }

    const env_home = init.environ_map.get("HOME");
    const weights_dir = try expandTilde(allocator, weights_dir_arg orelse "~/.cache/zdock/matcha", env_home);
    defer allocator.free(weights_dir);

    var rec = try zdock.pdb_io.loadPdbFile(allocator, rpath, include_hetatm);
    defer rec.deinit();
    var lig = try zdock.pdb_io.loadLigandSdfFile(allocator, lpath);
    defer lig.deinit();

    var ca_pos_raw: std.ArrayList(zdock.pdb_io.Vec3f) = .empty;
    defer ca_pos_raw.deinit(allocator);
    var aa_toks: std.ArrayList(u8) = .empty;
    defer aa_toks.deinit(allocator);
    var aa_chars: std.ArrayList(u8) = .empty;
    defer aa_chars.deinit(allocator);
    var chain_spans: std.ArrayList([2]usize) = .empty;
    defer chain_spans.deinit(allocator);

    var cur_ch: u8 = 0;
    var span_start: usize = 0;
    var have_ch = false;
    for (rec.residues) |res| {
        if (!res.has_ca) continue;
        if (chains_arg) |ca| {
            var keep = false;
            var it = std.mem.splitScalar(u8, ca, ',');
            while (it.next()) |ch| {
                const ct = std.mem.trim(u8, ch, " ");
                if (ct.len == 1 and ct[0] == res.chain_id) {
                    keep = true;
                    break;
                }
            }
            if (!keep) continue;
        }
        if (!have_ch or res.chain_id != cur_ch) {
            if (have_ch) try chain_spans.append(allocator, .{ span_start, aa_chars.items.len });
            cur_ch = res.chain_id;
            span_start = aa_chars.items.len;
            have_ch = true;
        }
        try ca_pos_raw.append(allocator, res.ca_coord);
        try aa_toks.append(allocator, res.aa_token);
        try aa_chars.append(allocator, res.aa_short);
    }
    if (have_ch) try chain_spans.append(allocator, .{ span_start, aa_chars.items.len });

    var mtl_opt: ?zdock.metal_matcha.MetalContext = if (device_mode != .cpu) zdock.metal_matcha.MetalContext.initDevice(device_mode) else null;
    defer if (mtl_opt) |*m| m.deinit();
    const mtl_ptr: ?*const zdock.metal_matcha.MetalContext = if (mtl_opt) |*m| m else null;
    const backend_name: []const u8 = if (mtl_ptr) |m| m.backendName() else "cpu";

    var esm_owned: ?[]f32 = null;
    defer if (esm_owned) |e| allocator.free(e);
    var esm_npy_opt: ?zdock.safetensors.NpyF32 = null;
    defer if (esm_npy_opt) |*n| n.deinit();

    var esm_ms: f64 = 0.0;
    const esm_data: []const f32 = if (esm_weights_arg) |ew_raw| blk: {
        const ew_path = try expandTilde(allocator, ew_raw, env_home);
        defer allocator.free(ew_path);
        var esm_model = try zdock.esm2_t12.Esm2T12Model.load(allocator, ew_path, mtl_ptr);
        defer esm_model.deinit();
        const te0 = nowMs(init.io);
        const buf = try allocator.alloc(f32, ca_pos_raw.items.len * zdock.matcha.LLM_D);
        errdefer allocator.free(buf);
        for (chain_spans.items) |sp| {
            const seq = aa_chars.items[sp[0]..sp[1]];
            const ce = try esm_model.encodeSequence(seq);
            defer allocator.free(ce);
            @memcpy(buf[sp[0] * zdock.matcha.LLM_D .. sp[1] * zdock.matcha.LLM_D], ce);
        }
        esm_ms = nowMs(init.io) - te0;
        try stdout.print("Computed standalone ESM2-35M embeddings ({s}) for {d} chain(s), {d} res in {d:.1} ms\n", .{
            backend_name, chain_spans.items.len, ca_pos_raw.items.len, esm_ms,
        });
        esm_owned = buf;
        break :blk buf;
    } else blk: {
        const epath = esm_emb_path.?;
        const esm_npy = try zdock.safetensors.loadNpyF32(allocator, epath);
        if (esm_npy.shape.len != 2 or esm_npy.shape[1] != zdock.matcha.LLM_D) {
            var tmp = esm_npy;
            tmp.deinit();
            try stderr.print("zdock matcha: expected ESM embedding shape [N_res, {d}]\n", .{zdock.matcha.LLM_D});
            return 2;
        }
        if (esm_npy.shape[0] != ca_pos_raw.items.len) {
            const rows = esm_npy.shape[0];
            var tmp = esm_npy;
            tmp.deinit();
            try stderr.print("zdock matcha: ESM embedding rows ({d}) != selected CA residues ({d})\n", .{ rows, ca_pos_raw.items.len });
            return 2;
        }
        esm_npy_opt = esm_npy;
        break :blk esm_npy_opt.?.data;
    };

    const prot_center = zdock.matcha.meanPos(ca_pos_raw.items);
    const prot_ca_centered = try allocator.alloc(zdock.pdb_io.Vec3f, ca_pos_raw.items.len);
    defer allocator.free(prot_ca_centered);
    for (ca_pos_raw.items, 0..) |p, ri| {
        prot_ca_centered[ri] = .{ p[0] - prot_center[0], p[1] - prot_center[1], p[2] - prot_center[2] };
    }

    const ref_coords = lig.coords.?;
    const lig_init_pos = try allocator.alloc(zdock.pdb_io.Vec3f, ref_coords.len);
    defer allocator.free(lig_init_pos);
    for (ref_coords, 0..) |c, li| {
        lig_init_pos[li] = .{
            @as(f32, @floatCast(c[0])) - prot_center[0],
            @as(f32, @floatCast(c[1])) - prot_center[1],
            @as(f32, @floatCast(c[2])) - prot_center[2],
        };
    }

    var lig_feat = try zdock.matcha_feat.featurizeLigand(allocator, &lig, lig_init_pos);
    defer lig_feat.deinit();

    var blind_center: zdock.pdb_io.Vec3f = .{ 0, 0, 0 };
    if (!forward_only) {
        var target_c: ?zdock.pdb_io.Vec3 = center_override;
        if (autobox_path) |ap| {
            var rm = try zdock.pdb_io.loadLigandSdfFile(allocator, ap);
            defer rm.deinit();
            target_c = zdock.pdb_io.molCenter(&rm);
        }
        if (target_c) |tc| {
            const tx = @as(f32, @floatCast(tc[0])) - prot_center[0];
            const ty = @as(f32, @floatCast(tc[1])) - prot_center[1];
            const tz = @as(f32, @floatCast(tc[2])) - prot_center[2];
            blind_center = .{ tx, ty, tz };
            if (!blind) {
                const cur_m = zdock.matcha.meanPos(lig_init_pos);
                for (lig_init_pos) |*p| {
                    p[0] += tx - cur_m[0];
                    p[1] += ty - cur_m[1];
                    p[2] += tz - cur_m[2];
                }
            }
        }
    }

    const stages_to_run: []const usize = if (std.mem.eql(u8, stage_arg, "1"))
        &.{1}
    else if (std.mem.eql(u8, stage_arg, "2"))
        &.{2}
    else if (std.mem.eql(u8, stage_arg, "3"))
        &.{3}
    else if (std.mem.eql(u8, stage_arg, "all"))
        &.{ 1, 2, 3 }
    else {
        try stderr.print("zdock matcha: invalid --stage '{s}' (use 1|2|3|all)\n", .{stage_arg});
        return 2;
    };

    if (forward_only) {
        const stg = stages_to_run[0];
        const wpath = try std.fmt.allocPrint(allocator, "{s}/stage{d}/model.safetensors", .{ weights_dir, stg });
        defer allocator.free(wpath);
        const use_qk = (stg != 2);
        var model = try zdock.matcha.MatchaModel.load(allocator, wpath, use_qk, mtl_ptr);
        defer model.deinit();

        const t0 = nowMs(init.io);
        const out = try model.forwardStep(&lig_feat, lig_init_pos, prot_ca_centered, aa_toks.items, esm_data, t_val);
        const elapsed_ms = nowMs(init.io) - t0;
        defer allocator.free(out.v_tor);

        try stdout.print("Stage {d} forwardStep ({s}, use_qk_bias={}) in {d:.2} ms\n", .{ stg, backend_name, use_qk, elapsed_ms });
        try stdout.print("  v_tr  = [{d:.6}, {d:.6}, {d:.6}]\n", .{ out.v_tr[0], out.v_tr[1], out.v_tr[2] });
        try stdout.print("  v_rot = [{d:.6}, {d:.6}, {d:.6}]\n", .{ out.v_rot[0], out.v_rot[1], out.v_rot[2] });
        try stdout.print("  v_tor ({d}) = ", .{out.v_tor.len});
        for (out.v_tor, 0..) |v, vi| {
            if (vi > 0) try stdout.writeAll(", ");
            try stdout.print("{d:.6}", .{v});
        }
        try stdout.writeAll("\n");

        if (dump_json_path) |jp| {
            var jbuf: std.ArrayList(u8) = .empty;
            defer jbuf.deinit(allocator);
            try jbuf.print(allocator, "{{\"stage\":{d},\"backend\":\"{s}\",\"use_qk_bias\":{},\"elapsed_ms\":{d:.4},\"v_tr\":", .{ stg, backend_name, use_qk, elapsed_ms });
            try writeJsonVec3(&jbuf, allocator, out.v_tr);
            try jbuf.appendSlice(allocator, ",\"v_rot\":");
            try writeJsonVec3(&jbuf, allocator, out.v_rot);
            try jbuf.appendSlice(allocator, ",\"v_tor\":");
            try writeJsonSliceF32(&jbuf, allocator, out.v_tor);
            try jbuf.appendSlice(allocator, "}\n");
            try zdock.pdb_io.writeFile(jp, jbuf.items);
        }
        return 0;
    }

    var stage_models: [3]?zdock.matcha.MatchaModel = .{ null, null, null };
    defer for (&stage_models) |*sm| if (sm.*) |*m| m.deinit();
    for (stages_to_run) |stg| {
        const wpath = try std.fmt.allocPrint(allocator, "{s}/stage{d}/model.safetensors", .{ weights_dir, stg });
        defer allocator.free(wpath);
        const use_qk = (stg != 2);
        stage_models[stg - 1] = try zdock.matcha.MatchaModel.load(allocator, wpath, use_qk, mtl_ptr);
    }

    const rec_types = try zdock.vina_types.typeReceptor(allocator, &rec);
    defer allocator.free(rec_types);
    const lig_types = try zdock.vina_types.typeLigand(allocator, &lig);
    defer allocator.free(lig_types);
    var tree = try zdock.torsion_tree.TorsionTree.build(allocator, &lig);
    defer tree.deinit();

    var gnina_opt: ?zdock.gnina.GninaEnsemble = null;
    defer if (gnina_opt) |*g| g.deinit();
    if (score_gnina) {
        const gd = try expandTilde(allocator, gnina_dir_arg orelse "~/.cache/zdock/gnina/safetensors", env_home);
        defer allocator.free(gd);
        gnina_opt = try zdock.gnina.GninaEnsemble.loadWithMetal(allocator, gd, cnn_name, mtl_ptr);
    }

    const SampleRec = struct {
        orig_idx: usize,
        coords: []zdock.pdb_io.Vec3,
        rmsd_to_ref: f64,
        vina_affinity: f64,
        pb_passed: usize,
        gnina: ?zdock.gnina.ScoreResult,
        matcha_ms: f64,
        refine_ms: f64,
        gnina_ms: f64,
    };
    const records = try allocator.alloc(SampleRec, n_samples);
    var n_done: usize = 0;
    defer {
        for (0..n_done) |k| allocator.free(records[k].coords);
        allocator.free(records);
    }

    const t_all0 = nowMs(init.io);
    const cur_pos = try allocator.alloc(zdock.pdb_io.Vec3f, lig_init_pos.len);
    defer allocator.free(cur_pos);

    for (0..n_samples) |si| {
        @memcpy(cur_pos, lig_init_pos);
        if (blind) {
            var prng = std.Random.DefaultPrng.init(seed +% @as(u64, si) *% 0x9e3779b97f4a7c15);
            try zdock.matcha.randomizePoseInplace(allocator, cur_pos, &lig_feat, prng.random(), blind_center, tr_std);
        }

        const tm0 = nowMs(init.io);
        for (stages_to_run) |stg| {
            _ = try zdock.matcha.runEulerStage(
                allocator,
                &stage_models[stg - 1].?,
                &lig_feat,
                cur_pos,
                prot_ca_centered,
                aa_toks.items,
                esm_data,
                num_steps,
            );
        }
        const matcha_ms = nowMs(init.io) - tm0;

        const world_coords = try allocator.alloc(zdock.pdb_io.Vec3, lig_init_pos.len);
        for (cur_pos, 0..) |p, li| {
            world_coords[li] = .{ p[0] + prot_center[0], p[1] + prot_center[1], p[2] + prot_center[2] };
        }

        var score = zdock.vina_score.scoreExact(rec.atoms, rec_types, world_coords, lig_types, tree.intra_pairs, tree.nTorsions(), null);
        var refine_ms: f64 = 0.0;
        if (refine_vina) {
            const tr0 = nowMs(init.io);
            var lig_tmp = try lig.clone(allocator);
            defer lig_tmp.deinit();
            for (world_coords, 0..) |wc, li| lig_tmp.coords.?[li] = wc;
            var tree_tmp = try zdock.torsion_tree.TorsionTree.build(allocator, &lig_tmp);
            defer tree_tmp.deinit();
            const refined = try zdock.search.refineLocal(allocator, &rec, rec_types, &tree_tmp, lig_types, 80);
            defer allocator.free(refined.coords);
            @memcpy(world_coords, refined.coords);
            score = refined.score;
            refine_ms = nowMs(init.io) - tr0;
        }

        const r = zdock.pdb_io.rmsd(world_coords, ref_coords);
        const pb = try zdock.posebusters.evaluate(allocator, &lig, world_coords, ref_coords, rec.atoms);
        var gn_ms: f64 = 0.0;
        const gn: ?zdock.gnina.ScoreResult = if (gnina_opt) |*g| blk: {
            const tg0 = nowMs(init.io);
            const res = try g.scoreComplex(allocator, rec.atoms, &lig, world_coords, lig_types);
            gn_ms = nowMs(init.io) - tg0;
            break :blk res;
        } else null;

        records[si] = .{
            .orig_idx = si,
            .coords = world_coords,
            .rmsd_to_ref = r,
            .vina_affinity = score.affinity,
            .pb_passed = pb.passedCount(),
            .gnina = gn,
            .matcha_ms = matcha_ms,
            .refine_ms = refine_ms,
            .gnina_ms = gn_ms,
        };
        n_done = si + 1;
    }
    const total_ms = nowMs(init.io) - t_all0;

    // Rank poses: GNINA CNNscore descending when --score-gnina, else Vina affinity ascending
    if (n_samples > 1) {
        if (gnina_opt != null) {
            std.mem.sort(SampleRec, records, {}, struct {
                fn less(_: void, a: SampleRec, b: SampleRec) bool {
                    return a.gnina.?.cnn_score > b.gnina.?.cnn_score;
                }
            }.less);
        } else {
            std.mem.sort(SampleRec, records, {}, struct {
                fn less(_: void, a: SampleRec, b: SampleRec) bool {
                    return a.vina_affinity < b.vina_affinity;
                }
            }.less);
        }
    }

    try stdout.print("Matcha ({s}, steps={d}, n_poses={d}, blind={}, seed={d}, refine_vina={}, score_gnina={})\n", .{
        backend_name, num_steps, n_samples, blind, seed, refine_vina, score_gnina,
    });
    if (gnina_opt != null) {
        try stdout.writeAll("rank | sample | rmsd_to_ref (Å) | vina_aff | CNNscore | CNNaff | PB | matcha_ms | ref_ms | gnina_ms\n");
    } else {
        try stdout.writeAll("rank | sample | rmsd_to_ref (Å) | vina_aff | PB | matcha_ms\n");
    }

    var sdf_buf: std.ArrayList(u8) = .empty;
    defer sdf_buf.deinit(allocator);
    var j_samples: std.ArrayList(u8) = .empty;
    defer j_samples.deinit(allocator);

    var best_top5_rmsd: f64 = std.math.inf(f64);
    var pb_all_pass: usize = 0;
    for (records, 0..) |rec_s, rk| {
        if (rk < 5 and rec_s.rmsd_to_ref < best_top5_rmsd) best_top5_rmsd = rec_s.rmsd_to_ref;
        if (rec_s.pb_passed == zdock.posebusters.Result.total_checks) pb_all_pass += 1;
        if (rec_s.gnina) |gv| {
            try stdout.print("{d:4} | {d:6} | {d:15.3} | {d:8.3} | {d:8.4} | {d:6.3} | {d}/{d} | {d:9.1} | {d:6.1} | {d:8.1}\n", .{
                rk + 1, rec_s.orig_idx, rec_s.rmsd_to_ref, rec_s.vina_affinity, gv.cnn_score, gv.cnn_affinity, rec_s.pb_passed, zdock.posebusters.Result.total_checks, rec_s.matcha_ms, rec_s.refine_ms, rec_s.gnina_ms,
            });
        } else {
            try stdout.print("{d:4} | {d:6} | {d:15.3} | {d:8.3} | {d}/{d} | {d:9.1}\n", .{
                rk + 1, rec_s.orig_idx, rec_s.rmsd_to_ref, rec_s.vina_affinity, rec_s.pb_passed, zdock.posebusters.Result.total_checks, rec_s.matcha_ms,
            });
        }

        if (out_path != null) {
            var b_aff: [32]u8 = undefined;
            var b_rmsd: [32]u8 = undefined;
            var b_pb: [16]u8 = undefined;
            var b_cs: [32]u8 = undefined;
            var b_ca: [32]u8 = undefined;
            var b_name: [32]u8 = undefined;
            var props_list: std.ArrayList(zdock.pdb_io.SdfProp) = .empty;
            defer props_list.deinit(allocator);
            try props_list.append(allocator, .{ .name = "vina_affinity", .value = try std.fmt.bufPrint(&b_aff, "{d:.5}", .{rec_s.vina_affinity}) });
            try props_list.append(allocator, .{ .name = "rmsd_to_ref", .value = try std.fmt.bufPrint(&b_rmsd, "{d:.4}", .{rec_s.rmsd_to_ref}) });
            try props_list.append(allocator, .{ .name = "posebusters_passed", .value = try std.fmt.bufPrint(&b_pb, "{d}/{d}", .{ rec_s.pb_passed, zdock.posebusters.Result.total_checks }) });
            if (rec_s.gnina) |gv| {
                try props_list.append(allocator, .{ .name = "CNNscore", .value = try std.fmt.bufPrint(&b_cs, "{d:.5}", .{gv.cnn_score}) });
                try props_list.append(allocator, .{ .name = "CNNaffinity", .value = try std.fmt.bufPrint(&b_ca, "{d:.5}", .{gv.cnn_affinity}) });
            }
            try zdock.pdb_io.appendSdfRecord(allocator, &sdf_buf, &lig, rec_s.coords, try std.fmt.bufPrint(&b_name, "matcha_{d}", .{rec_s.orig_idx}), props_list.items);
        }

        if (dump_json_path != null) {
            if (rk > 0) try j_samples.append(allocator, ',');
            try j_samples.print(allocator, "{{\"sample\":{d},\"elapsed_ms\":{d:.4},\"refine_ms\":{d:.4},\"gnina_ms\":{d:.4},\"rmsd_to_ref\":{d:.6},\"vina_affinity\":{d:.6},\"pb_passed\":{d},\"pb_total\":{d}", .{
                rec_s.orig_idx, rec_s.matcha_ms, rec_s.refine_ms, rec_s.gnina_ms, rec_s.rmsd_to_ref, rec_s.vina_affinity, rec_s.pb_passed, zdock.posebusters.Result.total_checks,
            });
            if (rec_s.gnina) |gv| {
                try j_samples.print(allocator, ",\"cnn_score\":{d:.6},\"cnn_affinity\":{d:.6},\"cnn_variance\":{d:.6}", .{ gv.cnn_score, gv.cnn_affinity, gv.cnn_variance });
            }
            try j_samples.appendSlice(allocator, ",\"coords\":[");
            for (rec_s.coords, 0..) |wc, li| {
                if (li > 0) try j_samples.append(allocator, ',');
                try j_samples.print(allocator, "[{d:.6},{d:.6},{d:.6}]", .{ wc[0], wc[1], wc[2] });
            }
            try j_samples.appendSlice(allocator, "]}");
        }
    }

    if (n_samples > 1) {
        try stdout.print("Summary: Top-1 RMSD={d:.3} Å | Top-5 best RMSD={d:.3} Å | PB={d}/{d} pass all 7 | total={d:.1} ms (esm={d:.1} ms)\n", .{
            records[0].rmsd_to_ref, best_top5_rmsd, pb_all_pass, n_samples, total_ms, esm_ms,
        });
    } else if (esm_ms > 0.0) {
        try stdout.print("Pipeline compute total (excl. weight load): {d:.1} ms (esm={d:.1} ms + matcha/refine/gnina/PB={d:.1} ms)\n", .{
            esm_ms + total_ms, esm_ms, total_ms,
        });
    }

    if (out_path) |op| {
        try zdock.pdb_io.writeFile(op, sdf_buf.items);
        try stdout.print("Wrote {d} pose(s) to {s}\n", .{ n_samples, op });
    }
    if (dump_json_path) |jp| {
        const j = try std.fmt.allocPrint(allocator, "{{\"backend\":\"{s}\",\"num_steps\":{d},\"blind\":{},\"esm_ms\":{d:.4},\"total_ms\":{d:.4},\"samples\":[{s}]}}\n", .{ backend_name, num_steps, blind, esm_ms, total_ms, j_samples.items });
        defer allocator.free(j);
        try zdock.pdb_io.writeFile(jp, j);
    }
    return 0;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    var stdout_buf: [64 * 1024]u8 = undefined;
    var stdout_w: Io.File.Writer = .initStreaming(.stdout(), init.io, &stdout_buf);
    var stderr_buf: [8 * 1024]u8 = undefined;
    var stderr_w: Io.File.Writer = .initStreaming(.stderr(), init.io, &stderr_buf);
    const stdout = &stdout_w.interface;
    const stderr = &stderr_w.interface;
    defer {
        stdout.flush() catch {};
        stderr.flush() catch {};
    }

    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2 or std.mem.eql(u8, args[1], "-h") or std.mem.eql(u8, args[1], "--help")) {
        try stdout.writeAll(usage);
        return;
    }

    const code: u8 = if (std.mem.eql(u8, args[1], "vina"))
        try runVina(init, allocator, stdout, stderr, args[2..])
    else if (std.mem.eql(u8, args[1], "matcha"))
        try runMatcha(init, allocator, stdout, stderr, args[2..])
    else if (std.mem.eql(u8, args[1], "esm2"))
        try runEsm2(init, allocator, stdout, stderr, args[2..])
    else if (std.mem.eql(u8, args[1], "gnina"))
        try runGnina(init, allocator, stdout, stderr, args[2..])
    else blk: {
        try stderr.print("zdock: unknown subcommand '{s}' (expected 'vina', 'matcha', 'esm2', or 'gnina')\n", .{args[1]});
        break :blk 2;
    };
    if (code != 0) std.process.exit(code);
}
