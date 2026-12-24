//! Multi-threaded AutoDock Vina global search (Iterated Local Search: MC perturbations +
//! Metropolis acceptance + BFGS with Armijo backtracking line search) and RMSD clustering.

const std = @import("std");
const Allocator = std.mem.Allocator;
const pdb_io = @import("pdb_io.zig");
const vt = @import("vina_types.zig");
const tt = @import("torsion_tree.zig");
const vs = @import("vina_score.zig");
const grid_mod = @import("grid.zig");

pub const Vec3 = pdb_io.Vec3;
pub const XsType = vt.XsType;

pub const SearchConfig = struct {
    exhaustiveness: usize = 8,
    num_modes: usize = 9,
    energy_range: f64 = 3.0,
    rmsd_cutoff: f64 = 2.0,
    seed: u64 = 42,
    threads: usize = 0, // 0 = auto
    grid_spacing: f64 = 0.375,
    mc_steps: usize = 0, // 0 = heuristic based on DOFs (classic Vina scaling)
    bfgs_max_iter: usize = 100,
    temperature: f64 = 1.2, // kcal/mol (k_B T in Vina MC)
};

pub const DockedPose = struct {
    coords: []Vec3,
    score: vs.ScoreResult,
    conf_energy: f64, // e_inter + e_intra used during optimization
};

pub fn freePoses(allocator: Allocator, poses: []DockedPose) void {
    for (poses) |p| allocator.free(p.coords);
    allocator.free(poses);
}

const EvalMode = union(enum) {
    grid: *const grid_mod.AffinityGrid,
    exact: []const pdb_io.ProteinAtom,
};

const Objective = struct {
    tree: *const tt.TorsionTree,
    lig_types: []const XsType,
    rec_types: []const XsType,
    mode: EvalMode,
    coords: []Vec3,
    dE_dx: []Vec3,
    scratch: tt.TorsionTree.Scratch,
    grad: tt.Grad,

    fn init(
        allocator: Allocator,
        tree: *const tt.TorsionTree,
        lig_types: []const XsType,
        rec_types: []const XsType,
        mode: EvalMode,
    ) !Objective {
        return .{
            .tree = tree,
            .lig_types = lig_types,
            .rec_types = rec_types,
            .mode = mode,
            .coords = try allocator.alloc(Vec3, tree.n_atoms),
            .dE_dx = try allocator.alloc(Vec3, tree.n_atoms),
            .scratch = try tt.TorsionTree.Scratch.init(allocator, tree.segments.len),
            .grad = try tt.Grad.init(allocator, tree.nTorsions()),
        };
    }

    fn deinit(self: *Objective, allocator: Allocator) void {
        allocator.free(self.coords);
        allocator.free(self.dE_dx);
        self.scratch.deinit(allocator);
        self.grad.deinit(allocator);
    }

    fn eval(self: *Objective, conf: *const tt.Conf, need_grad: bool) f64 {
        self.tree.forward(conf, self.coords, &self.scratch);
        const g_opt: ?[]Vec3 = if (need_grad) self.dE_dx else null;
        if (need_grad) @memset(self.dE_dx, .{ 0, 0, 0 });
        var e: f64 = 0.0;
        switch (self.mode) {
            .grid => |grd| {
                e = grd.evalLigand(self.coords, self.lig_types, g_opt);
                e += vs.scoreIntra(self.coords, self.lig_types, self.tree.intra_pairs, g_opt);
            },
            .exact => |rec_atoms| {
                const sr = vs.scoreExact(rec_atoms, self.rec_types, self.coords, self.lig_types, self.tree.intra_pairs, self.tree.nTorsions(), g_opt);
                e = sr.e_inter + sr.e_intra;
            },
        }
        if (need_grad) {
            self.tree.backward(self.coords, self.dE_dx, &self.scratch, &self.grad);
        }
        return e;
    }

    fn packGrad(self: *const Objective, out: []f64) void {
        out[0] = self.grad.d_pos[0];
        out[1] = self.grad.d_pos[1];
        out[2] = self.grad.d_pos[2];
        out[3] = self.grad.d_rot[0];
        out[4] = self.grad.d_rot[1];
        out[5] = self.grad.d_rot[2];
        @memcpy(out[6..], self.grad.d_tor);
    }
};

fn applyStep(base: *const tt.Conf, dir: []const f64, alpha: f64, out: *tt.Conf) void {
    out.position = .{
        base.position[0] + alpha * dir[0],
        base.position[1] + alpha * dir[1],
        base.position[2] + alpha * dir[2],
    };
    const w: Vec3 = .{ alpha * dir[3], alpha * dir[4], alpha * dir[5] };
    out.orientation = tt.quatApplyOmega(base.orientation, w);
    for (0..base.torsions.len) |j| {
        out.torsions[j] = base.torsions[j] + alpha * dir[6 + j];
    }
}

fn dotSlice(a: []const f64, b: []const f64) f64 {
    var s: f64 = 0.0;
    for (a, b) |x, y| s += x * y;
    return s;
}

/// BFGS quasi-Newton local minimization with Armijo backtracking line search (matching Vina's BFGS).
fn bfgsMinimize(
    allocator: Allocator,
    obj: *Objective,
    conf: *tt.Conf,
    max_iter: usize,
) !f64 {
    const n = conf.dofCount();
    const h = try allocator.alloc(f64, n * n); // inverse Hessian approx
    defer allocator.free(h);
    const g = try allocator.alloc(f64, n);
    defer allocator.free(g);
    const g_new = try allocator.alloc(f64, n);
    defer allocator.free(g_new);
    const p = try allocator.alloc(f64, n);
    defer allocator.free(p);
    const s = try allocator.alloc(f64, n);
    defer allocator.free(s);
    const y = try allocator.alloc(f64, n);
    defer allocator.free(y);
    const hy = try allocator.alloc(f64, n);
    defer allocator.free(hy);
    var cand = try tt.Conf.init(allocator, conf.torsions.len);
    defer cand.deinit(allocator);

    @memset(h, 0.0);
    for (0..n) |i| h[i * n + i] = 1.0;

    var f = obj.eval(conf, true);
    obj.packGrad(g);

    var iter: usize = 0;
    while (iter < max_iter) : (iter += 1) {
        const gnorm = @sqrt(dotSlice(g, g));
        if (gnorm < 1e-4 or !std.math.isFinite(gnorm)) break;

        // p = -H * g
        for (0..n) |i| {
            var sum: f64 = 0.0;
            for (0..n) |j| sum += h[i * n + j] * g[j];
            p[i] = -sum;
        }
        var pg = dotSlice(p, g);
        if (pg >= 0.0 or !std.math.isFinite(pg)) {
            // Reset inverse Hessian to identity if direction isn't descent.
            @memset(h, 0.0);
            for (0..n) |i| {
                h[i * n + i] = 1.0;
                p[i] = -g[i];
            }
            pg = dotSlice(p, g);
        }

        // Cap maximum step size so large initial clashes don't throw ligand far away.
        const pnorm = @sqrt(dotSlice(p, p));
        if (pnorm > 5.0) {
            const sc = 5.0 / pnorm;
            for (p) |*v| v.* *= sc;
            pg *= sc;
        }

        // Armijo backtracking line search
        var alpha: f64 = 1.0;
        var accepted = false;
        var f_new = f;
        const c1: f64 = 1e-4;
        var ls: usize = 0;
        while (ls < 16) : (ls += 1) {
            applyStep(conf, p, alpha, &cand);
            f_new = obj.eval(&cand, true);
            if (std.math.isFinite(f_new) and f_new <= f + c1 * alpha * pg) {
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) break;

        obj.packGrad(g_new);
        for (0..n) |i| {
            s[i] = alpha * p[i];
            y[i] = g_new[i] - g[i];
        }
        const sy = dotSlice(s, y);
        if (sy > 1e-10 and std.math.isFinite(sy)) {
            // BFGS inverse Hessian update: H' = H + ((sy + yHy)/(sy^2)) s s^T - (Hy s^T + s y^T H)/sy
            for (0..n) |i| {
                var sum: f64 = 0.0;
                for (0..n) |j| sum += h[i * n + j] * y[j];
                hy[i] = sum;
            }
            const yhy = dotSlice(y, hy);
            const coef1 = (sy + yhy) / (sy * sy);
            const inv_sy = 1.0 / sy;
            for (0..n) |i| {
                for (0..n) |j| {
                    h[i * n + j] += coef1 * s[i] * s[j] - inv_sy * (hy[i] * s[j] + s[i] * hy[j]);
                }
            }
        }

        conf.copyFrom(&cand);
        const df = @abs(f - f_new);
        f = f_new;
        @memcpy(g, g_new);
        if (df < 1e-5) break;
    }
    return f;
}

fn randomUnitQuat(rng: std.Random) tt.Quat {
    // Shoemake uniform random unit quaternion on SO(3)
    const r1 = rng.float(f64);
    const r2 = rng.float(f64) * (2.0 * std.math.pi);
    const r3 = rng.float(f64) * (2.0 * std.math.pi);
    const s1 = @sqrt(1.0 - r1);
    const s2 = @sqrt(r1);
    return .{ s1 * @sin(r2), s1 * @cos(r2), s2 * @sin(r3), s2 * @cos(r3) };
}

fn randomInBox(rng: std.Random, box: grid_mod.Box) Vec3 {
    const lo = box.minCorner();
    return .{
        lo[0] + rng.float(f64) * box.size[0],
        lo[1] + rng.float(f64) * box.size[1],
        lo[2] + rng.float(f64) * box.size[2],
    };
}

fn mutateConf(rng: std.Random, src: *const tt.Conf, box: grid_mod.Box, out: *tt.Conf) void {
    out.copyFrom(src);
    const n_tor = src.torsions.len;
    const choice = rng.intRangeLessThan(usize, 0, n_tor + 2);
    if (choice == 0) {
        // Translation perturbation (stddev ~1.5 Å clamped inside box)
        const lo = box.minCorner();
        const hi = box.maxCorner();
        inline for (0..3) |k| {
            out.position[k] += (rng.float(f64) * 2.0 - 1.0) * 2.0;
            out.position[k] = std.math.clamp(out.position[k], lo[k], hi[k]);
        }
    } else if (choice == 1) {
        // Random rotation perturbation (up to ~pi rad)
        const w: Vec3 = .{
            (rng.float(f64) * 2.0 - 1.0) * 1.5,
            (rng.float(f64) * 2.0 - 1.0) * 1.5,
            (rng.float(f64) * 2.0 - 1.0) * 1.5,
        };
        out.orientation = tt.quatApplyOmega(out.orientation, w);
    } else {
        // Randomize one torsion angle uniformly in [-pi, pi]
        out.torsions[choice - 2] = (rng.float(f64) * 2.0 - 1.0) * std.math.pi;
    }
}

fn runMcTask(
    allocator: Allocator,
    tree: *const tt.TorsionTree,
    lig_types: []const XsType,
    rec_types: []const XsType,
    grid: *const grid_mod.AffinityGrid,
    box: grid_mod.Box,
    cfg: SearchConfig,
    seed: u64,
    out_candidates: *std.ArrayList(DockedPose),
    mutex: *std.atomic.Mutex,
) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    var obj = Objective.init(allocator, tree, lig_types, rec_types, .{ .grid = grid }) catch return;
    defer obj.deinit(allocator);

    var cur = tt.Conf.init(allocator, tree.nTorsions()) catch return;
    defer cur.deinit(allocator);
    var cand = tt.Conf.init(allocator, tree.nTorsions()) catch return;
    defer cand.deinit(allocator);
    var best = tt.Conf.init(allocator, tree.nTorsions()) catch return;
    defer best.deinit(allocator);

    // Random initial pose inside box
    cur.position = randomInBox(rng, box);
    cur.orientation = randomUnitQuat(rng);
    for (cur.torsions) |*t| t.* = (rng.float(f64) * 2.0 - 1.0) * std.math.pi;

    var cur_e = bfgsMinimize(allocator, &obj, &cur, cfg.bfgs_max_iter) catch return;
    best.copyFrom(&cur);
    var best_e = cur_e;

    // Classic Vina heuristic: scales with rotatable bonds + heavy atoms
    const n_steps: usize = if (cfg.mc_steps > 0) cfg.mc_steps else blk: {
        const heur = 2 * tree.nTorsions() + tree.n_atoms;
        break :blk @max(60, @min(400, heur * 6));
    };

    const LocalConf = struct { coords: []Vec3, e: f64 };
    var local_confs: std.ArrayList(LocalConf) = .empty;
    defer {
        for (local_confs.items) |lc| allocator.free(lc.coords);
        local_confs.deinit(allocator);
    }

    const pushCandidate = struct {
        fn add(al: Allocator, list: *std.ArrayList(LocalConf), coords: []const Vec3, e: f64, cut: f64) void {
            // Keep diverse low-energy snapshots within each MC thread (up to 16)
            for (list.items) |*item| {
                if (pdb_io.rmsd(item.coords, coords) < cut) {
                    if (e < item.e) {
                        @memcpy(item.coords, coords);
                        item.e = e;
                    }
                    return;
                }
            }
            if (list.items.len < 16) {
                const c = al.dupe(Vec3, coords) catch return;
                list.append(al, .{ .coords = c, .e = e }) catch {
                    al.free(c);
                };
            } else {
                // Replace worst if better
                var worst_i: usize = 0;
                for (list.items, 0..) |item, i| {
                    if (item.e > list.items[worst_i].e) worst_i = i;
                }
                if (e < list.items[worst_i].e) {
                    @memcpy(list.items[worst_i].coords, coords);
                    list.items[worst_i].e = e;
                }
            }
        }
    }.add;

    tree.forward(&best, obj.coords, &obj.scratch);
    pushCandidate(allocator, &local_confs, obj.coords, best_e, cfg.rmsd_cutoff * 0.75);

    for (0..n_steps) |_| {
        mutateConf(rng, &cur, box, &cand);
        const cand_e = bfgsMinimize(allocator, &obj, &cand, cfg.bfgs_max_iter) catch continue;
        const accept = cand_e < cur_e or blk: {
            const prob = @exp(-(cand_e - cur_e) / cfg.temperature);
            break :blk rng.float(f64) < prob;
        };
        if (accept) {
            cur.copyFrom(&cand);
            cur_e = cand_e;
            if (cand_e < best_e) {
                best.copyFrom(&cand);
                best_e = cand_e;
            }
            tree.forward(&cand, obj.coords, &obj.scratch);
            pushCandidate(allocator, &local_confs, obj.coords, cand_e, cfg.rmsd_cutoff * 0.75);
        }
    }

    while (!mutex.tryLock()) std.atomic.spinLoopHint();
    defer mutex.unlock();
    for (local_confs.items) |lc| {
        const c = allocator.dupe(Vec3, lc.coords) catch continue;
        out_candidates.append(allocator, .{ .coords = c, .score = .{}, .conf_energy = lc.e }) catch {
            allocator.free(c);
        };
    }
}

/// Full Vina docking: builds 3D affinity grids, runs multi-threaded Iterated Local Search,
/// rescores exact potentials, clusters by RMSD, and returns top `cfg.num_modes` poses.
pub fn dock(
    allocator: Allocator,
    rec: *const pdb_io.Receptor,
    rec_types: []const XsType,
    tree: *const tt.TorsionTree,
    lig_types: []const XsType,
    box: grid_mod.Box,
    cfg: SearchConfig,
) ![]DockedPose {
    var grid = try grid_mod.AffinityGrid.build(allocator, rec.atoms, rec_types, lig_types, box, cfg.grid_spacing);
    defer grid.deinit();

    var candidates: std.ArrayList(DockedPose) = .empty;
    defer {
        for (candidates.items) |c| allocator.free(c.coords);
        candidates.deinit(allocator);
    }
    var mutex: std.atomic.Mutex = .unlocked;

    const n_tasks = @max(1, cfg.exhaustiveness);
    const hw_threads = std.Thread.getCpuCount() catch 4;
    const n_threads = @min(n_tasks, if (cfg.threads > 0) cfg.threads else hw_threads);

    if (n_threads <= 1) {
        for (0..n_tasks) |ti| {
            const task_seed = cfg.seed +% @as(u64, @intCast(ti)) *% 0x9e3779b97f4a7c15;
            runMcTask(allocator, tree, lig_types, rec_types, &grid, box, cfg, task_seed, &candidates, &mutex);
        }
    } else {
        const Worker = struct {
            alloc: Allocator,
            tree: *const tt.TorsionTree,
            lig_types: []const XsType,
            rec_types: []const XsType,
            grid: *const grid_mod.AffinityGrid,
            box: grid_mod.Box,
            cfg: SearchConfig,
            next_task: *std.atomic.Value(usize),
            n_tasks: usize,
            candidates: *std.ArrayList(DockedPose),
            mutex: *std.atomic.Mutex,

            fn run(self: *@This()) void {
                while (true) {
                    const ti = self.next_task.fetchAdd(1, .monotonic);
                    if (ti >= self.n_tasks) break;
                    const task_seed = self.cfg.seed +% @as(u64, @intCast(ti)) *% 0x9e3779b97f4a7c15;
                    runMcTask(self.alloc, self.tree, self.lig_types, self.rec_types, self.grid, self.box, self.cfg, task_seed, self.candidates, self.mutex);
                }
            }
        };
        var next_task = std.atomic.Value(usize).init(0);
        var worker = Worker{
            .alloc = allocator,
            .tree = tree,
            .lig_types = lig_types,
            .rec_types = rec_types,
            .grid = &grid,
            .box = box,
            .cfg = cfg,
            .next_task = &next_task,
            .n_tasks = n_tasks,
            .candidates = &candidates,
            .mutex = &mutex,
        };
        const threads = try allocator.alloc(std.Thread, n_threads);
        defer allocator.free(threads);
        var spawned: usize = 0;
        for (0..n_threads) |i| {
            threads[i] = std.Thread.spawn(.{}, Worker.run, .{&worker}) catch break;
            spawned += 1;
        }
        if (spawned == 0) {
            worker.run();
        } else {
            for (threads[0..spawned]) |th| th.join();
        }
    }

    // Rescore all candidates with exact potential and sort by total energy (affinity).
    for (candidates.items) |*c| {
        c.score = vs.scoreExact(rec.atoms, rec_types, c.coords, lig_types, tree.intra_pairs, tree.nTorsions(), null);
        c.conf_energy = c.score.e_inter + c.score.e_intra;
    }

    std.mem.sort(DockedPose, candidates.items, {}, struct {
        fn lt(_: void, a: DockedPose, b: DockedPose) bool {
            return a.score.affinity < b.score.affinity;
        }
    }.lt);

    // RMSD clustering to keep top `cfg.num_modes` distinct poses.
    var selected: std.ArrayList(DockedPose) = .empty;
    errdefer {
        for (selected.items) |p| allocator.free(p.coords);
        selected.deinit(allocator);
    }
    const best_aff = if (candidates.items.len > 0) candidates.items[0].score.affinity else 0.0;
    for (candidates.items) |c| {
        if (selected.items.len >= cfg.num_modes) break;
        if (selected.items.len > 0 and c.score.affinity > best_aff + cfg.energy_range) break;
        var too_close = false;
        for (selected.items) |s| {
            if (pdb_io.rmsd(c.coords, s.coords) < cfg.rmsd_cutoff) {
                too_close = true;
                break;
            }
        }
        if (too_close) continue;
        const dup = try allocator.dupe(Vec3, c.coords);
        try selected.append(allocator, .{ .coords = dup, .score = c.score, .conf_energy = c.conf_energy });
    }
    return try selected.toOwnedSlice(allocator);
}

/// Exact local BFGS optimization starting directly from the ligand's current coordinates (no MC).
/// Used for `--local-only` and `--refine-vina` after Matcha neural docking.
pub fn refineLocal(
    allocator: Allocator,
    rec: *const pdb_io.Receptor,
    rec_types: []const XsType,
    tree: *const tt.TorsionTree,
    lig_types: []const XsType,
    max_iter: usize,
) !DockedPose {
    var obj = try Objective.init(allocator, tree, lig_types, rec_types, .{ .exact = rec.atoms });
    defer obj.deinit(allocator);

    var conf = try tt.Conf.init(allocator, tree.nTorsions());
    defer conf.deinit(allocator);
    conf.position = tree.init_center;
    conf.orientation = .{ 1, 0, 0, 0 };

    _ = try bfgsMinimize(allocator, &obj, &conf, max_iter);
    const out_coords = try allocator.alloc(Vec3, tree.n_atoms);
    tree.forward(&conf, out_coords, &obj.scratch);
    const score = vs.scoreExact(rec.atoms, rec_types, out_coords, lig_types, tree.intra_pairs, tree.nTorsions(), null);
    return .{
        .coords = out_coords,
        .score = score,
        .conf_energy = score.e_inter + score.e_intra,
    };
}
