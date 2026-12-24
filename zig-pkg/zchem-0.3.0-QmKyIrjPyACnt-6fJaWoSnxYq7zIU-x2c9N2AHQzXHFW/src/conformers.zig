//! Conformer ensembles: pairwise RMSD and TFD matrices, clustering,
//! Boltzmann weights, energy windows, multi-record SD files, rotatable
//! bonds, relaxed torsion scans, a systematic rotor search and the
//! refinement of embedded conformers.
//!
//! A set of conformers is `embed.ConformerSet`: one molecule (hydrogens as
//! atoms) and a list of coordinate sets with optional energies in
//! kcal/mol. Distance matrices are condensed (`diversity.condensedIndex`):
//! the lower triangle row by row, `(1,0), (2,0), (2,1), ...`.

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const Io = std.Io;

const mol_mod = @import("mol.zig");
const embed = @import("embed.zig");
const alignment = @import("align.zig");
const diversity = @import("diversity.zig");
const parallel = @import("parallel.zig");
const tfd_mod = @import("tfd.zig");
const sdf = @import("sdf.zig");
const hydrogens = @import("hydrogens.zig");
const descriptors = @import("descriptors.zig");
const mol_transforms = @import("mol_transforms.zig");
const uff = @import("forcefield/uff.zig");
const mmff = @import("forcefield/mmff.zig");
const bfgs = @import("forcefield/bfgs.zig");
const constraints = @import("forcefield/constraints.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Coord = mol_mod.Coord;
pub const ConformerSet = embed.ConformerSet;
pub const Conformer = embed.Conformer;
pub const ForceFieldKind = embed.ForceFieldKind;

/// Boltzmann constant in kcal/(mol K).
pub const boltzmann_constant = 0.0019872041;

pub const Error = Allocator.Error || error{
    /// A conformer set without conformers, or conformers of different
    /// molecules in one set.
    EmptySet,
    DifferentMolecules,
    /// A conformer has no energy (see `computeEnergies`).
    MissingEnergy,
    NoCoordinates,
    /// The force field has no parameters for the molecule.
    NoParameters,
};

// ---------------------------------------------------------------------------
// A force field of either kind.

/// A UFF or MMFF force field behind one interface, with the constraints of
/// `forcefield/constraints.zig` reachable as `constraintSet`.
pub const Field = union(enum) {
    uff: uff.ForceField,
    mmff: mmff.ForceField,

    /// The field of `mol` at its 3D coordinates. `error.NoParameters` for
    /// a molecule the force field does not describe completely.
    pub fn init(allocator: Allocator, mol: *Mol, kind: ForceFieldKind) Error!Field {
        switch (kind) {
            .uff => {
                var f = uff.ForceField.init(allocator, mol, .{}) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.NoCoordinates => return error.NoCoordinates,
                    error.UnsupportedBond => return error.NoParameters,
                };
                if (!f.fullyTyped()) {
                    f.deinit();
                    return error.NoParameters;
                }
                return .{ .uff = f };
            },
            .mmff94, .mmff94s => {
                const variant: mmff.Variant = if (kind == .mmff94) .mmff94 else .mmff94s;
                const f = mmff.ForceField.init(allocator, mol, .{ .variant = variant }) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.NoCoordinates => return error.NoCoordinates,
                    else => return error.NoParameters,
                };
                return .{ .mmff = f };
            },
        }
    }

    pub fn deinit(self: *Field) void {
        switch (self.*) {
            inline else => |*f| f.deinit(),
        }
    }

    /// Energy including the constraints.
    pub fn energy(self: *const Field, pos: []const f64) f64 {
        return switch (self.*) {
            inline else => |*f| f.energy(pos),
        };
    }

    /// Energy without the constraints.
    pub fn energyWithoutConstraints(self: *const Field, pos: []const f64) f64 {
        return switch (self.*) {
            inline else => |*f| blk: {
                const t = f.terms(pos);
                break :blk t.total() - t.constraint;
            },
        };
    }

    pub fn constraintSet(self: *Field) *constraints.Set {
        return switch (self.*) {
            inline else => |*f| &f.constraints,
        };
    }

    pub fn backing(self: *const Field) Allocator {
        return switch (self.*) {
            inline else => |*f| f.allocator,
        };
    }

    pub fn minimize(self: *const Field, gpa: Allocator, pos: []f64, options: bfgs.Options) Allocator.Error!bfgs.Result {
        return switch (self.*) {
            inline else => |*f| f.minimize(gpa, pos, options),
        };
    }
};

fn flatten(allocator: Allocator, coords: []const Coord) Allocator.Error![]f64 {
    return uff.flatten(allocator, coords);
}

/// Sets the coordinates of a molecule from a flat array.
fn unflatten(coords: []Coord, pos: []const f64) void {
    for (coords, 0..) |*c, i| c.* = pos[3 * i ..][0..3].*;
}

// ---------------------------------------------------------------------------
// Distance matrices.

pub const RmsOptions = struct {
    /// Leave hydrogens out (RDKit's `GetBestRMS` on molecules after
    /// `RemoveHs`).
    heavy_atoms_only: bool = true,
    /// Take the best of the symmetries of the molecule; off, atom i is
    /// compared with atom i.
    symmetry: bool = true,
    /// Symmetries considered, at most.
    max_matches: usize = 100_000,
};

/// The atom maps of a conformer set's molecule onto itself.
pub fn rmsMatches(allocator: Allocator, mol: *const Mol, options: RmsOptions) Allocator.Error!alignment.Matches {
    var matches = try alignment.findMatches(allocator, mol, mol, .{
        .heavy_atoms_only = options.heavy_atoms_only,
        .max_matches = if (options.symmetry) options.max_matches else 1,
    });
    if (!options.symmetry) {
        // The identity map, not whichever map was found first.
        errdefer matches.deinit();
        const same = try allocator.dupe(AtomIdx, matches.probe_atoms);
        allocator.free(matches.ref_atoms);
        matches.ref_atoms = same;
    }
    return matches;
}

const RmsJob = struct {
    coords: []const []const Coord,
    matches: *const alignment.Matches,
    out: []f64,

    fn row(job: *const RmsJob, _: *parallel.Worker, i: usize) void {
        for (0..i) |j| {
            const best = alignment.bestAlignment(job.coords[i], job.coords[j], job.matches, null);
            job.out[diversity.condensedIndex(i, j)] = if (best) |b| b.rmsd else 0.0;
        }
    }
};

/// The best RMSD between every two coordinate sets of the molecule: after
/// superposition, over the symmetries of the molecule (RDKit's `GetBestRMS`
/// between conformers). Condensed. With `pool` the rows are spread over its
/// workers. The caller owns the result.
pub fn rmsdMatrix(allocator: Allocator, pool: ?*parallel.Pool, mol: *const Mol, coords: []const []const Coord, options: RmsOptions) Allocator.Error![]f64 {
    const n = coords.len;
    const out = try allocator.alloc(f64, n * (n -| 1) / 2);
    errdefer allocator.free(out);
    if (n < 2) return out;
    var matches = try rmsMatches(allocator, mol, options);
    defer matches.deinit();
    const job: RmsJob = .{ .coords = coords, .matches = &matches, .out = out };
    if (pool) |p| {
        p.forEach(n, .{}, &job, RmsJob.row);
    } else {
        var worker: parallel.Worker = undefined;
        for (0..n) |i| job.row(&worker, i);
    }
    return out;
}

/// The coordinates of every conformer of a set as slices (no copy).
pub fn coordSlices(allocator: Allocator, set: *const ConformerSet) Allocator.Error![][]const Coord {
    const out = try allocator.alloc([]const Coord, set.conformers.len);
    for (set.conformers, out) |c, *o| o.* = c.coords;
    return out;
}

/// `rmsdMatrix` of a conformer set.
pub fn setRmsdMatrix(allocator: Allocator, pool: ?*parallel.Pool, set: *const ConformerSet, options: RmsOptions) Allocator.Error![]f64 {
    const slices = try coordSlices(allocator, set);
    defer allocator.free(slices);
    return rmsdMatrix(allocator, pool, &set.mol, slices, options);
}

/// The torsion fingerprint deviation between every two conformers of a set
/// (`tfd.tfdMatrix`), condensed.
pub fn setTfdMatrix(allocator: Allocator, set: *ConformerSet, options: tfd_mod.Options) tfd_mod.Error![]f64 {
    const slices = try coordSlices(allocator, set);
    defer allocator.free(slices);
    return tfd_mod.tfdMatrix(allocator, &set.mol, slices, options);
}

// ---------------------------------------------------------------------------
// Energies, weights, windows.

/// The energies of a set, in conformer order; `error.MissingEnergy` when
/// one has none.
pub fn energies(allocator: Allocator, set: *const ConformerSet) Error![]f64 {
    const out = try allocator.alloc(f64, set.conformers.len);
    errdefer allocator.free(out);
    for (set.conformers, out) |c, *o| o.* = c.energy orelse return error.MissingEnergy;
    return out;
}

/// Computes the force-field energy of every conformer without one (or of
/// all with `all`), in kcal/mol. Energies of conformers of the force field
/// at their own geometry, as `zchem uff` and `zchem mmff` report them.
pub fn computeEnergies(allocator: Allocator, set: *ConformerSet, kind: ForceFieldKind, all: bool) Error!void {
    for (set.conformers, 0..) |*c, i| {
        if (c.energy != null and !all) continue;
        try set.select(i);
        var field = try Field.init(allocator, &set.mol, kind);
        defer field.deinit();
        const pos = try flatten(allocator, c.coords);
        defer allocator.free(pos);
        c.energy = field.energy(pos);
    }
}

/// Boltzmann weights of the energies (kcal/mol) at `temperature` (K):
/// `exp(-(E - Emin) / kT) / Z`, summing to 1. A temperature of 0 or less
/// gives all the weight to the lowest energy (shared by equal ones). The
/// caller owns the result.
pub fn boltzmannWeights(allocator: Allocator, values: []const f64, temperature: f64) Allocator.Error![]f64 {
    const out = try allocator.alloc(f64, values.len);
    if (values.len == 0) return out;
    var min = values[0];
    for (values) |e| min = @min(min, e);
    var sum: f64 = 0;
    const kt = boltzmann_constant * temperature;
    for (values, out) |e, *w| {
        w.* = if (kt > 0) libm.exp(-(e - min) / kt) else if (e == min) 1.0 else 0.0;
        sum += w.*;
    }
    for (out) |*w| w.* /= sum;
    return out;
}

/// Indices (increasing) of the energies within `window` kcal/mol of the
/// lowest. The caller owns the result.
pub fn energyWindow(allocator: Allocator, values: []const f64, window: f64) Allocator.Error![]u32 {
    var min: f64 = std.math.inf(f64);
    for (values) |e| min = @min(min, e);
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(allocator);
    for (values, 0..) |e, i| {
        if (e - min <= window) try out.append(allocator, @intCast(i));
    }
    return out.toOwnedSlice(allocator);
}

/// Keeps the conformers whose index is in `keep` (increasing), freeing the
/// rest.
pub fn keepConformers(set: *ConformerSet, keep: []const u32) Allocator.Error!void {
    var out: usize = 0;
    var next: usize = 0;
    for (set.conformers, 0..) |c, i| {
        if (next < keep.len and keep[next] == i) {
            set.conformers[out] = c;
            out += 1;
            next += 1;
        } else {
            set.allocator.free(c.coords);
        }
    }
    set.conformers = try set.allocator.realloc(set.conformers, out);
}

/// Orders the conformers by energy, lowest first (those without energy
/// last, in round order).
pub fn sortByEnergy(set: *ConformerSet) void {
    std.mem.sort(Conformer, set.conformers, {}, struct {
        fn less(_: void, a: Conformer, b: Conformer) bool {
            if (a.energy) |ea| {
                if (b.energy) |eb| {
                    if (ea != eb) return ea < eb;
                } else return true;
            } else if (b.energy != null) return false;
            return a.round < b.round;
        }
    }.less);
}

// ---------------------------------------------------------------------------
// Clustering.

pub const Clustering = struct {
    allocator: Allocator,
    clusters: diversity.Clusters,
    /// Per cluster, the member to show: the one of lowest energy (the
    /// centroid without energies).
    representatives: []u32,

    pub fn deinit(self: *Clustering) void {
        self.clusters.deinit();
        self.allocator.free(self.representatives);
        self.* = undefined;
    }

    pub fn len(self: *const Clustering) usize {
        return self.clusters.len();
    }

    /// The cluster of every item. The caller owns the result.
    pub fn assignments(self: *const Clustering, allocator: Allocator, n: usize) Allocator.Error![]u32 {
        const out = try allocator.alloc(u32, n);
        @memset(out, std.math.maxInt(u32));
        for (0..self.clusters.len()) |c| {
            for (self.clusters.get(c)) |m| out[m] = @intCast(c);
        }
        return out;
    }
};

/// Butina clustering of `n` conformers from a condensed distance matrix
/// (`rmsdMatrix`, `setTfdMatrix`): members are within `cutoff` of their
/// centroid. `values` (kcal/mol, one per conformer) picks each cluster's
/// representative, the member of lowest energy (the first on ties).
pub fn cluster(allocator: Allocator, n: usize, matrix: []const f64, cutoff: f64, values: ?[]const f64) Allocator.Error!Clustering {
    std.debug.assert(matrix.len == n * (n -| 1) / 2);
    const condensed: diversity.Condensed = .{ .values = matrix };
    var clusters = try diversity.butina(allocator, n, condensed.distance(), cutoff, .{});
    errdefer clusters.deinit();
    const reps = try allocator.alloc(u32, clusters.len());
    for (reps, 0..) |*r, c| {
        const members = clusters.get(c);
        r.* = members[0];
        if (values) |v| {
            for (members) |m| {
                if (v[m] < v[r.*] or (v[m] == v[r.*] and m < r.*)) r.* = m;
            }
        }
    }
    return .{ .allocator = allocator, .clusters = clusters, .representatives = reps };
}

// ---------------------------------------------------------------------------
// SD files.

/// Field names read as the energy of a conformer, in order of preference.
pub const energy_fields = [_][]const u8{ "ENERGY", "MMFF_ENERGY", "UFF_ENERGY" };

pub const Named = struct {
    /// Title line of the first record.
    name: []u8,
    set: ConformerSet,

    pub fn deinit(self: *Named) void {
        self.set.allocator.free(self.name);
        self.set.deinit();
        self.* = undefined;
    }
};

fn sameTopology(a: *const Mol, b: *const Mol) bool {
    if (a.numAtoms() != b.numAtoms() or a.numBonds() != b.numBonds()) return false;
    for (a.atoms.items, b.atoms.items) |x, y| {
        if (x.atomic_num != y.atomic_num) return false;
    }
    for (a.bonds.items, b.bonds.items) |x, y| {
        if (x.begin != y.begin or x.end != y.end or x.order != y.order) return false;
    }
    return true;
}

/// Reads an SD file as sets of conformers: consecutive records with the
/// same atoms and bonds form one set; the energy is the first of
/// `energy_fields` a record has.
pub const SetReader = struct {
    allocator: Allocator,
    reader: sdf.Reader,
    pending: ?sdf.Record = null,
    /// A record after the first of a set that could not be read: it ends
    /// the set, and the next call returns it.
    pending_error: ?sdf.Reader.Error = null,

    pub fn init(allocator: Allocator, input: *Io.Reader) SetReader {
        return .{ .allocator = allocator, .reader = sdf.Reader.init(allocator, input, .{ .remove_hs = false }) };
    }

    pub fn deinit(self: *SetReader) void {
        if (self.pending) |*p| p.deinit();
        self.reader.deinit();
    }

    fn take(self: *SetReader) sdf.Reader.Error!?sdf.Record {
        if (self.pending_error) |err| {
            self.pending_error = null;
            return err;
        }
        if (self.pending) |p| {
            self.pending = null;
            return p;
        }
        return self.reader.next();
    }

    fn energyOf(record: *const sdf.Record) ?f64 {
        for (energy_fields) |f| {
            if (record.get(f)) |text| {
                if (std.fmt.parseFloat(f64, std.mem.trim(u8, text, " \t\r\n"))) |v| return v else |_| {}
            }
        }
        return null;
    }

    /// The next set, or null at the end of the file. A record that cannot
    /// be read is an error (the reader continues with the one after it on
    /// the next call); one inside a set ends the set there, and the call
    /// after the one that returns the set returns the error
    /// (`reader.record_no` is then that record's number).
    pub fn next(self: *SetReader) (Error || sdf.Reader.Error)!?Named {
        var first = (try self.take()) orelse return null;
        defer first.deinit();
        const coords0 = first.mol.coords orelse return error.NoCoordinates;
        const gpa = self.allocator;
        var list: std.ArrayList(Conformer) = .empty;
        errdefer {
            for (list.items) |c| gpa.free(c.coords);
            list.deinit(gpa);
        }
        try list.ensureUnusedCapacity(gpa, 1);
        list.appendAssumeCapacity(.{ .coords = try gpa.dupe(Coord, coords0), .energy = energyOf(&first), .converged = true, .round = 0 });
        var mol = try first.mol.clone(gpa);
        errdefer mol.deinit();
        mol.clearCoords();
        const name = try gpa.dupe(u8, first.name);
        errdefer gpa.free(name);
        var count: u32 = 1;
        var three_d = first.mol.coords_3d;
        while (true) {
            var record = (self.reader.next() catch |err| switch (err) {
                error.OutOfMemory, error.ReadFailed, error.StreamTooLong => return err,
                else => {
                    self.pending_error = err;
                    break;
                },
            }) orelse break;
            if (!sameTopology(&mol, &record.mol) or record.mol.coords == null) {
                self.pending = record;
                break;
            }
            defer record.deinit();
            three_d = three_d or record.mol.coords_3d;
            try list.ensureUnusedCapacity(gpa, 1);
            const copy = try gpa.dupe(Coord, record.mol.coords.?);
            list.appendAssumeCapacity(.{ .coords = copy, .energy = energyOf(&record), .converged = true, .round = count });
            count += 1;
        }
        // Drawings are not conformers: a set read from 2D records would get
        // force-field energies of flat molecules (`ConformerSet.select`
        // marks every geometry 3D).
        if (!three_d) return error.NoCoordinates;
        mol.coords_3d = true;
        return .{ .name = name, .set = .{ .allocator = gpa, .mol = mol, .conformers = try list.toOwnedSlice(gpa) } };
    }
};

pub const WriteOptions = struct {
    /// Title line of every record.
    name: []const u8 = "",
    /// The field the energy goes to (kcal/mol).
    energy_field: []const u8 = "ENERGY",
    /// Also write `REL_ENERGY`, the energy above the lowest written.
    relative_energy: bool = true,
    /// A `WEIGHT` field per conformer (indexed like the set).
    weights: ?[]const f64 = null,
    /// A `CLUSTER` field per conformer (from 1).
    clusters: ?[]const u32 = null,
    /// The order to write the conformers in (default: the set's).
    order: ?[]const u32 = null,
};

/// Writes the conformers as consecutive records of an SD file: fields
/// `CONFORMER` (from 1, the set's index), the energy, `REL_ENERGY`,
/// `WEIGHT` and `CLUSTER` as asked. Leaves conformer 0 or the last one
/// written in `set.mol`.
pub fn writeSdf(allocator: Allocator, out: *Io.Writer, set: *ConformerSet, options: WriteOptions) (Error || sdf.Writer.Error)!void {
    var writer = sdf.Writer.init(allocator, out);
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var min: f64 = std.math.inf(f64);
    for (set.conformers) |c| if (c.energy) |e| {
        min = @min(min, e);
    };
    const n = if (options.order) |o| o.len else set.conformers.len;
    for (0..n) |k| {
        _ = arena_state.reset(.retain_capacity);
        const i: usize = if (options.order) |o| o[k] else k;
        const c = set.conformers[i];
        try set.select(i);
        var fields: std.ArrayList(sdf.Field) = .empty;
        try fields.append(arena, .{ .name = "CONFORMER", .value = try std.fmt.allocPrint(arena, "{d}", .{i + 1}) });
        if (c.energy) |e| {
            try fields.append(arena, .{ .name = options.energy_field, .value = try std.fmt.allocPrint(arena, "{d:.6}", .{e}) });
            if (options.relative_energy) {
                try fields.append(arena, .{ .name = "REL_ENERGY", .value = try std.fmt.allocPrint(arena, "{d:.6}", .{e - min}) });
            }
        }
        if (options.weights) |w| try fields.append(arena, .{ .name = "WEIGHT", .value = try std.fmt.allocPrint(arena, "{e}", .{w[i]}) });
        if (options.clusters) |cl| try fields.append(arena, .{ .name = "CLUSTER", .value = try std.fmt.allocPrint(arena, "{d}", .{cl[i] + 1}) });
        try writer.write(&set.mol, options.name, fields.items);
    }
}

// ---------------------------------------------------------------------------
// Rotatable bonds.

/// A rotatable bond with the four atoms that give its dihedral.
pub const Rotor = struct {
    bond: BondIdx,
    /// i-j-k-l with `j-k` the bond: i and l are neighbours reached by
    /// bonds that are not rotatable themselves where possible (hydrogens
    /// first), so that turning one rotor does not move another's reference.
    atoms: [4]AtomIdx,
};

/// The rotatable bonds of a molecule, by the definition of
/// `descriptors.rotatableBondCount` (RDKit's strict one), for a molecule
/// with or without hydrogens as atoms. Bond indices and atoms are those of
/// `mol`. The caller owns the result.
pub fn rotors(allocator: Allocator, mol: *const Mol) Allocator.Error![]Rotor {
    var copy = try mol.clone(allocator);
    defer copy.deinit();
    copy.clearCoords();
    const origin = try allocator.alloc(AtomIdx, mol.numAtoms());
    defer allocator.free(origin);
    for (origin, 0..) |*o, i| o.* = @intCast(i);
    _ = try hydrogens.removeHsTracked(&copy, origin);
    const bonds = try descriptors.rotatableBonds(allocator, &copy);
    defer allocator.free(bonds);

    const is_rotor = try allocator.alloc(bool, mol.numBonds());
    defer allocator.free(is_rotor);
    @memset(is_rotor, false);
    const pairs = try allocator.alloc([2]AtomIdx, bonds.len);
    defer allocator.free(pairs);
    for (bonds, pairs) |bi, *p| {
        const b = copy.bonds.items[bi];
        p.* = .{ origin[b.begin], origin[b.end] };
        if (mol.bondBetween(p[0], p[1])) |orig| is_rotor[orig] = true;
    }
    var out: std.ArrayList(Rotor) = .empty;
    errdefer out.deinit(allocator);
    for (pairs) |p| {
        const bi = mol.bondBetween(p[0], p[1]) orelse continue;
        try out.append(allocator, .{ .bond = bi, .atoms = .{
            referenceNeighbor(mol, is_rotor, p[0], p[1]),
            p[0],
            p[1],
            referenceNeighbor(mol, is_rotor, p[1], p[0]),
        } });
    }
    return out.toOwnedSlice(allocator);
}

/// A neighbour of `centre` other than `exclude`: preferably over a bond
/// that is not a rotor, hydrogens first, then the lowest index.
fn referenceNeighbor(mol: *const Mol, is_rotor: []const bool, centre: AtomIdx, exclude: AtomIdx) AtomIdx {
    var best: ?AtomIdx = null;
    var best_key: u32 = std.math.maxInt(u32);
    for (mol.bondsOf(centre)) |bi| {
        const o = mol.neighbor(centre, bi);
        if (o == exclude) continue;
        const key: u32 = (@as(u32, @intFromBool(is_rotor[bi])) << 31) | (@as(u32, @intFromBool(mol.atoms.items[o].atomic_num != 1)) << 30) | o;
        if (key < best_key) {
            best_key = key;
            best = o;
        }
    }
    return best.?;
}

// ---------------------------------------------------------------------------
// Torsion scan.

pub const ScanOptions = struct {
    force_field: ForceFieldKind = .mmff94,
    /// First and last angle (degrees) and the step between them.
    from: f64 = -180.0,
    to: f64 = 180.0,
    step: f64 = 10.0,
    /// Force constant of the torsion constraint, kcal/mol per degree^2.
    force_constant: f64 = 100.0,
    max_iterations: u32 = 2000,
    gradient_tolerance: f64 = 1e-4,
    method: bfgs.Method = .bfgs,
    /// Start each point from the geometry of the previous one (a relaxed
    /// scan); off, from the input geometry turned to the angle.
    continuation: bool = true,
};

pub const ScanResult = struct {
    allocator: Allocator,
    n_atoms: usize,
    /// The dihedral each point was constrained to (degrees).
    angles: []f64,
    /// The dihedral each point reached (degrees, -180 to 180).
    achieved: []f64,
    /// Force-field energy without the constraint, kcal/mol.
    energies: []f64,
    converged: []bool,
    /// `n_atoms` positions per point, point after point.
    coords: []Coord,

    pub fn deinit(self: *ScanResult) void {
        self.allocator.free(self.angles);
        self.allocator.free(self.achieved);
        self.allocator.free(self.energies);
        self.allocator.free(self.converged);
        self.allocator.free(self.coords);
        self.* = undefined;
    }

    pub fn geometry(self: *const ScanResult, point: usize) []const Coord {
        return self.coords[point * self.n_atoms ..][0..self.n_atoms];
    }
};

/// The dihedral i-j-k-l (degrees, IUPAC sign) of flat positions.
pub fn dihedralDeg(pos: []const f64, atoms: [4]AtomIdx) f64 {
    return constraints.dihedralDegrees(pos, atoms[0], atoms[1], atoms[2], atoms[3]);
}

pub const ScanError = Error || mol_transforms.Error || constraints.Error;

/// The most points a torsion scan takes (`torsion-scan` refuses more).
pub const max_scan_points = 100001;

/// A relaxed scan of the dihedral `atoms` (bond `atoms[1]-atoms[2]` outside
/// rings): for every angle from `from` to `to` in steps of `step`, the
/// atoms beyond the bond are turned to the angle, a torsion constraint
/// holds it there, and the rest of the molecule is minimized with the force
/// field. `mol` needs 3D coordinates; it is not changed. The constraint is
/// built at the input geometry, as RDKit does with `MMFFAddTorsionConstraint`.
pub fn torsionScan(allocator: Allocator, mol: *const Mol, atoms: [4]AtomIdx, options: ScanOptions) ScanError!ScanResult {
    for (0..4) |i| {
        if (atoms[i] >= mol.numAtoms()) return error.BadAtom;
        for (0..i) |j| if (atoms[i] == atoms[j]) return error.RepeatedAtoms;
    }
    if (!(options.step > 0 and std.math.isFinite(options.step) and std.math.isFinite(options.from) and
        std.math.isFinite(options.to) and options.to >= options.from)) return error.BadValue;
    const points = @floor((options.to - options.from) / options.step + 1e-9) + 1;
    if (!(points <= max_scan_points)) return error.BadValue;
    var work = try mol.clone(allocator);
    defer work.deinit();
    if (work.coords == null) return error.NoCoordinates;
    const n = work.numAtoms();
    var field = try Field.init(allocator, &work, options.force_field);
    defer field.deinit();

    const count: usize = @intFromFloat(points);
    const angles = try allocator.alloc(f64, count);
    errdefer allocator.free(angles);
    const achieved = try allocator.alloc(f64, count);
    errdefer allocator.free(achieved);
    const energy_values = try allocator.alloc(f64, count);
    errdefer allocator.free(energy_values);
    const converged = try allocator.alloc(bool, count);
    errdefer allocator.free(converged);
    const coords = try allocator.alloc(Coord, count * n);
    errdefer allocator.free(coords);
    // The errdefers above free the arrays on failure.
    var result: ScanResult = .{
        .allocator = allocator,
        .n_atoms = n,
        .angles = angles,
        .achieved = achieved,
        .energies = energy_values,
        .converged = converged,
        .coords = coords,
    };

    const start = try allocator.dupe(Coord, work.coords.?);
    defer allocator.free(start);
    const start_flat = try flatten(allocator, start);
    defer allocator.free(start_flat);
    const pos = try allocator.alloc(f64, 3 * n);
    defer allocator.free(pos);
    for (0..count) |p| {
        const angle = options.from + @as(f64, @floatFromInt(p)) * options.step;
        if (p == 0 or !options.continuation) {
            @memcpy(work.coords.?, start);
        } else {
            @memcpy(work.coords.?, result.geometry(p - 1));
        }
        try mol_transforms.setDihedralDeg(allocator, &work, atoms[0], atoms[1], atoms[2], atoms[3], angle);
        const set = field.constraintSet();
        set.clear();
        try set.addTorsion(field.backing(), start_flat, atoms[0], atoms[1], atoms[2], atoms[3], false, angle, angle, options.force_constant);
        for (work.coords.?, 0..) |c, i| pos[3 * i ..][0..3].* = c;
        const r = try field.minimize(allocator, pos, .{
            .max_iterations = options.max_iterations,
            .gradient_tolerance = options.gradient_tolerance,
            .method = options.method,
        });
        unflatten(work.coords.?, pos);
        result.angles[p] = angle;
        result.achieved[p] = dihedralDeg(pos, atoms);
        result.energies[p] = field.energyWithoutConstraints(pos);
        result.converged[p] = r.converged();
        @memcpy(result.coords[p * n ..][0..n], work.coords.?);
    }
    return result;
}

// ---------------------------------------------------------------------------
// Systematic rotor search.

pub const RotorSearchOptions = struct {
    force_field: ForceFieldKind = .mmff94,
    /// More rotatable bonds than this is an error (the number of starting
    /// geometries is `values.len` to that power).
    max_rotors: u32 = 4,
    /// The dihedrals (degrees) every rotor takes.
    values: []const f64 = &.{ -60.0, 60.0, 180.0 },
    /// At most this many starting geometries.
    max_combinations: u32 = 20_000,
    /// Starting geometries with two atoms three or more bonds apart closer
    /// than this (Angstrom) are not minimized.
    clash_distance: f64 = 0.8,
    max_iterations: u32 = 2000,
    method: bfgs.Method = .bfgs,
    /// Conformers whose RMSD to a lower one is below this are dropped (0:
    /// keep all).
    prune_rms: f64 = 0.3,
    /// Keep only conformers within this many kcal/mol of the lowest.
    energy_window: ?f64 = null,
    rms: RmsOptions = .{},
};

pub const SearchError = ScanError || embed.Error || error{
    TooManyRotors,
    TooManyCombinations,
};

/// Generates conformers by turning every rotatable bond of `mol` (3D
/// coordinates, hydrogens as atoms; the geometry the turns start from) to
/// every combination of `options.values`, minimizing each with the force
/// field, and keeping the distinct minima (lowest energy first). The input
/// geometry is minimized too.
pub fn rotorSearchFrom(allocator: Allocator, mol: *const Mol, options: RotorSearchOptions) SearchError!ConformerSet {
    const list = try rotors(allocator, mol);
    defer allocator.free(list);
    if (list.len > options.max_rotors) return error.TooManyRotors;
    const n_values = options.values.len;
    var combos: u64 = 1;
    for (list) |_| {
        combos *= @max(n_values, 1);
        if (combos > options.max_combinations) return error.TooManyCombinations;
    }

    var work = try mol.clone(allocator);
    // Until the set below takes it over.
    var work_owned = true;
    errdefer if (work_owned) work.deinit();
    const start = try allocator.dupe(Coord, work.coords orelse return error.NoCoordinates);
    defer allocator.free(start);
    var field = try Field.init(allocator, &work, options.force_field);
    defer field.deinit();

    // Pairs three or more bonds apart, for the clash test.
    const far = try farPairs(allocator, mol);
    defer allocator.free(far);
    const clash2 = options.clash_distance * options.clash_distance;

    var found: std.ArrayList(Conformer) = .empty;
    errdefer {
        for (found.items) |c| allocator.free(c.coords);
        found.deinit(allocator);
    }
    const n = work.numAtoms();
    const pos = try allocator.alloc(f64, 3 * n);
    defer allocator.free(pos);
    const digits = try allocator.alloc(usize, list.len);
    defer allocator.free(digits);
    @memset(digits, 0);
    var round: u32 = 0;
    var combo: u64 = 0;
    while (combo < combos) : (combo += 1) {
        // The first combination is the input geometry itself.
        @memcpy(work.coords.?, start);
        if (combo > 0) {
            for (list, digits) |r, d| {
                try mol_transforms.setDihedralDeg(allocator, &work, r.atoms[0], r.atoms[1], r.atoms[2], r.atoms[3], options.values[d]);
            }
        }
        // Next combination (odometer).
        var k: usize = 0;
        while (k < digits.len) : (k += 1) {
            digits[k] += 1;
            if (digits[k] < n_values) break;
            digits[k] = 0;
        }
        if (combo > 0 and clashes(work.coords.?, far, clash2)) continue;
        for (work.coords.?, 0..) |c, i| pos[3 * i ..][0..3].* = c;
        const r = try field.minimize(allocator, pos, .{ .max_iterations = options.max_iterations, .method = options.method });
        const e = field.energy(pos);
        if (!std.math.isFinite(e)) continue;
        const coords = try allocator.alloc(Coord, n);
        errdefer allocator.free(coords);
        unflatten(coords, pos);
        try found.append(allocator, .{ .coords = coords, .energy = e, .converged = r.converged(), .round = round });
        round += 1;
    }

    var set: ConformerSet = .{ .allocator = allocator, .mol = work, .conformers = try found.toOwnedSlice(allocator) };
    work_owned = false;
    errdefer set.deinit();
    set.mol.clearCoords();
    sortByEnergy(&set);
    if (options.prune_rms > 0) try pruneByRms(allocator, &set, options.prune_rms, options.rms);
    if (options.energy_window) |w| {
        const values = try energies(allocator, &set);
        defer allocator.free(values);
        const keep = try energyWindow(allocator, values, w);
        defer allocator.free(keep);
        try keepConformers(&set, keep);
    }
    return set;
}

/// `rotorSearchFrom` on a conformer `embed.embed` generates from a
/// sanitized molecule without 3D coordinates.
pub fn rotorSearch(allocator: Allocator, mol: *const Mol, embed_options: embed.Options, options: RotorSearchOptions) SearchError!ConformerSet {
    var eo = embed_options;
    eo.force_field = options.force_field;
    var start = try embed.embed(allocator, mol, eo);
    defer start.deinit();
    return rotorSearchFrom(allocator, &start, options);
}

fn farPairs(allocator: Allocator, mol: *const Mol) Allocator.Error![]const [2]u32 {
    const n = mol.numAtoms();
    var out: std.ArrayList([2]u32) = .empty;
    errdefer out.deinit(allocator);
    const dist = try allocator.alloc(u8, n);
    defer allocator.free(dist);
    var queue: std.ArrayList(u32) = .empty;
    defer queue.deinit(allocator);
    for (0..n) |s| {
        @memset(dist, 255);
        dist[s] = 0;
        queue.clearRetainingCapacity();
        try queue.append(allocator, @intCast(s));
        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            const u = queue.items[head];
            if (dist[u] >= 2) continue;
            for (mol.bondsOf(u)) |bi| {
                const v = mol.neighbor(u, bi);
                if (dist[v] != 255) continue;
                dist[v] = dist[u] + 1;
                try queue.append(allocator, v);
            }
        }
        for (s + 1..n) |t| {
            if (dist[t] == 255) try out.append(allocator, .{ @intCast(s), @intCast(t) });
        }
    }
    return out.toOwnedSlice(allocator);
}

fn clashes(coords: []const Coord, far: []const [2]u32, clash2: f64) bool {
    for (far) |p| {
        const a = coords[p[0]];
        const b = coords[p[1]];
        const d = [3]f64{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
        if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < clash2) return true;
    }
    return false;
}

/// Drops every conformer whose RMSD to one before it (so of lower energy,
/// for a sorted set) is below `threshold` (RDKit's `pruneRmsThresh`).
pub fn pruneByRms(allocator: Allocator, set: *ConformerSet, threshold: f64, options: RmsOptions) Allocator.Error!void {
    if (set.conformers.len < 2) return;
    var matches = try rmsMatches(allocator, &set.mol, options);
    defer matches.deinit();
    var kept: usize = 0;
    for (0..set.conformers.len) |i| {
        const c = set.conformers[i];
        var far_enough = true;
        for (set.conformers[0..kept]) |k| {
            const best = alignment.bestAlignment(k.coords, c.coords, &matches, null) orelse continue;
            if (best.rmsd < threshold) {
                far_enough = false;
                break;
            }
        }
        if (far_enough) {
            set.conformers[kept] = c;
            kept += 1;
        } else {
            set.allocator.free(c.coords);
        }
    }
    set.conformers = try set.allocator.realloc(set.conformers, kept);
}

// ---------------------------------------------------------------------------
// Refinement.

pub const RefineOptions = struct {
    force_field: ForceFieldKind = .mmff94,
    max_iterations: u32 = 2000,
    method: bfgs.Method = .lbfgs,
    gradient_tolerance: f64 = 1e-4,
    /// Sort by the new energies.
    sort: bool = true,
};

/// Minimizes every conformer of a set (for example the result of
/// `embed.embedMultiple`) with a force field and the minimizer of the
/// options, replacing coordinates and energies. `error.NoParameters` when
/// the force field does not describe the molecule (nothing is changed).
pub fn refine(allocator: Allocator, set: *ConformerSet, options: RefineOptions) Error!void {
    if (set.conformers.len == 0) return;
    try set.select(0);
    var probe = try Field.init(allocator, &set.mol, options.force_field);
    probe.deinit();
    for (set.conformers, 0..) |*c, i| {
        try set.select(i);
        var field = try Field.init(allocator, &set.mol, options.force_field);
        defer field.deinit();
        const pos = try flatten(allocator, c.coords);
        defer allocator.free(pos);
        const r = try field.minimize(allocator, pos, .{
            .max_iterations = options.max_iterations,
            .gradient_tolerance = options.gradient_tolerance,
            .method = options.method,
        });
        unflatten(c.coords, pos);
        c.energy = field.energy(pos);
        c.converged = r.converged();
    }
    if (options.sort) sortByEnergy(set);
}

// ---------------------------------------------------------------------------
// Tests.

const testing = std.testing;
const root = @import("root.zig");

test "Boltzmann weights" {
    const w = try boltzmannWeights(testing.allocator, &.{ 0.0, 1.0, 2.0 }, 300.0);
    defer testing.allocator.free(w);
    const kt = boltzmann_constant * 300.0;
    const z = 1.0 + libm.exp(-1.0 / kt) + libm.exp(-2.0 / kt);
    try testing.expectApproxEqAbs(1.0 / z, w[0], 1e-12);
    try testing.expectApproxEqAbs(libm.exp(-1.0 / kt) / z, w[1], 1e-12);
    var sum: f64 = 0;
    for (w) |x| sum += x;
    try testing.expectApproxEqAbs(@as(f64, 1.0), sum, 1e-12);
    const cold = try boltzmannWeights(testing.allocator, &.{ 3.0, 1.0, 1.0 }, 0.0);
    defer testing.allocator.free(cold);
    try testing.expectApproxEqAbs(@as(f64, 0.5), cold[1], 1e-12);
    try testing.expectEqual(@as(f64, 0), cold[0]);
}

test "energy window" {
    const keep = try energyWindow(testing.allocator, &.{ 5.0, 1.0, 3.5, 1.2 }, 2.0);
    defer testing.allocator.free(keep);
    try testing.expectEqualSlices(u32, &.{ 1, 3 }, keep);
}

test "clusters of a small matrix choose the lowest energy" {
    // 0-1-2 close together, 3 alone.
    const matrix = [_]f64{ 0.1, 0.2, 0.1, 5.0, 5.0, 5.0 };
    var c = try cluster(testing.allocator, 4, &matrix, 0.25, &.{ 2.0, 1.0, 0.5, 0.0 });
    defer c.deinit();
    try testing.expectEqual(@as(usize, 2), c.len());
    try testing.expectEqual(@as(u32, 2), c.representatives[0]);
    try testing.expectEqual(@as(u32, 3), c.representatives[1]);
}

fn embedEthylbenzoate(allocator: Allocator) !Mol {
    var m = try root.parseSmiles(allocator, "CCOC(=O)c1ccccc1", .{});
    defer m.deinit();
    return embed.embed(allocator, &m, .{});
}

test "rotors of a molecule with hydrogens as atoms match the descriptor" {
    var m = try embedEthylbenzoate(testing.allocator);
    defer m.deinit();
    const list = try rotors(testing.allocator, &m);
    defer testing.allocator.free(list);
    var plain = try root.parseSmiles(testing.allocator, "CCOC(=O)c1ccccc1", .{});
    defer plain.deinit();
    try testing.expectEqual(try descriptors.rotatableBondCount(&plain), @as(u32, @intCast(list.len)));
    for (list) |r| {
        try testing.expect(m.bondBetween(r.atoms[1], r.atoms[2]).? == r.bond);
        try testing.expect(m.bondBetween(r.atoms[0], r.atoms[1]) != null);
        try testing.expect(m.bondBetween(r.atoms[2], r.atoms[3]) != null);
    }
}

test "a torsion scan reaches its angles and a rotor search finds minima" {
    const gpa = testing.allocator;
    var m = try root.parseSmiles(gpa, "CCCC", .{});
    defer m.deinit();
    var conf = try embed.embed(gpa, &m, .{ .force_field = .mmff94 });
    defer conf.deinit();
    // Heavy atoms 0-1-2-3.
    var scan = try torsionScan(gpa, &conf, .{ 0, 1, 2, 3 }, .{ .step = 30.0, .force_constant = 100.0 });
    defer scan.deinit();
    try testing.expectEqual(@as(usize, 13), scan.angles.len);
    for (scan.angles, scan.achieved) |want, got| {
        const diff = @abs(constraints.normalizeAngleDeg(want - got));
        try testing.expect(diff < 0.5);
    }
    // Anti is lower than the eclipsed geometry (0 degrees).
    var anti: f64 = 0;
    var eclipsed: f64 = 0;
    for (scan.angles, scan.energies) |a, e| {
        if (a == 180.0) anti = e;
        if (a == 0.0) eclipsed = e;
    }
    try testing.expect(anti < eclipsed - 1.0);
    try testing.expectError(error.RepeatedAtoms, torsionScan(gpa, &conf, .{ 3, 0, 1, 0 }, .{}));
    try testing.expectError(error.BadAtom, torsionScan(gpa, &conf, .{ 0, 1, 2, 99 }, .{}));
    try testing.expectError(error.BadValue, torsionScan(gpa, &conf, .{ 0, 1, 2, 3 }, .{ .from = std.math.nan(f64) }));

    var set = try rotorSearchFrom(gpa, &conf, .{ .prune_rms = 0.2 });
    defer set.deinit();
    // Butane has anti and gauche (the two gauche are mirror images, equal
    // by RMSD only with symmetry that does not include reflection).
    try testing.expect(set.conformers.len >= 2);
    try testing.expect(set.conformers[0].energy.? <= set.conformers[set.conformers.len - 1].energy.?);
}

test "a rotor search that runs out of memory frees everything once" {
    const gpa = testing.allocator;
    var m = try root.parseSmiles(gpa, "CCCC", .{});
    defer m.deinit();
    var conf = try embed.embed(gpa, &m, .{ .force_field = .mmff94 });
    defer conf.deinit();
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_index });
        var set = rotorSearchFrom(failing.allocator(), &conf, .{ .prune_rms = 0.2, .energy_window = 10.0 }) catch |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        set.deinit();
        break;
    }
}

test "L-BFGS and BFGS reach the same energy through a force field" {
    const gpa = testing.allocator;
    var m = try root.parseSmiles(gpa, "CC(C)Cc1ccc(cc1)C(C)C(=O)O", .{});
    defer m.deinit();
    var conf = try embed.embed(gpa, &m, .{ .optimize = false });
    defer conf.deinit();
    inline for (.{ ForceFieldKind.uff, ForceFieldKind.mmff94 }) |kind| {
        var field = try Field.init(gpa, &conf, kind);
        defer field.deinit();
        const a = try flatten(gpa, conf.coords.?);
        defer gpa.free(a);
        const b = try gpa.dupe(f64, a);
        defer gpa.free(b);
        _ = try field.minimize(gpa, a, .{ .max_iterations = 2000 });
        _ = try field.minimize(gpa, b, .{ .max_iterations = 2000, .method = .lbfgs });
        try testing.expectApproxEqAbs(field.energy(a), field.energy(b), 0.05);
    }
}

test "SD files round trip with energies" {
    const gpa = testing.allocator;
    var m = try root.parseSmiles(gpa, "CCO", .{});
    defer m.deinit();
    var set = try embed.embedMultiple(gpa, &m, .{ .force_field = .mmff94 }, .{ .num_conformers = 3 });
    defer set.deinit();
    var buffer: Io.Writer.Allocating = .init(gpa);
    defer buffer.deinit();
    try writeSdf(gpa, &buffer.writer, &set, .{ .name = "ethanol" });
    var input: Io.Reader = .fixed(buffer.written());
    var reader = SetReader.init(gpa, &input);
    defer reader.deinit();
    var named = (try reader.next()).?;
    defer named.deinit();
    try testing.expectEqualStrings("ethanol", named.name);
    try testing.expectEqual(set.conformers.len, named.set.conformers.len);
    for (set.conformers, named.set.conformers) |a, b| {
        try testing.expectApproxEqAbs(a.energy.?, b.energy.?, 1e-5);
    }
    try testing.expect((try reader.next()) == null);
}

test "a set of drawings is not read as conformers" {
    const gpa = testing.allocator;
    const text =
        \\ethanol
        \\  zchem             2D
        \\
        \\  3  2  0  0  0  0  0  0  0  0999 V2000
        \\    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\    2.2500    1.2990    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
        \\  1  2  1  0
        \\  2  3  1  0
        \\M  END
        \\$$$$
        \\
    ;
    var input: Io.Reader = .fixed(text);
    var reader = SetReader.init(gpa, &input);
    defer reader.deinit();
    try testing.expectError(error.NoCoordinates, reader.next());
    try testing.expect((try reader.next()) == null);
}

test "an unreadable record inside a set ends it and is reported" {
    const gpa = testing.allocator;
    var m = try root.parseSmiles(gpa, "CCO", .{});
    defer m.deinit();
    var set = try embed.embedMultiple(gpa, &m, .{}, .{ .num_conformers = 3 });
    defer set.deinit();
    try testing.expectEqual(@as(usize, 3), set.conformers.len);
    var buffer: Io.Writer.Allocating = .init(gpa);
    defer buffer.deinit();
    try writeSdf(gpa, &buffer.writer, &set, .{ .name = "ethanol" });
    // Record 2 of 3 replaced by one the reader rejects.
    const text = buffer.written();
    const end1 = (std.mem.indexOf(u8, text, "$$$$\n") orelse return error.TestUnexpectedResult) + 5;
    const end2 = (std.mem.indexOfPos(u8, text, end1, "$$$$\n") orelse return error.TestUnexpectedResult) + 5;
    const bad = try std.mem.concat(gpa, u8, &.{ text[0..end1], "garbage\n\n\nnot a counts line\nM  END\n$$$$\n", text[end2..] });
    defer gpa.free(bad);
    var input: Io.Reader = .fixed(bad);
    var reader = SetReader.init(gpa, &input);
    defer reader.deinit();
    var first = (try reader.next()).?;
    defer first.deinit();
    try testing.expectEqual(@as(usize, 1), first.set.conformers.len);
    if (reader.next()) |result| {
        var r = result;
        if (r) |*n| n.deinit();
        return error.TestUnexpectedResult;
    } else |_| {}
    try testing.expectEqual(@as(usize, 2), reader.reader.record_no);
    var rest = (try reader.next()).?;
    defer rest.deinit();
    try testing.expectEqual(@as(usize, 1), rest.set.conformers.len);
    try testing.expect((try reader.next()) == null);
}

test "embedded conformers refine with MMFF and L-BFGS" {
    const gpa = testing.allocator;
    var m = try root.parseSmiles(gpa, "CCCOC(=O)c1ccccc1", .{});
    defer m.deinit();
    var set = try embed.embedMultiple(gpa, &m, .{}, .{ .num_conformers = 4 });
    defer set.deinit();
    try refine(gpa, &set, .{});
    for (set.conformers) |c| {
        try testing.expect(c.converged);
        try testing.expect(std.math.isFinite(c.energy.?));
    }
    for (set.conformers[1..], 0..) |c, i| try testing.expect(c.energy.? >= set.conformers[i].energy.?);
    // Refined conformers are minima of the field: another BFGS run does not
    // lower the energy of the first by more than a little.
    try set.select(0);
    var field = try Field.init(gpa, &set.mol, .mmff94);
    defer field.deinit();
    const pos = try flatten(gpa, set.conformers[0].coords);
    defer gpa.free(pos);
    const before = field.energy(pos);
    _ = try field.minimize(gpa, pos, .{ .max_iterations = 500 });
    try testing.expect(field.energy(pos) > before - 0.01);
}

test "fixed atoms and position constraints hold through minimization" {
    const gpa = testing.allocator;
    var m = try root.parseSmiles(gpa, "CC(C)CO", .{});
    defer m.deinit();
    var conf = try embed.embed(gpa, &m, .{ .optimize = false });
    defer conf.deinit();
    inline for (.{ ForceFieldKind.uff, ForceFieldKind.mmff94 }) |kind| {
        var field = try Field.init(gpa, &conf, kind);
        defer field.deinit();
        const start = try flatten(gpa, conf.coords.?);
        defer gpa.free(start);
        const set = field.constraintSet();
        try set.addFixed(gpa, @intCast(conf.numAtoms()), 0);
        try set.addFixed(gpa, @intCast(conf.numAtoms()), 1);
        try set.addPosition(gpa, start, 2, 0.0, 1000.0);
        const pos = try gpa.dupe(f64, start);
        defer gpa.free(pos);
        _ = try field.minimize(gpa, pos, .{ .max_iterations = 2000, .method = .lbfgs });
        try testing.expectEqualSlices(f64, start[0..6], pos[0..6]);
        const d = [3]f64{ pos[6] - start[6], pos[7] - start[7], pos[8] - start[8] };
        try testing.expect(@sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) < 0.02);
    }
}
