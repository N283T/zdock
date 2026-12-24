//! Protonation states of a molecule at a pH range, after Dimorphite-DL
//! (Ropp et al., J. Cheminform. 11, 14, 2019; version 2.1.0 of
//! `durrantlab/dimorphite_dl`).
//!
//! The method is a table of ionizable groups, each a SMARTS pattern with
//! the mean and standard deviation of the pKa of one or two of its atoms
//! (`protonation_data/site_substructures.smarts`, Dimorphite's file,
//! embedded unchanged). A site whose pKa range, mean plus or minus
//! `precision` standard deviations, overlaps the pH range is taken in both
//! states; one whose mean lies above the range stays protonated, below it
//! deprotonated. Every combination of the sites' states is a variant.
//!
//! The steps are Dimorphite's, function by function (each names its
//! counterpart):
//!
//! 1. The input is neutralized with Dimorphite's own rules (`neutralize`),
//!    not `standardize.Uncharger`: Dimorphite protonates every anion and
//!    deprotonates every cation that has a hydrogen, whatever the net
//!    charge, and the site patterns are written for the result (an acid
//!    as `O-H`, an amine without its proton).
//! 2. The neutral molecule is written as canonical SMILES and read back, as
//!    Dimorphite does, so the atom order that the rest depends on is the
//!    canonical one.
//! 3. The patterns are matched in table order on the molecule with explicit
//!    hydrogens. A match claims its site atoms and their hydrogens; once a
//!    pattern is done, the other non-carbon atoms of its matches are
//!    claimed too. A later pattern only matches unclaimed atoms, so the
//!    first, more specific, entry for a group wins (`detect.py`).
//! 4. Sites are applied one after the other, branching where a site has
//!    both states (`change.py`). After each site duplicates are merged, and
//!    if there are more than `max_variants` the most probable at the middle
//!    of the pH range are kept (`run.py`).
//!
//! Deliberate differences, listed in `docs/other-tools-differences.md`:
//! where a neutralization rule fits at several places, the place is chosen
//! by canonical rank rather than by input atom order, so that the result
//! does not depend on the order atoms were written in; the textual azide
//! repair Dimorphite applies to SMILES it is given (`N=N=N`) has no
//! counterpart, since zchem reads molecules, not text.

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const query_mod = @import("query.zig");
const smarts = @import("smarts.zig");
const substructure = @import("substructure.zig");
const hydrogens = @import("hydrogens.zig");
const sanitize_mod = @import("sanitize.zig");
const stereo = @import("stereo.zig");
const valence = @import("valence.zig");
const canon = @import("canon.zig");
const smiles_writer = @import("smiles_writer.zig");
const smiles_parser = @import("smiles_parser.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondOrder = mol_mod.BondOrder;
const Query = query_mod.Query;

/// Dimorphite-DL's table of ionizable groups (`site_substructures.smarts`
/// of version 2.1.0): a name, a SMARTS pattern, then one or more triples of
/// site atom (index into the pattern's atoms), pKa mean and standard
/// deviation. A `*` before the name marks a group whose acidic form is
/// neutral (amides, aromatic N-H, ...): its site atom is a nitrogen that is
/// neutral when protonated and negative when deprotonated, where other
/// nitrogen sites are positive and neutral.
pub const site_table = @embedFile("protonation_data/site_substructures.smarts");

pub const State = enum {
    unknown,
    deprotonated,
    protonated,
    both,

    /// The charges a site takes in this state: -1 for deprotonated, 0 for
    /// protonated (`ProtonationState.get_charges`).
    pub fn charges(self: State) []const i8 {
        return switch (self) {
            .deprotonated => &.{-1},
            .protonated => &.{0},
            .both => &.{ -1, 0 },
            .unknown => &.{},
        };
    }
};

pub const PKa = struct {
    /// Index of the site atom among the pattern's atoms.
    site: u8,
    mean: f64,
    stdev: f64,

    /// `PKaDatum.get_state`.
    pub fn state(self: PKa, min_ph: f64, max_ph: f64, precision: f64) State {
        const pka_min = self.mean - precision * self.stdev;
        const pka_max = self.mean + precision * self.stdev;
        if (pka_min <= max_ph and min_ph <= pka_max) return .both;
        if (self.mean > max_ph) return .protonated;
        if (self.mean < min_ph) return .deprotonated;
        return .unknown;
    }
};

/// One entry of `site_table`.
pub const Pattern = struct {
    /// Without the `*`.
    name: []const u8,
    smarts: []const u8,
    /// The `*` entries: the site nitrogen is neutral when protonated.
    neutral_acid: bool,
    pkas: []const PKa,
    query: Query,
};

pub const Options = struct {
    min_ph: f64 = 6.4,
    max_ph: f64 = 8.4,
    /// Width of a pKa range in standard deviations on either side of the
    /// mean.
    precision: f64 = 1.0,
    /// Most variants per molecule; when there are more, the most probable
    /// at the middle of the pH range are kept.
    max_variants: usize = 128,

    /// Dimorphite's limits: `min_ph <= max_ph`, precision 0 to 10,
    /// 1 to 10000 variants.
    pub fn valid(self: Options) bool {
        return self.min_ph <= self.max_ph and self.precision >= 0 and self.precision <= 10 and
            self.max_variants > 0 and self.max_variants <= 10000;
    }
};

pub const Error = error{ OutOfMemory, InvalidOptions };

/// An ionizable site found in a molecule.
pub const Site = struct {
    /// Index into `Model.patterns`.
    pattern: usize,
    /// Name of the pattern (borrowed from the model).
    name: []const u8,
    /// The atom that gains or loses the proton, as an index into the input
    /// molecule.
    atom: AtomIdx,
    mean: f64,
    stdev: f64,
    /// `mean` minus and plus `precision` standard deviations.
    pka_min: f64,
    pka_max: f64,
    state: State,
};

/// The protonation states of one molecule.
pub const Variants = struct {
    allocator: Allocator,
    /// Canonical SMILES, one per variant, in enumeration order: the order of
    /// the sites in the table, deprotonated before protonated.
    smiles: [][]u8,
    /// More than `max_variants` were possible and only the most probable
    /// were kept.
    truncated: bool = false,
    /// The neutralized molecule could not be sanitized; `smiles` holds the
    /// input as it was (Dimorphite's fallback).
    fallback: bool = false,

    pub fn deinit(self: *Variants) void {
        for (self.smiles) |s| self.allocator.free(s);
        self.allocator.free(self.smiles);
        self.* = undefined;
    }
};

/// Pattern applications more than this many times the atom count mean a
/// neutralization rule keeps recreating its own reactant
/// (`NEUTRALIZE_PASSES_PER_ATOM`).
const neutralize_passes_per_atom = 10;

/// Most pKa values one pattern may assign in a molecule; further matches
/// are claimed but left as they are (`max_sites_per_molecule`).
const max_sites_per_pattern = 50;

const AtomEdit = struct { atom: u8, charge: ?i8 = null, h: i8 = 0 };
const BondEdit = struct { a: u8, b: u8, order: BondOrder };
const Rule = struct {
    smarts: []const u8,
    atoms: []const AtomEdit,
    bonds: []const BondEdit = &.{},
};

/// Dimorphite's neutralization reactions (`neutralize.RXN_DATA`), in its
/// order. Dimorphite runs them as reaction SMARTS on the molecule with
/// explicit hydrogen atoms; here they run on hydrogen counts, so a
/// reactant `-[H]` is written `!H0` and a product hydrogen is an edit of
/// the count.
const rules = [_]Rule{
    // Charge-separated sulfones and sulfonates.
    .{ .smarts = "[#16+2]-[Ov1-1]", .atoms = &.{ .{ .atom = 0, .charge = 1 }, .{ .atom = 1, .charge = 0 } }, .bonds = &.{.{ .a = 0, .b = 1, .order = .double }} },
    // Charge-separated sulfoxides.
    .{ .smarts = "[#16+1]-[Ov1-1]", .atoms = &.{ .{ .atom = 0, .charge = 0 }, .{ .atom = 1, .charge = 0 } }, .bonds = &.{.{ .a = 0, .b = 1, .order = .double }} },
    // Charge-separated phosphine oxides and phosphates.
    .{ .smarts = "[#15+1]-[Ov1-1]", .atoms = &.{ .{ .atom = 0, .charge = 0 }, .{ .atom = 1, .charge = 0 } }, .bonds = &.{.{ .a = 0, .b = 1, .order = .double }} },
    // O- bonded to one atom gains a hydrogen, except the O- of an N-oxide or
    // nitrone, and the second O- of nitrate.
    .{ .smarts = "[Ov1-1;!$([O-]-[#7+;!$([#7+]=O)]);!$([O-]-[#7+](=O)-[#8;!H0])]", .atoms = &.{.{ .atom = 0, .charge = 0, .h = 1 }} },
    // S- bonded to one atom gains a hydrogen.
    .{ .smarts = "[Sv1-1]", .atoms = &.{.{ .atom = 0, .charge = 0, .h = 1 }} },
    // N+ with a hydrogen loses it.
    .{ .smarts = "[#7v4+1;!H0]", .atoms = &.{.{ .atom = 0, .charge = 0, .h = -1 }} },
    // O- bonded to two atoms.
    .{ .smarts = "[Ov2-]", .atoms = &.{.{ .atom = 0, .charge = 0 }} },
    // N+ bonded to three atoms.
    .{ .smarts = "[#7v3+1]", .atoms = &.{.{ .atom = 0, .charge = 0 }} },
    // N- bonded to two atoms gains a hydrogen, except the end of a diazo
    // group.
    .{ .smarts = "[#7v2-1;!$([#7-]=[#7+]=[#6])]", .atoms = &.{.{ .atom = 0, .charge = 0, .h = 1 }} },
    // R-NH-N#N is redrawn as R-N=[N+]=N-H.
    .{
        .smarts = "[N;!H0]-[N]#[N]",
        .atoms = &.{ .{ .atom = 0, .h = -1 }, .{ .atom = 1, .charge = 1 }, .{ .atom = 2, .h = 1 } },
        .bonds = &.{ .{ .a = 0, .b = 1, .order = .double }, .{ .a = 1, .b = 2, .order = .double } },
    },
    // Amidinium or guanidinium with the charge on a substituted N: the
    // charge moves to an N-H, which the N+ rule then deprotonates.
    .{
        .smarts = "[#7+1;H0;!$([#7+]~[O-])]=[#6]-[#7+0;!H0]",
        .atoms = &.{ .{ .atom = 0, .charge = 0 }, .{ .atom = 2, .charge = 1 } },
        .bonds = &.{ .{ .a = 0, .b = 1, .order = .single }, .{ .a = 1, .b = 2, .order = .double } },
    },
    // The same for imidazolium-type rings.
    .{ .smarts = "[n+1;H0;!$([n+]~[O-])]:[c]:[n+0;!H0]", .atoms = &.{ .{ .atom = 0, .charge = 0 }, .{ .atom = 2, .charge = 1 } } },
    // And for pyrazolium-type rings.
    .{ .smarts = "[n+1;H0;!$([n+]~[O-])]:[n+0;!H0]", .atoms = &.{ .{ .atom = 0, .charge = 0 }, .{ .atom = 1, .charge = 1 } } },
};

/// The compiled site table and neutralization rules. Create one and use it
/// for any number of molecules; it is not changed by use.
pub const Model = struct {
    allocator: Allocator,
    patterns: []Pattern,
    rule_queries: [rules.len]Query,

    pub fn init(allocator: Allocator) Allocator.Error!Model {
        var list: std.ArrayList(Pattern) = .empty;
        errdefer {
            for (list.items) |*p| {
                p.query.deinit();
                allocator.free(p.pkas);
            }
            list.deinit(allocator);
        }
        var lines = std.mem.splitScalar(u8, site_table, '\n');
        while (lines.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \t\r");
            if (line.len == 0 or line[0] == '#') continue;
            var fields = std.mem.tokenizeAny(u8, line, " \t");
            var name = fields.next().?;
            const pattern_text = fields.next().?;
            var pkas: std.ArrayList(PKa) = .empty;
            errdefer pkas.deinit(allocator);
            while (fields.next()) |site_text| {
                const mean_text = fields.next().?;
                const stdev_text = fields.next().?;
                try pkas.append(allocator, .{
                    .site = std.fmt.parseInt(u8, site_text, 10) catch unreachable,
                    .mean = std.fmt.parseFloat(f64, mean_text) catch unreachable,
                    .stdev = std.fmt.parseFloat(f64, stdev_text) catch unreachable,
                });
            }
            const neutral_acid = name[0] == '*';
            if (neutral_acid) name = name[1..];
            var q = smarts.parse(allocator, pattern_text, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            };
            errdefer q.deinit();
            const owned = try pkas.toOwnedSlice(allocator);
            errdefer allocator.free(owned);
            try list.append(allocator, .{
                .name = name,
                .smarts = pattern_text,
                .neutral_acid = neutral_acid,
                .pkas = owned,
                .query = q,
            });
        }

        var self: Model = .{ .allocator = allocator, .patterns = undefined, .rule_queries = undefined };
        var done: usize = 0;
        errdefer for (self.rule_queries[0..done]) |*q| q.deinit();
        inline for (rules, 0..) |r, i| {
            self.rule_queries[i] = smarts.parse(allocator, r.smarts, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            };
            done = i + 1;
        }
        self.patterns = try list.toOwnedSlice(allocator);
        return self;
    }

    pub fn deinit(self: *Model) void {
        for (self.patterns) |*p| {
            p.query.deinit();
            self.allocator.free(p.pkas);
        }
        self.allocator.free(self.patterns);
        for (&self.rule_queries) |*q| q.deinit();
        self.* = undefined;
    }

    /// The protonation states of the sanitized molecule `mol` at the pH
    /// range of `options`, as canonical SMILES owned by `allocator`.
    /// A molecule without sites gives its neutralized form.
    pub fn enumerate(self: *const Model, allocator: Allocator, mol: *const Mol, options: Options) Error!Variants {
        if (!options.valid()) return error.InvalidOptions;
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const scratch = arena.allocator();

        var out: std.ArrayList([]u8) = .empty;
        errdefer {
            for (out.items) |s| allocator.free(s);
            out.deinit(allocator);
        }
        var result: Variants = .{ .allocator = allocator, .smiles = &.{} };

        var prepared = (try self.prepare(scratch, mol)) orelse {
            // Dimorphite returns the input unchanged.
            var copy = try mol.clone(scratch);
            try out.ensureUnusedCapacity(allocator, 1);
            out.appendAssumeCapacity(try smiles_writer.write(allocator, &copy, .{}));
            result.smiles = try out.toOwnedSlice(allocator);
            result.fallback = true;
            return result;
        };
        const found = try self.detect(scratch, &prepared.mol);
        if (found.len == 0) {
            try out.ensureUnusedCapacity(allocator, 1);
            out.appendAssumeCapacity(try allocator.dupe(u8, prepared.smiles));
            result.smiles = try out.toOwnedSlice(allocator);
            return result;
        }

        var generations: [2]std.heap.ArenaAllocator = .{ .init(allocator), .init(allocator) };
        defer for (&generations) |*g| g.deinit();
        const variants = try generateVariants(scratch, &generations, self, &prepared, found, options, &result.truncated);
        // Room first, so that a copy is never made without a place to go.
        try out.ensureUnusedCapacity(allocator, variants.len);
        for (variants) |v| out.appendAssumeCapacity(try allocator.dupe(u8, v.smiles));
        result.smiles = try out.toOwnedSlice(allocator);
        return result;
    }

    /// The ionizable sites of the sanitized molecule `mol`, in the order
    /// they are applied, with their states at the pH range of `options`.
    /// A pattern with two pKa values (phosphates) gives two sites. The
    /// caller owns the slice; names are borrowed from the model.
    pub fn findSites(self: *const Model, allocator: Allocator, mol: *const Mol, options: Options) Error![]Site {
        if (!options.valid()) return error.InvalidOptions;
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const scratch = arena.allocator();

        var sites: std.ArrayList(Site) = .empty;
        errdefer sites.deinit(allocator);
        var prepared = (try self.prepare(scratch, mol)) orelse return sites.toOwnedSlice(allocator);
        const found = try self.detect(scratch, &prepared.mol);
        for (found) |f| {
            const p = self.patterns[f.pattern];
            for (p.pkas) |pka| {
                const width = options.precision * pka.stdev;
                try sites.append(allocator, .{
                    .pattern = f.pattern,
                    .name = p.name,
                    .atom = prepared.origin[f.match[pka.site]],
                    .mean = pka.mean,
                    .stdev = pka.stdev,
                    .pka_min = pka.mean - width,
                    .pka_max = pka.mean + width,
                    .state = pka.state(options.min_ph, options.max_ph, options.precision),
                });
            }
        }
        return sites.toOwnedSlice(allocator);
    }

    /// `MoleculeRecord.prepare_for_protonation`: neutralized, written as
    /// canonical SMILES and read back. Null when the neutralized molecule
    /// cannot be sanitized.
    fn prepare(self: *const Model, scratch: Allocator, mol: *const Mol) Allocator.Error!?Prepared {
        var m = try mol.clone(scratch);
        const origin = try scratch.alloc(AtomIdx, m.numAtoms());
        for (origin, 0..) |*o, i| o.* = @intCast(i);
        clearExchangeableHIsotopes(&m);
        _ = try hydrogens.removeHsTracked(&m, origin);

        if (!try self.neutralize(scratch, &m)) return null;
        reperceive(scratch, &m, origin) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
        const written = try smiles_writer.writeWithOrder(scratch, &m, .{});
        var parsed = parseBack(scratch, written.smiles) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
        // A hydrogen kept as an atom is not written in order; such atoms
        // do not occur after `removeHs`.
        if (parsed.numAtoms() != written.atom_order.len) {
            parsed.deinit();
            return null;
        }
        const prepared_origin = try scratch.alloc(AtomIdx, parsed.numAtoms());
        for (written.atom_order, prepared_origin) |a, *o| o.* = origin[a];
        return .{ .mol = parsed, .smiles = written.smiles, .origin = prepared_origin };
    }

    /// `ReactionRegistry.neutralize`: applies the first rule that matches,
    /// at one place, and starts again from the first rule, until none
    /// matches. Returns false when the rules do not converge.
    ///
    /// Deliberately not Dimorphite: where a rule matches at several places
    /// Dimorphite takes the first match in input atom order; here it is the
    /// match whose atoms come first by canonical rank, so the result does
    /// not depend on how the input was written.
    fn neutralize(self: *const Model, scratch: Allocator, m: *Mol) Allocator.Error!bool {
        if (m.numAtoms() == 0) return true;
        var charged = false;
        for (m.atoms.items) |a| charged = charged or a.formal_charge != 0;
        if (!charged) return true;

        valence.update(m, false, null) catch {};
        const ranks = try canon.rankAtoms(scratch, m, try m.ringInfo(), .{});
        // Every hydrogen becomes a count, so that adding and removing one is
        // arithmetic on `explicit_hs`.
        for (m.atoms.items) |*a| {
            a.explicit_hs = a.totalHs();
            a.no_implicit = true;
        }
        valence.update(m, false, null) catch {};

        const max_passes = neutralize_passes_per_atom * @as(usize, m.numAtoms());
        var passes: usize = 0;
        var changed = true;
        while (changed) {
            changed = false;
            var target = try substructure.Target.initWithoutRings(scratch, m);
            for (&self.rule_queries, rules) |*q, rule| {
                var matches = try target.allMatches(scratch, q, .{ .uniquify = false, .max_matches = std.math.maxInt(usize) });
                if (matches.len() == 0) continue;
                passes += 1;
                if (passes > max_passes) return false;
                var best = matches.get(0);
                for (1..matches.len()) |k| {
                    const cand = matches.get(k);
                    if (rankOrder(ranks, cand, best) == .lt) best = cand;
                }
                applyRule(m, rule, best);
                valence.update(m, false, null) catch {};
                changed = true;
                break;
            }
        }
        return true;
    }

    /// `ProtonationSiteDetector._detect_all_sites_in_molecule`: the matches
    /// that become sites, in order. Match atoms index the molecule with
    /// explicit hydrogens, whose first atoms are those of `mol`.
    fn detect(self: *const Model, scratch: Allocator, mol: *const Mol) Allocator.Error![]Found {
        var m = try mol.clone(scratch);
        try hydrogens.addHs(&m);
        var target = try substructure.Target.init(scratch, &m);
        const n = m.numAtoms();
        const protected = try scratch.alloc(bool, n);
        @memset(protected, false);

        var found: std.ArrayList(Found) = .empty;
        for (self.patterns, 0..) |*p, pi| {
            const matches = try sortedMatches(scratch, &target, &p.query);
            var unprotected: std.ArrayList([]const AtomIdx) = .empty;
            for (matches) |match| {
                if (allFree(protected, match)) try unprotected.append(scratch, match);
            }
            if (unprotected.items.len == 0) continue;

            var used: std.ArrayList([]const AtomIdx) = .empty;
            var n_sites: usize = 0;
            for (unprotected.items) |match| {
                // Checked again per match, so that two matches of one
                // pattern cannot claim the same site.
                if (!allFree(protected, match)) continue;
                n_sites += p.pkas.len;
                if (n_sites > max_sites_per_pattern) {
                    // The groups not reached are still claimed, so that a
                    // less specific pattern does not take them.
                    for (unprotected.items) |rest| protectSite(&m, protected, p, rest);
                    used.clearRetainingCapacity();
                    try used.appendSlice(scratch, unprotected.items);
                    break;
                }
                try found.append(scratch, .{ .pattern = pi, .match = match });
                protectSite(&m, protected, p, match);
                try used.append(scratch, match);
            }
            // Deliberately not Dimorphite: a match left out because another
            // match of this pattern claimed its site atoms first gives its
            // context too. Dimorphite claims only the context of the match
            // that came first, so which of the two outer nitrogens of
            // N-C(=N)-N stays free for later patterns depends on atom order.
            const used_end = used.items.len;
            for (unprotected.items) |match| {
                const is_used = for (used.items[0..used_end]) |u| {
                    if (u.ptr == match.ptr) break true;
                } else false;
                if (is_used) continue;
                const same_site = for (p.pkas) |pka| {
                    if (!claimedBy(p, used.items[0..used_end], match[pka.site])) break false;
                } else true;
                if (same_site) try used.append(scratch, match);
            }
            // Context is claimed once the whole pattern is done: one
            // bridging oxygen serves both phosphates of a pyrophosphate.
            for (used.items) |match| {
                for (match, 0..) |a, k| {
                    if (isSiteIndex(p, k)) continue;
                    if (m.atoms.items[a].atomic_num == 6) continue;
                    protected[a] = true;
                }
            }
        }
        return found.toOwnedSlice(scratch);
    }
};

const Prepared = struct {
    /// Neutral and sanitized, atoms in canonical order.
    mol: Mol,
    /// Its canonical SMILES.
    smiles: []const u8,
    /// Index in the input molecule of each atom.
    origin: []AtomIdx,
};

const Found = struct {
    pattern: usize,
    match: []const AtomIdx,
};

/// The tail of every reader's pipeline, keeping `origin` in step.
fn reperceive(allocator: Allocator, m: *Mol, origin: []AtomIdx) sanitize_mod.SanitizeError!void {
    _ = try hydrogens.removeHsTracked(m, origin);
    try sanitize_mod.sanitize(allocator, m, null);
    try stereo.cleanup(allocator, m);
    _ = try hydrogens.removeHsTracked(m, origin);
}

/// Reads zchem's own SMILES output back (`parseSmiles` without the
/// extension block).
fn parseBack(allocator: Allocator, text: []const u8) (smiles_parser.ParseError || sanitize_mod.SanitizeError)!Mol {
    var m = try smiles_parser.parseRaw(allocator, text, null);
    errdefer m.deinit();
    stereo.assignBondStereoFromDirections(&m);
    try hydrogens.removeHs(&m);
    try sanitize_mod.sanitize(allocator, &m, null);
    try stereo.cleanup(allocator, &m);
    try hydrogens.removeHs(&m);
    return m;
}

/// `clear_exchangeable_h_isotopes`: an isotope label on a hydrogen bonded
/// to O, N or S is dropped, so the hydrogen becomes a count that
/// deprotonation can remove.
fn clearExchangeableHIsotopes(m: *Mol) void {
    for (m.atoms.items, 0..) |*a, i| {
        if (a.atomic_num != 1 or a.isotope == 0) continue;
        const bonds = m.bondsOf(@intCast(i));
        if (bonds.len != 1) continue;
        switch (m.atoms.items[m.neighbor(@intCast(i), bonds[0])].atomic_num) {
            7, 8, 16 => a.isotope = 0,
            else => {},
        }
    }
}

/// Lexicographic order of two matches by the canonical ranks of their
/// atoms, taken in pattern order.
fn rankOrder(ranks: []const u32, a: []const AtomIdx, b: []const AtomIdx) std.math.Order {
    for (a, b) |x, y| {
        const o = std.math.order(ranks[x], ranks[y]);
        if (o != .eq) return o;
    }
    return .eq;
}

fn applyRule(m: *Mol, rule: Rule, match: []const AtomIdx) void {
    for (rule.atoms) |e| {
        const a = &m.atoms.items[match[e.atom]];
        if (e.charge) |c| a.formal_charge = c;
        const h = @as(i16, a.explicit_hs) + e.h;
        a.explicit_hs = @intCast(@max(h, 0));
    }
    for (rule.bonds) |e| {
        const bi = m.bondBetween(match[e.a], match[e.b]) orelse continue;
        const b = &m.bonds.items[bi];
        b.order = e.order;
        b.is_aromatic = false;
        b.dir = .none;
        b.stereo = .none;
    }
}

/// All matches of `q`, each set of atoms once, ordered lexicographically by
/// atom index in pattern order. On the canonically ordered molecule this
/// stands in for RDKit's enumeration order, which Dimorphite depends on.
fn sortedMatches(scratch: Allocator, target: *substructure.Target, q: *const Query) Allocator.Error![]const []const AtomIdx {
    var all = try target.allMatches(scratch, q, .{ .uniquify = false, .max_matches = std.math.maxInt(usize) });
    const rows = try scratch.alloc([]const AtomIdx, all.len());
    for (rows, 0..) |*r, i| r.* = all.get(i);
    std.mem.sort([]const AtomIdx, rows, {}, struct {
        fn lessThan(_: void, a: []const AtomIdx, b: []const AtomIdx) bool {
            return std.mem.order(AtomIdx, a, b) == .lt;
        }
    }.lessThan);
    // Uniquify by atom set, keeping the first.
    var out: std.ArrayList([]const AtomIdx) = .empty;
    var seen: std.ArrayList([]AtomIdx) = .empty;
    for (rows) |r| {
        const key = try scratch.dupe(AtomIdx, r);
        std.mem.sort(AtomIdx, key, {}, std.sort.asc(AtomIdx));
        var dup = false;
        for (seen.items) |s| {
            if (std.mem.eql(AtomIdx, s, key)) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        try seen.append(scratch, key);
        try out.append(scratch, r);
    }
    return out.items;
}

fn allFree(protected: []const bool, match: []const AtomIdx) bool {
    for (match) |a| {
        if (protected[a]) return false;
    }
    return true;
}

/// Whether `atom` is a site atom of one of `matches` of `p`.
fn claimedBy(p: *const Pattern, matches: []const []const AtomIdx, atom: AtomIdx) bool {
    for (matches) |m| {
        for (p.pkas) |pka| {
            if (m[pka.site] == atom) return true;
        }
    }
    return false;
}

fn isSiteIndex(p: *const Pattern, k: usize) bool {
    for (p.pkas) |pka| {
        if (pka.site == k) return true;
    }
    return false;
}

/// `_protect_site_atoms`: the site atoms and their hydrogens.
fn protectSite(m: *const Mol, protected: []bool, p: *const Pattern, match: []const AtomIdx) void {
    for (p.pkas) |pka| {
        const a = match[pka.site];
        protected[a] = true;
        for (m.bondsOf(a)) |bi| {
            const nb = m.neighbor(a, bi);
            if (m.atoms.items[nb].atomic_num == 1) protected[nb] = true;
        }
    }
}

// ---------------------------------------------------------------------------
// Variants

const Variant = struct {
    /// Edited but not sanitized again, as in Dimorphite: later sites see the
    /// aromaticity perceived before any edit.
    mol: Mol,
    /// Canonical SMILES of its sanitized form.
    smiles: []const u8,
    /// log10 probability at the middle of the pH range.
    score: f64,
};

/// `log10(1 + 10^x)` without overflow (`log10_one_plus_pow10`).
fn log10OnePlusPow10(x: f64) f64 {
    return @max(x, 0.0) + libm.log10(1.0 + libm.pow(10.0, -@abs(x)));
}

/// `charge_log_probabilities`: Henderson-Hasselbalch fractions of the
/// charges of a state, in `State.charges` order.
fn chargeLogProbabilities(state: State, pka: f64, ph: f64, out: *[2]f64) []const f64 {
    const charges = state.charges();
    if (charges.len == 1) {
        out[0] = 0;
        return out[0..1];
    }
    for (charges, 0..) |c, i| {
        out[i] = if (c == 0) -log10OnePlusPow10(ph - pka) else -log10OnePlusPow10(pka - ph);
    }
    return out[0..charges.len];
}

/// One distinct (atom, state) of a site, with the first pKa that gave it
/// (`get_unique_states`).
const SiteState = struct { atom: AtomIdx, state: State, mean: f64 };

fn uniqueStates(scratch: Allocator, p: *const Pattern, match: []const AtomIdx, options: Options) Allocator.Error![]SiteState {
    var list: std.ArrayList(SiteState) = .empty;
    outer: for (p.pkas) |pka| {
        const s: SiteState = .{
            .atom = match[pka.site],
            .state = pka.state(options.min_ph, options.max_ph, options.precision),
            .mean = pka.mean,
        };
        for (list.items) |e| {
            if (e.atom == s.atom and e.state == s.state) continue :outer;
        }
        try list.append(scratch, s);
    }
    return list.items;
}

/// `site_log_probabilities`: the score of every variant `protonateSite`
/// makes from one parent, in its order (parent-major).
fn siteScores(scratch: Allocator, states: []const SiteState, ph: f64) Allocator.Error![]f64 {
    var scores: std.ArrayList(f64) = .empty;
    try scores.append(scratch, 0);
    for (states) |s| {
        var buf: [2]f64 = undefined;
        const cs = chargeLogProbabilities(s.state, s.mean, ph, &buf);
        var next: std.ArrayList(f64) = .empty;
        for (scores.items) |parent| {
            for (cs) |c| try next.append(scratch, parent + c);
        }
        scores = next;
    }
    return scores.items;
}

/// `Protonate._generate_protonated_variants`.
/// Each site's variants are built in one of `generations` while the
/// previous site's are in the other, which is then reset for the next site:
/// only two generations are in memory at a time. The result is in one of
/// them (or in `scratch`).
fn generateVariants(
    scratch: Allocator,
    generations: *[2]std.heap.ArenaAllocator,
    model: *const Model,
    prepared: *const Prepared,
    found: []const Found,
    options: Options,
    truncated: *bool,
) Allocator.Error![]Variant {
    const ph_mid = (options.min_ph + options.max_ph) / 2.0;
    var variants: std.ArrayList(Variant) = .empty;
    try variants.append(scratch, .{ .mol = try prepared.mol.clone(scratch), .smiles = prepared.smiles, .score = 0 });

    // The sanitized copy each child is written from, dropped after its text.
    var check_arena = std.heap.ArenaAllocator.init(scratch);
    defer check_arena.deinit();
    var gen: usize = 0;
    for (found) |f| {
        _ = generations[gen].reset(.retain_capacity);
        const arena = generations[gen].allocator();
        gen ^= 1;
        const p = &model.patterns[f.pattern];
        const states = try uniqueStates(arena, p, f.match, options);
        const scores = try siteScores(arena, states, ph_mid);
        var next: std.ArrayList(Variant) = .empty;
        for (variants.items) |*parent| {
            const children = try protonateSite(arena, &check_arena, parent, p, states);
            // Something failed: keep the variants from before this site.
            if (children.len == 0 or children.len != scores.len) return variants.items;
            for (children, scores) |*c, s| {
                // A child that is its parent, or keeps its text, would point
                // into the generation reset next.
                if (c.smiles.ptr == parent.smiles.ptr) c.smiles = try arena.dupe(u8, c.smiles);
                if (c.mol.atoms.items.ptr == parent.mol.atoms.items.ptr) c.mol = try c.mol.clone(arena);
                c.score = parent.score + s;
                try next.append(arena, c.*);
            }
        }
        variants = try mergeDuplicates(arena, next.items);
        if (variants.items.len > options.max_variants) {
            variants = try keepMostProbable(arena, variants.items, options.max_variants);
            truncated.* = true;
        }
    }
    return variants.items;
}

/// `protonate_site` for one parent molecule.
fn protonateSite(scratch: Allocator, check_arena: *std.heap.ArenaAllocator, parent: *const Variant, p: *const Pattern, states: []const SiteState) Allocator.Error![]Variant {
    var current: std.ArrayList(Variant) = .empty;
    try current.append(scratch, parent.*);
    for (states) |s| {
        const charges = s.state.charges();
        if (charges.len == 0) return &.{};
        var next: std.ArrayList(Variant) = .empty;
        // A single state applies to each molecule; both states branch,
        // each molecule followed by its copies for each charge.
        for (current.items) |*v| {
            for (charges) |c| try next.append(scratch, try applyCharge(scratch, check_arena, v, s.atom, c, p.neutral_acid));
        }
        current = next;
    }
    return current.items;
}

/// `set_protonation_charge` and `_apply_charge_to_molecule` for one
/// molecule and one charge. A state that has no valid structure when only
/// this atom is edited leaves the molecule as it was.
fn applyCharge(scratch: Allocator, check_arena: *std.heap.ArenaAllocator, v: *const Variant, idx: AtomIdx, charge: i8, neutral_acid: bool) Allocator.Error!Variant {
    var m = try v.mol.clone(scratch);
    const atom = &m.atoms.items[idx];
    // Sum of bond orders with aromatic bonds as 1.5, in half bonds.
    var twice: u32 = 0;
    for (m.bondsOf(idx)) |bi| {
        const b = m.bonds.items[bi];
        twice += if (b.is_aromatic or b.order == .aromatic) 3 else switch (b.order) {
            .dative => 2,
            else => b.order.valenceTwice(),
        };
    }
    // `int(bond_order_total)`.
    const total: i32 = @intCast(twice / 2);

    if (atom.atomic_num == 7) {
        const n_charge: i8 = if (neutral_acid) charge else charge + 1;
        setNitrogen(&m, idx, n_charge, twice, total);
    } else {
        atom.formal_charge = charge;
        // Oxygen and sulfur with a single bond: one hydrogen when
        // protonated, none when deprotonated.
        if ((atom.atomic_num == 8 or atom.atomic_num == 16) and twice == 2) {
            if (charge == 0) atom.explicit_hs = 1 else if (charge == -1) atom.explicit_hs = 0;
        }
    }
    // A deprotonated aromatic N-H keeps its hydrogen in the table above.
    if (atom.atomic_num == 7 and atom.is_aromatic and atom.formal_charge == -1 and atom.explicit_hs > 0) {
        atom.explicit_hs = 0;
    }
    valence.update(&m, false, null) catch {};

    _ = check_arena.reset(.retain_capacity);
    const tmp = check_arena.allocator();
    var check = try m.clone(tmp);
    const origin = try tmp.alloc(AtomIdx, check.numAtoms());
    for (origin, 0..) |*o, i| o.* = @intCast(i);
    reperceive(tmp, &check, origin) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return .{ .mol = try v.mol.clone(scratch), .smiles = v.smiles, .score = v.score },
    };
    return .{ .mol = m, .smiles = try scratch.dupe(u8, try smiles_writer.write(tmp, &check, .{})), .score = v.score };
}

/// `_set_nitrogen_properties`.
fn setNitrogen(m: *Mol, idx: AtomIdx, charge: i8, twice: u32, total: i32) void {
    const atom = &m.atoms.items[idx];
    // Aromatic nitrogens with three bonds, as in NADP.
    if (charge == 1 and twice == 8 and atom.is_aromatic and m.degree(idx) == 3) return;
    atom.formal_charge = charge;
    const h: ?u8 = switch (charge) {
        1 => switch (total) {
            1 => 3,
            2 => 2,
            3 => 1,
            else => null,
        },
        0 => switch (total) {
            1 => 2,
            2 => 1,
            else => null,
        },
        -1 => switch (total) {
            1 => 1,
            2 => 0,
            else => null,
        },
        else => null,
    };
    if (h) |count| atom.explicit_hs = count;
}

/// `_merge_duplicate_variants`: one variant per SMILES, in first-seen
/// order; the probabilities of merged variants add.
fn mergeDuplicates(scratch: Allocator, variants: []const Variant) Allocator.Error!std.ArrayList(Variant) {
    var position: std.StringHashMapUnmanaged(usize) = .empty;
    var merged: std.ArrayList(Variant) = .empty;
    for (variants) |v| {
        const entry = try position.getOrPut(scratch, v.smiles);
        if (entry.found_existing) {
            const kept = &merged.items[entry.value_ptr.*];
            kept.score += log10OnePlusPow10(v.score - kept.score);
        } else {
            entry.value_ptr.* = merged.items.len;
            try merged.append(scratch, v);
        }
    }
    return merged;
}

/// `_keep_most_probable_variants`: the `max` best, in their original order;
/// ties keep the earlier variant.
fn keepMostProbable(scratch: Allocator, variants: []const Variant, max: usize) Allocator.Error!std.ArrayList(Variant) {
    const order = try scratch.alloc(usize, variants.len);
    for (order, 0..) |*o, i| o.* = i;
    std.sort.insertion(usize, order, variants, struct {
        fn lessThan(vs: []const Variant, a: usize, b: usize) bool {
            return vs[a].score > vs[b].score;
        }
    }.lessThan);
    const keep = order[0..max];
    std.mem.sort(usize, keep, {}, std.sort.asc(usize));
    var out: std.ArrayList(Variant) = .empty;
    for (keep) |i| try out.append(scratch, variants[i]);
    return out;
}

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;
const zchem = @import("root.zig");

fn expectVariants(model: *const Model, smiles: []const u8, options: Options, expected: []const []const u8) !void {
    var m = try zchem.parseSmiles(testing.allocator, smiles, .{});
    defer m.deinit();
    var v = try model.enumerate(testing.allocator, &m, options);
    defer v.deinit();
    // Compare as sets.
    const got = try testing.allocator.alloc([]const u8, v.smiles.len);
    defer testing.allocator.free(got);
    for (got, v.smiles) |*g, s| g.* = s;
    const want = try testing.allocator.alloc([]const u8, expected.len);
    defer testing.allocator.free(want);
    for (want, expected) |*w, e| {
        var em = try zchem.parseSmiles(testing.allocator, e, .{});
        defer em.deinit();
        w.* = try zchem.writeSmiles(testing.allocator, &em, .{});
    }
    defer for (want) |w| testing.allocator.free(w);
    const lt = struct {
        fn f(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.f;
    std.mem.sort([]const u8, got, {}, lt);
    std.mem.sort([]const u8, want, {}, lt);
    testing.expectEqual(want.len, got.len) catch |err| {
        for (got) |g| std.debug.print("got {s}\n", .{g});
        return err;
    };
    for (want, got) |w, g| try testing.expectEqualStrings(w, g);
}

fn enumerateOnce(allocator: Allocator, model: *const Model, mol: *const Mol) !void {
    var v = try model.enumerate(allocator, mol, .{});
    v.deinit();
}

test "enumeration frees everything when an allocation fails" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    var m = try zchem.parseSmiles(testing.allocator, "[NH3+]CC(=O)[O-]", .{});
    defer m.deinit();
    try testing.checkAllAllocationFailures(testing.allocator, enumerateOnce, .{ &model, &m });
}

test "the table compiles" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    try testing.expect(model.patterns.len > 60);
    try testing.expectEqualStrings("Hydrazoic_acid", model.patterns[0].name);
    try testing.expect(model.patterns[0].neutral_acid);
    try testing.expectEqual(@as(usize, 2), model.patterns[0].pkas.len);
}

test "acids and amines at physiological pH" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    try expectVariants(&model, "CC(=O)O", .{}, &.{"CC(=O)[O-]"});
    try expectVariants(&model, "CCN", .{}, &.{"CC[NH3+]"});
    // The amine next to a carbonyl is no ordinary alkylamine (pKa 8.2 +-
    // 2.5): both states.
    try expectVariants(&model, "NCC(=O)O", .{}, &.{ "[NH3+]CC(=O)[O-]", "NCC(=O)[O-]" });
    try expectVariants(&model, "NCCCCC(=O)O", .{}, &.{"[NH3+]CCCCC(=O)[O-]"});
    // Already charged input is neutralized first.
    try expectVariants(&model, "[NH3+]CC(=O)[O-]", .{ .min_ph = 2, .max_ph = 4 }, &.{ "[NH3+]CC(=O)[O-]", "[NH3+]CC(=O)O" });
    // No site: the neutral form.
    try expectVariants(&model, "c1ccccc1", .{}, &.{"c1ccccc1"});
}

test "Dimorphite's neutralization" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    // Charge-separated sulfoxide: S=O, no site.
    try expectVariants(&model, "C[S+](C)[O-]", .{}, &.{"CS(C)=O"});
    // Imidazolium with the charge on the methylated nitrogen.
    try expectVariants(&model, "C[n+]1cc[nH]c1", .{}, &.{ "Cn1ccnc1", "Cn1cc[nH+]c1" });
    // Amidinium: the charge moves to the N-H before it is removed.
    try expectVariants(&model, "CC(=[N+](C)C)N", .{}, &.{"CC(=[NH2+])N(C)C"});
    // Nitro: protonated, then always deprotonated again.
    try expectVariants(&model, "C[N+](=O)[O-]", .{}, &.{"C[N+](=O)[O-]"});
    try expectVariants(&model, "OS(=O)(=O)c1ccccc1", .{}, &.{"O=S(=O)([O-])c1ccccc1"});
}

test "aromatic nitrogens and phosphates" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    // Pyridine, pKa 4.35 +- 2.07: both states at pH 2 to 4.
    try expectVariants(&model, "c1ccncc1", .{ .min_ph = 2, .max_ph = 4 }, &.{ "c1cc[nH+]cc1", "c1ccncc1" });
    // Phosphate monoester: two sites, the second (pKa 6.5) in both states.
    try expectVariants(&model, "OP(=O)(O)OC", .{}, &.{ "COP(=O)([O-])[O-]", "COP(=O)([O-])O" });
}

test "sites and their pKa ranges" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    var m = try zchem.parseSmiles(testing.allocator, "OC(=O)CCN", .{});
    defer m.deinit();
    const sites = try model.findSites(testing.allocator, &m, .{});
    defer testing.allocator.free(sites);
    try testing.expectEqual(@as(usize, 2), sites.len);
    try testing.expectEqualStrings("Carboxyl", sites[0].name);
    try testing.expectEqual(@as(AtomIdx, 0), sites[0].atom);
    try testing.expectEqual(State.deprotonated, sites[0].state);
    try testing.expectEqual(@as(AtomIdx, 5), sites[1].atom);
    try testing.expectEqualStrings("Amines_primary_secondary_tertiary", sites[1].name);
    try testing.expectEqual(State.both, sites[1].state);
    try testing.expect(sites[1].pka_min < sites[1].mean and sites[1].mean < sites[1].pka_max);
}

test "variants do not depend on atom order" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    const forms = [_][]const u8{ "NC(=[NH2+])c1ccc(cc1)C(=O)[O-]", "[O-]C(=O)c1ccc(C(N)=[NH2+])cc1", "c1cc(C(=O)[O-])ccc1C(=[NH2+])N" };
    var first: ?[]const []u8 = null;
    var keep: [forms.len]Variants = undefined;
    for (forms, 0..) |f, i| {
        var m = try zchem.parseSmiles(testing.allocator, f, .{});
        defer m.deinit();
        keep[i] = try model.enumerate(testing.allocator, &m, .{ .min_ph = 2, .max_ph = 12 });
        if (first) |fs| {
            try testing.expectEqual(fs.len, keep[i].smiles.len);
            for (fs, keep[i].smiles) |a, b| try testing.expectEqualStrings(a, b);
        } else first = keep[i].smiles;
    }
    for (&keep) |*k| k.deinit();
}

test "the most probable variants are kept" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    var m = try zchem.parseSmiles(testing.allocator, "OC(=O)CCC(=O)O", .{});
    defer m.deinit();
    var all = try model.enumerate(testing.allocator, &m, .{ .min_ph = 2, .max_ph = 4 });
    defer all.deinit();
    // Both carboxyls in both states; the two singly charged forms are one.
    try testing.expectEqual(@as(usize, 3), all.smiles.len);
    try testing.expect(!all.truncated);
    var two = try model.enumerate(testing.allocator, &m, .{ .min_ph = 2, .max_ph = 4, .max_variants = 2 });
    defer two.deinit();
    try testing.expectEqual(@as(usize, 2), two.smiles.len);
    try testing.expect(two.truncated);
}

test "options are checked" {
    var model = try Model.init(testing.allocator);
    defer model.deinit();
    var m = try zchem.parseSmiles(testing.allocator, "CCO", .{});
    defer m.deinit();
    try testing.expectError(error.InvalidOptions, model.enumerate(testing.allocator, &m, .{ .min_ph = 9, .max_ph = 8 }));
    try testing.expectError(error.InvalidOptions, model.enumerate(testing.allocator, &m, .{ .max_variants = 0 }));
}
