//! Scaffold networks (Varin et al., J. Chem. Inf. Model. 2011, 51, 1528),
//! after RDKit's `Code/GraphMol/ScaffoldNetwork/ScaffoldNetwork.cpp`
//! (`rdScaffoldNetwork.CreateScaffoldNetwork`, `UpdateScaffoldNetwork`,
//! `ScaffoldNetworkParams`, `BRICSScaffoldParams`).
//!
//! A network is a graph whose nodes are molecules (canonical SMILES) and
//! whose edges say how one is made from another. For each input molecule:
//!
//! 1. The molecule is flattened: only its largest fragment is kept,
//!    isotopes, chirality and cis/trans marks are removed (each switchable)
//!    and, with `prune_before_fragmenting`, it is cut down to its Murcko
//!    scaffold. If that differs from the input, the input and the flattened
//!    molecule are nodes joined by an `initialize` edge.
//! 2. The flattened molecule is cut, one bond at a time, by the
//!    bond-breaking reactions (by default every single non-ring bond
//!    attached to a ring atom), then each fragment likewise, and so on.
//!    Every fragment is a node; the molecule it came from has a `fragment`
//!    edge to it. Fragments carry dummy atoms (`*`) where bonds were cut;
//!    `remove_attachment` edges lead to the fragment without them.
//! 3. Every node can also have a `generic` node (all atoms replaced by
//!    dummies) and from that a `generic_bond` node (all bonds single).
//!
//! `counts` holds how many times each node was met, `mol_counts` in how
//! many input molecules. `brics` gives the parameters that cut at BRICS
//! bonds and keep both fragments of every cut.
//!
//! Like RDKit, nodes are found by comparing SMILES text, so two routes to
//! the same molecule give one node. Every SMILES is canonical and written
//! after the valences were recomputed, as RDKit's `MolToSmiles` does.

const std = @import("std");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const reaction = @import("reaction.zig");
const scaffold = @import("scaffold.zig");
const standardize = @import("standardize.zig");
const sanitize_mod = @import("sanitize.zig");
const valence = @import("valence.zig");
const stereo = @import("stereo.zig");
const smiles_writer = @import("smiles_writer.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;

pub const EdgeType = enum(u8) {
    /// molecule -> fragment
    fragment = 1,
    /// molecule -> generic molecule (all atoms are dummies)
    generic = 2,
    /// generic molecule -> generic bond molecule (all bonds single)
    generic_bond = 3,
    /// fragment -> fragment without attachment points
    remove_attachment = 4,
    /// molecule -> flattened molecule
    initialize = 5,

    /// RDKit's names (`NetworkEdge.type`).
    pub fn name(self: EdgeType) []const u8 {
        return switch (self) {
            .fragment => "Fragment",
            .generic => "Generic",
            .generic_bond => "GenericBond",
            .remove_attachment => "RemoveAttachment",
            .initialize => "Initialize",
        };
    }
};

pub const Edge = struct {
    begin: usize,
    end: usize,
    type: EdgeType,
};

/// The single reaction RDKit's `ScaffoldNetworkParams` uses by default: a
/// single bond outside rings between a ring atom and any atom.
pub const default_bond_breaker = "[!#0;R:1]-!@[!#0:2]>>[*:1]-[#0].[#0]-[*:2]";

/// `BRICSDefinitions` of `ScaffoldNetwork.cpp`: BRICS bond-breaking
/// reactions in the form the network wants.
pub const brics_definitions = [_][]const u8{
    "[$([C;D3]([#0,#6,#7,#8])(=O)):1]-;!@[$([O;D2]-;!@[#0,#6,#1]):2]>>[1*]-[*:1].[3*]-[*:2]",
    "[$([C;D3]([#0,#6,#7,#8])(=O)):1]-;!@[$([N;!D1;!$(N=*);!$(N-[!#6;!#16;!#0;!#1]);!$([N;R]@[C;R]=O)]):2]>>[1*]-[*:1].[5*]-[*:2]",
    "[$([C;D3]([#0,#6,#7,#8])(=O)):1]-;!@[$([N;R;$(N(@C(=O))@[C,N,O,S])]):2]>>[1*]-[*:1].[10*]-[*:2]",
    "[$([O;D2]-;!@[#0,#6,#1]):1]-;!@[$([C;!D1;!$(C=*)]-;!@[#6]):2]>>[3*]-[*:1].[4*]-[*:2]",
    "[$([O;D2]-;!@[#0,#6,#1]):1]-;!@[$([C;$(C(-;@[C,N,O,S])-;@[N,O,S])]):2]>>[3*]-[*:1].[13*]-[*:2]",
    "[$([O;D2]-;!@[#0,#6,#1]):1]-;!@[$([c;$(c(:[c,n,o,s]):[n,o,s])]):2]>>[3*]-[*:1].[14*]-[*:2]",
    "[$([O;D2]-;!@[#0,#6,#1]):1]-;!@[$([C;$(C(-;@C)-;@C)]):2]>>[3*]-[*:1].[15*]-[*:2]",
    "[$([O;D2]-;!@[#0,#6,#1]):1]-;!@[$([c;$(c(:c):c)]):2]>>[3*]-[*:1].[16*]-[*:2]",
    "[$([C;!D1;!$(C=*)]-;!@[#6]):1]-;!@[$([N;!D1;!$(N=*);!$(N-[!#6;!#16;!#0;!#1]);!$([N;R]@[C;R]=O)]):2]>>[4*]-[*:1].[5*]-[*:2]",
    "[$([C;!D1;!$(C=*)]-;!@[#6]):1]-;!@[$([S;D2](-;!@[#0,#6])):2]>>[4*]-[*:1].[11*]-[*:2]",
    "[$([N;!D1;!$(N=*);!$(N-[!#6;!#16;!#0;!#1]);!$([N;R]@[C;R]=O)]):1]-;!@[$([S;D4]([#6,#0])(=O)(=O)):2]>>[5*]-[*:1].[12*]-[*:2]",
    "[$([N;!D1;!$(N=*);!$(N-[!#6;!#16;!#0;!#1]);!$([N;R]@[C;R]=O)]):1]-;!@[$([c;$(c(:[c,n,o,s]):[n,o,s])]):2]>>[5*]-[*:1].[14*]-[*:2]",
    "[$([N;!D1;!$(N=*);!$(N-[!#6;!#16;!#0;!#1]);!$([N;R]@[C;R]=O)]):1]-;!@[$([c;$(c(:c):c)]):2]>>[5*]-[*:1].[16*]-[*:2]",
    "[$([N;!D1;!$(N=*);!$(N-[!#6;!#16;!#0;!#1]);!$([N;R]@[C;R]=O)]):1]-;!@[$([C;$(C(-;@[C,N,O,S])-;@[N,O,S])]):2]>>[5*]-[*:1].[13*]-[*:2]",
    "[$([N;!D1;!$(N=*);!$(N-[!#6;!#16;!#0;!#1]);!$([N;R]@[C;R]=O)]):1]-;!@[$([C;$(C(-;@C)-;@C)]):2]>>[5*]-[*:1].[15*]-[*:2]",
    "[$([C;D3;!R](=O)-;!@[#0,#6,#7,#8]):1]-;!@[$([C;$(C(-;@[C,N,O,S])-;@[N,O,S])]):2]>>[6*]-[*:1].[13*]-[*:2]",
    "[$([C;D3;!R](=O)-;!@[#0,#6,#7,#8]):1]-;!@[$([c;$(c(:[c,n,o,s]):[n,o,s])]):2]>>[6*]-[*:1].[14*]-[*:2]",
    "[$([C;D3;!R](=O)-;!@[#0,#6,#7,#8]):1]-;!@[$([C;$(C(-;@C)-;@C)]):2]>>[6*]-[*:1].[15*]-[*:2]",
    "[$([C;D3;!R](=O)-;!@[#0,#6,#7,#8]):1]-;!@[$([c;$(c(:c):c)]):2]>>[6*]-[*:1].[16*]-[*:2]",
    "[$([C;D2,D3]-[#6]):1]=;!@[$([C;D2,D3]-[#6]):2]>>[7*]-[*:1].[7*]-[*:2]",
    "[$([C;!R;!D1;!$(C!-*)]):1]-;!@[$([n;+0;$(n(:[c,n,o,s]):[c,n,o,s])]):2]>>[8*]-[*:1].[9*]-[*:2]",
    "[$([C;!R;!D1;!$(C!-*)]):1]-;!@[$([N;R;$(N(@C(=O))@[C,N,O,S])]):2]>>[8*]-[*:1].[10*]-[*:2]",
    "[$([C;!R;!D1;!$(C!-*)]):1]-;!@[$([C;$(C(-;@[C,N,O,S])-;@[N,O,S])]):2]>>[8*]-[*:1].[13*]-[*:2]",
    "[$([C;!R;!D1;!$(C!-*)]):1]-;!@[$([c;$(c(:[c,n,o,s]):[n,o,s])]):2]>>[8*]-[*:1].[14*]-[*:2]",
    "[$([C;!R;!D1;!$(C!-*)]):1]-;!@[$([C;$(C(-;@C)-;@C)]):2]>>[8*]-[*:1].[15*]-[*:2]",
    "[$([C;!R;!D1;!$(C!-*)]):1]-;!@[$([c;$(c(:c):c)]):2]>>[8*]-[*:1].[16*]-[*:2]",
    "[$([n;+0;$(n(:[c,n,o,s]):[c,n,o,s])]):1]-;!@[$([C;$(C(-;@[C,N,O,S])-;@[N,O,S])]):2]>>[9*]-[*:1].[13*]-[*:2]",
    "[$([n;+0;$(n(:[c,n,o,s]):[c,n,o,s])]):1]-;!@[$([c;$(c(:[c,n,o,s]):[n,o,s])]):2]>>[9*]-[*:1].[14*]-[*:2]",
    "[$([n;+0;$(n(:[c,n,o,s]):[c,n,o,s])]):1]-;!@[$([C;$(C(-;@C)-;@C)]):2]>>[9*]-[*:1].[15*]-[*:2]",
    "[$([n;+0;$(n(:[c,n,o,s]):[c,n,o,s])]):1]-;!@[$([c;$(c(:c):c)]):2]>>[9*]-[*:1].[16*]-[*:2]",
    "[$([N;R;$(N(@C(=O))@[C,N,O,S])]):1]-;!@[$([C;$(C(-;@[C,N,O,S])-;@[N,O,S])]):2]>>[10*]-[*:1].[13*]-[*:2]",
    "[$([N;R;$(N(@C(=O))@[C,N,O,S])]):1]-;!@[$([c;$(c(:[c,n,o,s]):[n,o,s])]):2]>>[10*]-[*:1].[14*]-[*:2]",
    "[$([N;R;$(N(@C(=O))@[C,N,O,S])]):1]-;!@[$([C;$(C(-;@C)-;@C)]):2]>>[10*]-[*:1].[15*]-[*:2]",
    "[$([N;R;$(N(@C(=O))@[C,N,O,S])]):1]-;!@[$([c;$(c(:c):c)]):2]>>[10*]-[*:1].[16*]-[*:2]",
    "[$([S;D2](-;!@[#0,#6])):1]-;!@[$([C;$(C(-;@[C,N,O,S])-;@[N,O,S])]):2]>>[11*]-[*:1].[13*]-[*:2]",
    "[$([S;D2](-;!@[#0,#6])):1]-;!@[$([c;$(c(:[c,n,o,s]):[n,o,s])]):2]>>[11*]-[*:1].[14*]-[*:2]",
    "[$([S;D2](-;!@[#0,#6])):1]-;!@[$([C;$(C(-;@C)-;@C)]):2]>>[11*]-[*:1].[15*]-[*:2]",
    "[$([S;D2](-;!@[#0,#6])):1]-;!@[$([c;$(c(:c):c)]):2]>>[11*]-[*:1].[16*]-[*:2]",
    "[$([C;$(C(-;@[C,N,O,S])-;@[N,O,S])]):1]-;!@[$([c;$(c(:[c,n,o,s]):[n,o,s])]):2]>>[13*]-[*:1].[14*]-[*:2]",
    "[$([C;$(C(-;@[C,N,O,S])-;@[N,O,S])]):1]-;!@[$([C;$(C(-;@C)-;@C)]):2]>>[13*]-[*:1].[15*]-[*:2]",
    "[$([C;$(C(-;@[C,N,O,S])-;@[N,O,S])]):1]-;!@[$([c;$(c(:c):c)]):2]>>[13*]-[*:1].[16*]-[*:2]",
    "[$([c;$(c(:[c,n,o,s]):[n,o,s])]):1]-;!@[$([c;$(c(:[c,n,o,s]):[n,o,s])]):2]>>[14*]-[*:1].[14*]-[*:2]",
    "[$([c;$(c(:[c,n,o,s]):[n,o,s])]):1]-;!@[$([C;$(C(-;@C)-;@C)]):2]>>[14*]-[*:1].[15*]-[*:2]",
    "[$([c;$(c(:[c,n,o,s]):[n,o,s])]):1]-;!@[$([c;$(c(:c):c)]):2]>>[14*]-[*:1].[16*]-[*:2]",
    "[$([C;$(C(-;@C)-;@C)]):1]-;!@[$([c;$(c(:c):c)]):2]>>[15*]-[*:1].[16*]-[*:2]",
    "[$([c;$(c(:c):c)]):1]-;!@[$([c;$(c(:c):c)]):2]>>[16*]-[*:1].[16*]-[*:2]",
};

/// `ScaffoldNetworkParams`, with RDKit's defaults.
pub const Params = struct {
    /// Include scaffolds with all atoms replaced by dummies.
    include_generic_scaffolds: bool = true,
    /// Include scaffolds with all bonds replaced by single bonds (after the
    /// atoms).
    include_generic_bond_scaffolds: bool = false,
    /// Remove attachment points from scaffolds and include the result.
    include_scaffolds_without_attachments: bool = true,
    /// Include the scaffolds with their attachment points.
    include_scaffolds_with_attachments: bool = true,
    /// Add the name of the input molecule to its node, `SMILES name`.
    include_names: bool = false,
    /// Keep only the first product of each bond-breaking reaction.
    keep_only_first_fragment: bool = true,
    /// Reduce the molecule to its Murcko scaffold before fragmenting.
    prune_before_fragmenting: bool = true,
    /// Remove isotopes when flattening.
    flatten_isotopes: bool = true,
    /// Remove chirality and double-bond stereo when flattening.
    flatten_chirality: bool = true,
    /// Keep only the largest fragment when flattening.
    flatten_keep_largest: bool = true,
    /// Count the molecules each scaffold was reached from.
    collect_mol_counts: bool = true,
    /// Reaction SMARTS, one reactant and two products, that cut a bond.
    bond_breakers: []const []const u8 = &.{default_bond_breaker},

    /// `getBRICSNetworkParams`: the BRICS reactions, both products kept.
    pub fn brics() Params {
        return .{ .bond_breakers = &brics_definitions, .keep_only_first_fragment = false };
    }
};

pub const Error = Allocator.Error || sanitize_mod.SanitizeError || valence.ValenceError || reaction.RunError;
pub const InitError = reaction.ParseError || error{BadBondBreaker};

/// The parameters with their bond-breaking reactions compiled. Build once,
/// use for any number of networks; read-only after `init`.
pub const Generator = struct {
    allocator: Allocator,
    params: Params,
    reactions: []reaction.Reaction,

    /// Compiles `params.bond_breakers`. A reaction must have exactly one
    /// reactant template and two product templates (`error.BadBondBreaker`).
    pub fn init(allocator: Allocator, params: Params) InitError!Generator {
        const reactions = try allocator.alloc(reaction.Reaction, params.bond_breakers.len);
        var made: usize = 0;
        errdefer {
            for (reactions[0..made]) |*r| r.deinit();
            allocator.free(reactions);
        }
        for (params.bond_breakers, reactions) |text, *slot| {
            slot.* = try reaction.Reaction.parse(allocator, text, null);
            made += 1;
            if (slot.numReactants() != 1 or slot.numProducts() != 2) return error.BadBondBreaker;
        }
        return .{ .allocator = allocator, .params = params, .reactions = reactions };
    }

    pub fn deinit(self: *Generator) void {
        for (self.reactions) |*r| r.deinit();
        self.allocator.free(self.reactions);
        self.* = undefined;
    }

    /// A molecule for the network, with its name for `include_names`.
    pub const Input = struct {
        mol: *Mol,
        name: ?[]const u8 = null,
    };

    /// `CreateScaffoldNetwork`: the network of the molecules. Fails when
    /// neither scaffolds with nor without attachments are asked for.
    pub fn create(self: *const Generator, allocator: Allocator, inputs: []const Input) (Error || error{NothingIncluded})!Network {
        var net = Network.init(allocator);
        errdefer net.deinit();
        try self.update(&net, inputs);
        return net;
    }

    /// `UpdateScaffoldNetwork`: adds molecules to an existing network.
    /// Each molecule goes in whole or not at all: on an error (a fragment
    /// that does not sanitize, as RDKit throws) the network holds the
    /// molecules before it, so a caller can report it and go on with the
    /// next one.
    pub fn update(self: *const Generator, net: *Network, inputs: []const Input) (Error || error{NothingIncluded})!void {
        if (!self.params.include_scaffolds_with_attachments and !self.params.include_scaffolds_without_attachments) {
            return error.NothingIncluded;
        }
        for (inputs) |in| try self.addMolOrNothing(net, in);
    }

    /// `addMol`, undone if it fails.
    fn addMolOrNothing(self: *const Generator, net: *Network, in: Input) Error!void {
        var journal: std.ArrayList(usize) = .empty;
        defer journal.deinit(net.allocator);
        const mark: Network.Mark = .{ .nodes = net.nodes.items.len, .counts = net.counts.items.len, .edges = net.edges.items.len };
        net.journal = &journal;
        defer net.journal = null;
        self.addMol(net, in) catch |err| {
            net.rollBack(mark, journal.items);
            return err;
        };
    }

    fn addMol(self: *const Generator, net: *Network, in: Input) Error!void {
        const p = self.params;
        var arena_state = std.heap.ArenaAllocator.init(net.allocator);
        defer arena_state.deinit();
        const a = arena_state.allocator();

        var ismi: []const u8 = try smilesOf(a, in.mol);
        if (p.include_names) {
            if (in.name) |nm| ismi = try std.fmt.allocPrint(a, "{s} {s}", .{ ismi, nm });
        }
        var fmol = try flatten(a, in.mol, p);
        if (p.prune_before_fragmenting) fmol = try scaffold.murckoScaffold(a, &fmol);
        var touched: std.AutoArrayHashMapUnmanaged(usize, void) = .empty;
        const fsmi = try smilesOf(a, &fmol);

        if (!std.mem.eql(u8, ismi, fsmi)) {
            const iidx = try net.addNode(ismi, true);
            const fidx = try net.addNode(fsmi, true);
            if (p.collect_mol_counts) {
                try touched.put(a, iidx, {});
                try touched.put(a, fidx, {});
            }
            try net.addEdge(.{ .begin = iidx, .end = fidx, .type = .initialize });
            if (p.include_generic_scaffolds) {
                try self.addGenerics(a, a, net, &touched, &fmol, fidx);
            }
        } else {
            const midx = try net.addNode(fsmi, true);
            if (p.collect_mol_counts) try touched.put(a, midx, {});
        }

        try self.addMolFragments(a, net, &touched, &fmol);
        if (p.collect_mol_counts) {
            const keys = touched.keys();
            std.mem.sort(usize, keys, {}, std.sort.asc(usize));
            const max_val = keys[keys.len - 1];
            if (net.mol_counts.items.len <= max_val) {
                try net.mol_counts.appendNTimes(net.allocator, 0, max_val + 1 - net.mol_counts.items.len);
            }
            for (keys) |k| net.mol_counts.items[k] += 1;
        }
    }

    /// The generic node of `m` (node `from`) and, if asked, the generic
    /// bond node after it.
    fn addGenerics(
        self: *const Generator,
        a: Allocator,
        scratch: Allocator,
        net: *Network,
        touched: *std.AutoArrayHashMapUnmanaged(usize, void),
        m: *const Mol,
        from: usize,
    ) Error!void {
        const p = self.params;
        var gmol = try makeGeneric(scratch, m, true, false);
        const gsmi = try smilesOf(scratch, &gmol);
        const gidx = try net.addNode(gsmi, true);
        if (p.collect_mol_counts) try touched.put(a, gidx, {});
        try net.addEdge(.{ .begin = from, .end = gidx, .type = .generic });
        if (p.include_generic_bond_scaffolds) {
            var gbmol = try makeGeneric(scratch, m, true, true);
            const gbsmi = try smilesOf(scratch, &gbmol);
            const gbidx = try net.addNode(gbsmi, true);
            if (p.collect_mol_counts) try touched.put(a, gbidx, {});
            if (gidx != gbidx) try net.addEdge(.{ .begin = gidx, .end = gbidx, .type = .generic_bond });
        }
    }

    /// One fragment of `addMol`: its node, the edge from its parent, and
    /// its generic and attachment-free forms. `scratch` holds what it makes.
    fn addFragment(
        self: *const Generator,
        a: Allocator,
        scratch: Allocator,
        net: *Network,
        touched: *std.AutoArrayHashMapUnmanaged(usize, void),
        parent: []const u8,
        fm: *const Mol,
    ) Error!void {
        const p = self.params;
        // The parent is certain to be in the network already, so its
        // count is left alone.
        const iidx = try net.addNode(parent, false);
        const lsmi = try smilesOf(scratch, fm);
        const lidx = try net.addNode(lsmi, true);
        if (p.collect_mol_counts) try touched.put(a, lidx, {});
        try net.addEdge(.{ .begin = iidx, .end = lidx, .type = .fragment });

        if (p.include_generic_scaffolds) {
            try self.addGenerics(a, scratch, net, touched, fm, lidx);
        }
        if (p.include_scaffolds_with_attachments and p.include_scaffolds_without_attachments) {
            // Both kinds are wanted: the one without attachments now.
            var am = try removeAttachmentPoints(scratch, fm);
            const asmi = try smilesOf(scratch, &am);
            const aidx = try net.addNode(asmi, true);
            if (p.collect_mol_counts) try touched.put(a, aidx, {});
            try net.addEdge(.{ .begin = lidx, .end = aidx, .type = .remove_attachment });
            if (p.include_generic_scaffolds) {
                try self.addGenerics(a, scratch, net, touched, &am, aidx);
            }
        }
    }

    /// `getMolFragments` and the loop of `addMol` over its result:
    /// breadth-first, every fragment the breakers make of the molecule and
    /// of the fragments already made, each added with its parent's SMILES
    /// as it is found (in the order RDKit's list has them). A fragment is
    /// cut further once, however often it appears. The fragments to cut
    /// further are copied to `a`; everything else is made in a scratch
    /// arena dropped after each reaction.
    fn addMolFragments(
        self: *const Generator,
        a: Allocator,
        net: *Network,
        touched: *std.AutoArrayHashMapUnmanaged(usize, void),
        mol: *const Mol,
    ) Error!void {
        const p = self.params;
        var step_state = std.heap.ArenaAllocator.init(net.allocator);
        defer step_state.deinit();
        var queue: std.ArrayList(*Mol) = .empty;
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        const first = try a.create(Mol);
        first.* = try mol.clone(a);
        try queue.append(a, first);
        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            const wmol = queue.items[head];
            const parent = try smilesOf(a, wmol);
            for (self.reactions) |*rxn| {
                _ = step_state.reset(.retain_capacity);
                const step = step_state.allocator();
                var sets = try rxn.runReactant(step, wmol, 0, .{});
                for (0..sets.len()) |si| {
                    const products = sets.get(si);
                    const n_keep: usize = if (p.keep_only_first_fragment) 1 else 2;
                    for (products[0..n_keep]) |prod| {
                        var product = prod;
                        const pm = &product;
                        if (!p.include_scaffolds_with_attachments) {
                            // Only scaffolds without attachments: remove
                            // them here already.
                            pm.* = try removeAttachmentPoints(step, pm);
                        }
                        try sanitizeFragment(step, pm);
                        const smi = try smilesOf(step, pm);
                        if (!seen.contains(smi)) {
                            const kept = try a.create(Mol);
                            kept.* = try pm.clone(a);
                            try queue.append(a, kept);
                            try seen.put(a, try a.dupe(u8, smi), {});
                        }
                        try self.addFragment(a, step, net, touched, parent, pm);
                    }
                }
            }
        }
    }
};

/// `updateMolProps`: RDKit's `sanitizeMol` of a product. Hydrogen atoms
/// are left as they are and stereo marks stay, even where they no longer
/// mean anything.
fn sanitizeFragment(allocator: Allocator, m: *Mol) sanitize_mod.SanitizeError!void {
    try sanitize_mod.sanitize(allocator, m, null);
}

/// Canonical SMILES of `m` as RDKit's `MolToSmiles` writes it: valences
/// recomputed first, marks that carry no stereo information dropped on a
/// copy. The caller owns the text.
pub fn smilesOf(allocator: Allocator, m: *const Mol) Error![]u8 {
    var copy = try m.clone(allocator);
    defer copy.deinit();
    try valence.update(&copy, false, null);
    const marked = try allocator.alloc(bool, copy.numAtoms());
    defer allocator.free(marked);
    for (copy.atoms.items, marked) |a, *flag| flag.* = a.chiral_tag != .none;
    try stereo.cleanup(allocator, &copy);
    // A mark that goes takes the hydrogen it needed with it: RDKit's
    // `assignStereochemistry` (issue 194) gives a lone explicit hydrogen on
    // an uncharged, non-aromatic atom back to the valence model.
    for (copy.atoms.items, marked, 0..) |*a, flag, i| {
        if (!flag or a.chiral_tag != .none) continue;
        if (a.explicit_hs == 1 and a.formal_charge == 0 and !a.is_aromatic) {
            a.explicit_hs = 0;
            a.no_implicit = false;
            try valence.updateAtom(&copy, @intCast(i), false);
        }
    }
    return smiles_writer.write(allocator, &copy, .{});
}

/// `flattenMol`: the largest fragment (`flatten_keep_largest`), without
/// isotopes and chirality as the parameters say. Atoms that lose a chiral
/// tag and had their hydrogen count fixed (C, N, P, S) get it back from
/// the valence model.
pub fn flatten(allocator: Allocator, mol: *const Mol, params: Params) Error!Mol {
    var res = if (params.flatten_keep_largest)
        try standardize.largestFragment(allocator, mol, .{})
    else
        try mol.clone(allocator);
    errdefer res.deinit();
    for (res.atoms.items) |*atom| {
        if (params.flatten_isotopes) atom.isotope = 0;
        if (params.flatten_chirality) atom.nontet = .none;
        if (params.flatten_chirality and atom.chiral_tag != .none) {
            atom.chiral_tag = .none;
            const z = atom.atomic_num;
            if (atom.no_implicit and (z == 6 or z == 7 or z == 15 or z == 16)) {
                atom.no_implicit = false;
                atom.explicit_hs = 0;
            }
        }
    }
    if (params.flatten_chirality) {
        for (res.bonds.items) |*b| {
            b.dir = .none;
            b.stereo = .none;
        }
        try res.pruneStereoGroups();
    }
    return res;
}

/// `makeScaffoldGeneric` of the network code: with `do_atoms` every atom
/// becomes a dummy (atomic number 0, no isotope, no fixed hydrogens; charge
/// and the rest stay), with `do_bonds` every bond a single bond between
/// atoms that are no longer aromatic. Not the same as
/// `scaffold.genericScaffold`, which makes carbons.
pub fn makeGeneric(allocator: Allocator, mol: *const Mol, do_atoms: bool, do_bonds: bool) Allocator.Error!Mol {
    var res = try mol.clone(allocator);
    errdefer res.deinit();
    if (do_atoms) {
        for (res.atoms.items) |*atom| {
            atom.atomic_num = 0;
            atom.explicit_hs = 0;
            atom.no_implicit = false;
            atom.isotope = 0;
        }
    }
    if (do_bonds) {
        for (res.bonds.items) |*b| {
            b.order = .single;
            b.is_aromatic = false;
            res.atoms.items[b.begin].is_aromatic = false;
            res.atoms.items[b.end].is_aromatic = false;
        }
    }
    res.invalidateRings();
    return res;
}

/// `removeAttachmentPoints`: removes the dummy atoms with one bond. An
/// aromatic heteroatom that loses one gets a fixed hydrogen.
pub fn removeAttachmentPoints(allocator: Allocator, mol: *const Mol) Allocator.Error!Mol {
    var work = try mol.clone(allocator);
    defer work.deinit();
    const remove = try allocator.alloc(bool, mol.numAtoms());
    defer allocator.free(remove);
    @memset(remove, false);
    for (mol.atoms.items, 0..) |atom, i| {
        if (atom.atomic_num != 0 or mol.degree(@intCast(i)) != 1) continue;
        const nbr_idx = mol.neighbor(@intCast(i), mol.bondsOf(@intCast(i))[0]);
        const nbr = &work.atoms.items[nbr_idx];
        if (nbr.is_aromatic and nbr.atomic_num > 0 and nbr.atomic_num != 6) {
            nbr.no_implicit = true;
            nbr.explicit_hs = 1;
        }
        remove[i] = true;
    }
    return scaffold.withoutAtoms(allocator, &work, remove);
}

/// A scaffold network: parallel `nodes`, `counts` and `mol_counts` plus
/// the `edges` between node indices. `mol_counts` may be shorter than
/// `nodes` (RDKit's is): a missing entry is 0.
pub const Network = struct {
    allocator: Allocator,
    /// Canonical SMILES (with the name appended when asked for).
    nodes: std.ArrayList([]u8) = .empty,
    counts: std.ArrayList(u32) = .empty,
    mol_counts: std.ArrayList(u32) = .empty,
    edges: std.ArrayList(Edge) = .empty,
    node_index: std.StringHashMapUnmanaged(usize) = .empty,
    edge_set: std.AutoHashMapUnmanaged(Edge, void) = .empty,
    /// While a molecule is added: the nodes whose count `addNode` raised
    /// (an index each time), for `rollBack`.
    journal: ?*std.ArrayList(usize) = null,

    const Mark = struct { nodes: usize, counts: usize, edges: usize };

    pub fn init(allocator: Allocator) Network {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Network) void {
        for (self.nodes.items) |n| self.allocator.free(n);
        self.nodes.deinit(self.allocator);
        self.counts.deinit(self.allocator);
        self.mol_counts.deinit(self.allocator);
        self.edges.deinit(self.allocator);
        self.node_index.deinit(self.allocator);
        self.edge_set.deinit(self.allocator);
        self.* = undefined;
    }

    /// `addEntryIfMissing` for nodes: the index of `smiles`, added when
    /// it is new. With `count`, the node's count is raised by one (and
    /// starts at 0); without, a new node gets no count entry, as in RDKit.
    fn addNode(self: *Network, smiles: []const u8, count: bool) Allocator.Error!usize {
        if (self.node_index.get(smiles)) |idx| {
            if (count) {
                if (self.journal) |j| try j.append(self.allocator, idx);
                self.counts.items[idx] += 1;
            }
            return idx;
        }
        const owned = try self.allocator.dupe(u8, smiles);
        errdefer self.allocator.free(owned);
        const idx = self.nodes.items.len;
        try self.nodes.append(self.allocator, owned);
        errdefer _ = self.nodes.pop();
        // Nothing may fail once the index holds the node: an entry left
        // behind would name freed text.
        if (count) try self.counts.ensureUnusedCapacity(self.allocator, 1);
        try self.node_index.put(self.allocator, owned, idx);
        if (count) {
            self.counts.appendAssumeCapacity(0);
            self.counts.items[idx] += 1;
        }
        return idx;
    }

    fn addEdge(self: *Network, e: Edge) Allocator.Error!void {
        // Room for the edge first: a set entry without it would hide the
        // edge from every later molecule.
        try self.edges.ensureUnusedCapacity(self.allocator, 1);
        const gop = try self.edge_set.getOrPut(self.allocator, e);
        if (gop.found_existing) return;
        self.edges.appendAssumeCapacity(e);
    }

    /// Back to the state at `mark`: nodes, counts and edges added since go,
    /// the counts raised (`raised`, from the journal) go down again.
    /// `mol_counts` is only written once a molecule has gone in.
    fn rollBack(self: *Network, mark: Mark, raised: []const usize) void {
        for (raised) |idx| {
            if (idx < mark.counts) self.counts.items[idx] -= 1;
        }
        for (self.edges.items[mark.edges..]) |e| _ = self.edge_set.remove(e);
        self.edges.shrinkRetainingCapacity(mark.edges);
        for (self.nodes.items[mark.nodes..]) |n| {
            _ = self.node_index.remove(n);
            self.allocator.free(n);
        }
        self.nodes.shrinkRetainingCapacity(mark.nodes);
        self.counts.shrinkRetainingCapacity(mark.counts);
    }

    /// How many input molecules reached node `i`.
    pub fn molCount(self: *const Network, i: usize) u32 {
        return if (i < self.mol_counts.items.len) self.mol_counts.items[i] else 0;
    }
};

/// `CreateScaffoldNetwork` with the default parameters.
pub fn createDefault(allocator: Allocator, inputs: []const Generator.Input) (InitError || Error || error{NothingIncluded})!Network {
    var gen = try Generator.init(allocator, .{});
    defer gen.deinit();
    return gen.create(allocator, inputs);
}

// ---------------------------------------------------------------------------

const testing = std.testing;
const root = @import("root.zig");

fn parse(smiles: []const u8) !Mol {
    return root.parseSmiles(testing.allocator, smiles, .{});
}

test "flatten keeps the largest fragment and drops stereo and isotopes" {
    var m = try parse("[13CH3][C@H](F)c1ccccc1.[Na+].[Cl-]");
    defer m.deinit();
    var f = try flatten(testing.allocator, &m, .{});
    defer f.deinit();
    const text = try smilesOf(testing.allocator, &f);
    defer testing.allocator.free(text);
    try testing.expectEqualStrings("CC(F)c1ccccc1", text);
}

test "remove attachment points" {
    var m = try parse("*c1cc[nH]c1*");
    defer m.deinit();
    var r = try removeAttachmentPoints(testing.allocator, &m);
    defer r.deinit();
    const text = try smilesOf(testing.allocator, &r);
    defer testing.allocator.free(text);
    try testing.expectEqualStrings("c1cc[nH]c1", text);
}

/// Compares a network with RDKit's, node by node in RDKit's order: node
/// texts are compared after zchem's canonicalization of RDKit's.
fn expectNetwork(
    net: *const Network,
    nodes: []const []const u8,
    counts: []const u32,
    mol_counts: []const u32,
    edges: []const struct { usize, usize, EdgeType },
) !void {
    try testing.expectEqual(nodes.len, net.nodes.items.len);
    for (nodes, net.nodes.items, 0..) |want, got, i| {
        if (want[0] == '=') {
            // zchem's own text, for generic nodes: it keeps dummy atoms
            // aromatic, which a reader would not.
            testing.expectEqualStrings(want[1..], got) catch |err| {
                std.debug.print("node {d}\n", .{i});
                return err;
            };
            continue;
        }
        var m = try parse(want);
        defer m.deinit();
        const text = try smilesOf(testing.allocator, &m);
        defer testing.allocator.free(text);
        testing.expectEqualStrings(text, got) catch |err| {
            std.debug.print("node {d}\n", .{i});
            return err;
        };
    }
    try testing.expectEqualSlices(u32, counts, net.counts.items);
    try testing.expectEqualSlices(u32, mol_counts, net.mol_counts.items);
    try testing.expectEqual(edges.len, net.edges.items.len);
    for (edges, net.edges.items) |want, got| {
        try testing.expectEqual(want[0], got.begin);
        try testing.expectEqual(want[1], got.end);
        try testing.expectEqual(want[2], got.type);
    }
}

// Expected values below: RDKit 2025.9.1 (2026.09.2's MurckoDecompose raises,
// which breaks every network that prunes).
test "default network of two molecules" {
    var a = try parse("O=C(C)Oc1ccccc1C(=O)O");
    defer a.deinit();
    var b = try parse("c1ccccc1CCN");
    defer b.deinit();
    var net = try createDefault(testing.allocator, &.{ .{ .mol = &a }, .{ .mol = &b } });
    defer net.deinit();
    try expectNetwork(
        &net,
        &.{ "CC(=O)Oc1ccccc1C(=O)O", "c1ccccc1", "=*:1:*:*:*:*:*1", "NCCc1ccccc1" },
        &.{ 1, 2, 2, 1 },
        &.{ 1, 2, 2, 1 },
        &.{ .{ 0, 1, .initialize }, .{ 1, 2, .generic }, .{ 3, 1, .initialize } },
    );
}

test "BRICS network" {
    var m = try parse("c1ccccc1Oc1ncccc1");
    defer m.deinit();
    var gen = try Generator.init(testing.allocator, Params.brics());
    defer gen.deinit();
    var net = try gen.create(testing.allocator, &.{.{ .mol = &m }});
    defer net.deinit();
    try expectNetwork(
        &net,
        &.{ "c1ccc(Oc2ccccn2)cc1", "[3*]Oc1ccccc1", "=***:1:*:*:*:*:*1", "Oc1ccccc1", "=**:1:*:*:*:*:*1", "[14*]c1ccccn1", "c1ccncc1", "=*:1:*:*:*:*:*1", "[3*]Oc1ccccn1", "Oc1ccccn1", "[16*]c1ccccc1", "c1ccccc1", "[3*]O[3*]", "***", "O", "*" },
        &.{ 1, 1, 2, 1, 6, 2, 2, 4, 1, 1, 2, 2, 2, 2, 2, 2 },
        &.{ 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 },
        &.{
            .{ 0, 1, .fragment },  .{ 1, 2, .generic },   .{ 1, 3, .remove_attachment },   .{ 3, 4, .generic },
            .{ 0, 5, .fragment },  .{ 5, 4, .generic },   .{ 5, 6, .remove_attachment },   .{ 6, 7, .generic },
            .{ 0, 8, .fragment },  .{ 8, 2, .generic },   .{ 8, 9, .remove_attachment },   .{ 9, 4, .generic },
            .{ 0, 10, .fragment }, .{ 10, 4, .generic },  .{ 10, 11, .remove_attachment }, .{ 11, 7, .generic },
            .{ 1, 12, .fragment }, .{ 12, 13, .generic }, .{ 12, 14, .remove_attachment }, .{ 14, 15, .generic },
            .{ 1, 10, .fragment }, .{ 8, 12, .fragment }, .{ 8, 5, .fragment },
        },
    );
}

test "generic bond scaffolds without attachments" {
    var m = try parse("C1CC1c1ccc(N)cc1");
    defer m.deinit();
    var gen = try Generator.init(testing.allocator, .{ .include_generic_bond_scaffolds = true, .include_scaffolds_with_attachments = false });
    defer gen.deinit();
    var net = try gen.create(testing.allocator, &.{.{ .mol = &m }});
    defer net.deinit();
    try expectNetwork(
        &net,
        &.{ "Nc1ccc(C2CC2)cc1", "c1ccc(C2CC2)cc1", "=*1**1*:1:*:*:*:*:*1", "*1**1*1*****1", "C1CC1", "*1**1", "c1ccccc1", "=*:1:*:*:*:*:*1", "*1*****1" },
        &.{ 1, 1, 1, 1, 1, 2, 1, 1, 1 },
        &.{ 1, 1, 1, 1, 1, 1, 1, 1, 1 },
        &.{ .{ 0, 1, .initialize }, .{ 1, 2, .generic }, .{ 2, 3, .generic_bond }, .{ 1, 4, .fragment }, .{ 4, 5, .generic }, .{ 1, 6, .fragment }, .{ 6, 7, .generic }, .{ 7, 8, .generic_bond } },
    );
}

test "a network needs some kind of scaffold" {
    var gen = try Generator.init(testing.allocator, .{ .include_scaffolds_with_attachments = false, .include_scaffolds_without_attachments = false });
    defer gen.deinit();
    try testing.expectError(error.NothingIncluded, gen.create(testing.allocator, &.{}));
    try testing.expectError(error.BadBondBreaker, Generator.init(testing.allocator, .{ .bond_breakers = &.{"[C:1][C:2]>>[C:1].[C:2].[O]"} }));
}

test "a molecule that fails leaves the network as it was" {
    const a = testing.allocator;
    var gen = try Generator.init(a, .{});
    defer gen.deinit();
    var m1 = try parse("c1ccccc1CC1CC1");
    defer m1.deinit();
    var m2 = try parse("c1ccc(cc1)CCC1CCNCC1");
    defer m2.deinit();
    // An iridium complex (CCD IRQ) whose fragments do not sanitize; RDKit
    // throws on it too.
    var bad = try parse("c1c(cc2c(c1F)C3=[N]([Ir+3]245(c6cc(cc(c6C7=CC=CC=[N]47)F)F)[N]8=C(C=CC=C8)C9=[N]5C=C(C=C9)CN1C(=O)CCC1=O)C=CC=C3)F");
    defer bad.deinit();

    var want = try gen.create(a, &.{ .{ .mol = &m1 }, .{ .mol = &m2 } });
    defer want.deinit();

    var net = Network.init(a);
    defer net.deinit();
    try gen.update(&net, &.{.{ .mol = &m1 }});
    try testing.expect(std.meta.isError(gen.update(&net, &.{.{ .mol = &bad }})));
    try gen.update(&net, &.{.{ .mol = &m2 }});

    try testing.expectEqual(want.nodes.items.len, net.nodes.items.len);
    for (want.nodes.items, net.nodes.items) |x, y| try testing.expectEqualStrings(x, y);
    try testing.expectEqualSlices(u32, want.counts.items, net.counts.items);
    try testing.expectEqualSlices(u32, want.mol_counts.items, net.mol_counts.items);
    try testing.expectEqualSlices(Edge, want.edges.items, net.edges.items);
}

test "a molecule that runs out of memory leaves the indices intact" {
    var gen = try Generator.init(testing.allocator, .{});
    defer gen.deinit();
    var m = try parse("c1ccc(cc1)CCC1CCNCC1");
    defer m.deinit();
    _ = try m.ringInfo();
    var fail_index: usize = 0;
    while (fail_index < 400) : (fail_index += 1) {
        var failing: std.testing.FailingAllocator = .init(testing.allocator, .{ .fail_index = fail_index });
        var net = Network.init(failing.allocator());
        defer net.deinit();
        gen.update(&net, &.{.{ .mol = &m }}) catch {};
        // Every key of the index is a node, and every node has its count.
        try testing.expectEqual(net.nodes.items.len, net.node_index.count());
        var it = net.node_index.iterator();
        while (it.next()) |e| try testing.expectEqual(net.nodes.items[e.value_ptr.*].ptr, e.key_ptr.ptr);
        try testing.expectEqual(net.nodes.items.len, net.counts.items.len);
        // Every edge of the set is listed.
        try testing.expectEqual(net.edges.items.len, net.edge_set.count());
    }
}
