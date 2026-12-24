//! Structure drawings as SVG.
//!
//! `write` draws a molecule as a skeletal formula: carbon atoms are the
//! unlabelled corners, heteroatoms are labelled with their hydrogens and
//! charge, double bonds are drawn from a Kekule structure, and tetrahedral
//! stereo is shown with wedges chosen the same way the Molfile writer
//! chooses them. A molecule without 2D coordinates is laid out first
//! (`depict.compute2DCoords`); the molecule itself is not changed.
//!
//! The output is a self-contained `<svg>` element without external fonts or
//! style sheets, so it can be written to a file or put into HTML as is.
//!
//! Beyond the plain drawing, `Options` can add atom indices, atom maps,
//! custom labels and notes, CIP and enhanced stereo labels, highlights with
//! their own colours, a legend and a fixed canvas size; `writeGrid` puts
//! several molecules into one image and `writeReaction` draws a reaction.
//! Every addition is off by default and leaves the output of a plain
//! drawing as it was.

const std = @import("std");
const libm = @import("libm.zig");
const Allocator = std.mem.Allocator;
const mol_mod = @import("mol.zig");
const element = @import("element.zig");
const depict = @import("depict.zig");
const kekulize = @import("kekulize.zig");
const valence = @import("valence.zig");
const coord_stereo = @import("coord_stereo.zig");
const atrop = @import("atrop.zig");
const cip = @import("cip.zig");
const stereo = @import("stereo.zig");

const Mol = mol_mod.Mol;
const AtomIdx = mol_mod.AtomIdx;
const BondIdx = mol_mod.BondIdx;
const Wedge = coord_stereo.Wedge;

/// An atom to mark, with a colour and a radius of its own.
pub const AtomHighlight = struct {
    atom: AtomIdx,
    /// Null takes `Options.highlight_color`.
    color: ?[]const u8 = null,
    /// In bond lengths; null is 0.22.
    radius: ?f64 = null,
};

/// A bond to mark, with a colour and a width of its own.
pub const BondHighlight = struct {
    bond: BondIdx,
    /// Null takes `Options.highlight_color`.
    color: ?[]const u8 = null,
    /// In bond lengths; null is 0.36.
    width: ?f64 = null,
};

pub const Options = struct {
    /// Length of an average bond, in pixels.
    bond_length: f64 = 36,
    /// Empty margin around the drawing, in pixels.
    padding: f64 = 14,
    /// Height of the atom labels. Defaults to 0.4 bond lengths.
    font_size: ?f64 = null,
    /// Width of a bond line. Defaults to 0.045 bond lengths.
    line_width: ?f64 = null,
    /// Colour heteroatom labels by element. Otherwise everything is drawn
    /// in `color`.
    element_colors: bool = true,
    /// Colour of bonds and of labels without a colour of their own. Any CSS
    /// colour; `currentColor` makes the drawing follow the text colour of
    /// the page it is put in.
    color: []const u8 = "#1a1a1a",
    /// Fill of the whole drawing; null leaves it transparent.
    background: ?[]const u8 = null,
    /// Atoms to mark, with the bonds between them: a substructure match.
    highlight_atoms: []const AtomIdx = &.{},
    highlight_color: []const u8 = "#ffd24a",
    /// Label terminal carbon atoms (`CH3`) as well.
    label_terminal_carbons: bool = false,

    /// Atoms to mark one by one, each with its own colour and radius.
    atom_highlights: []const AtomHighlight = &.{},
    /// Bonds to mark one by one, each with its own colour and width.
    bond_highlights: []const BondHighlight = &.{},
    /// Write the (zero-based) index of every atom next to it.
    atom_indices: bool = false,
    /// Write the index of every bond beside it.
    bond_indices: bool = false,
    /// Show atom map numbers (`[CH3:1]`).
    atom_map_numbers: bool = true,
    /// Text that replaces the symbol of an atom (index = atom; a shorter
    /// slice or a null entry leaves the atom as it is). The atom is drawn
    /// with a label whatever it is, without hydrogens or charge.
    atom_labels: []const ?[]const u8 = &.{},
    /// Small text next to an atom (index = atom), as RDKit's `atomNote`.
    atom_notes: []const ?[]const u8 = &.{},
    /// Small text beside a bond (index = bond), as RDKit's `bondNote`.
    bond_notes: []const ?[]const u8 = &.{},
    /// CIP descriptors: (R), (S), (r), (s) next to stereocentres and E or Z
    /// beside stereo double bonds (`cip.zig`).
    stereo_labels: bool = false,
    /// Enhanced stereo groups: `abs`, `or1`, `and1` next to their atoms.
    stereo_group_labels: bool = false,
    /// Stereocentres that are drawn with a wavy bond: "stereo unknown".
    wavy_atoms: []const AtomIdx = &.{},
    /// Draw every unspecified stereocentre (`stereo.unspecifiedCenters`) with
    /// a wavy bond.
    wavy_unspecified: bool = false,
    /// Colour of notes and labels; null is teal, or `color` when
    /// `element_colors` is off.
    note_color: ?[]const u8 = null,

    /// Size of the image in pixels. When set, the drawing is scaled to fit
    /// and centred (a null one follows from the other and the aspect
    /// ratio of the drawing); the text sizes scale with it.
    width: ?f64 = null,
    height: ?f64 = null,
    /// With a fixed size, enlarge small drawings to fill it. Off keeps
    /// them at their natural size (bond length in pixels) in the middle.
    scale_up: bool = true,
    /// Text centred under the drawing. Escaped, so any text will do.
    legend: ?[]const u8 = null,
    /// Defaults to 0.42 bond lengths.
    legend_font_size: ?f64 = null,
};

const Point = struct {
    x: f64,
    y: f64,

    fn sub(a: Point, b: Point) Point {
        return .{ .x = a.x - b.x, .y = a.y - b.y };
    }
    fn add(a: Point, b: Point) Point {
        return .{ .x = a.x + b.x, .y = a.y + b.y };
    }
    fn scale(a: Point, f: f64) Point {
        return .{ .x = a.x * f, .y = a.y * f };
    }
    fn len(a: Point) f64 {
        return @sqrt(a.x * a.x + a.y * a.y);
    }
    fn unit(a: Point) Point {
        const l = a.len();
        return if (l < 1e-9) .{ .x = 1, .y = 0 } else a.scale(1 / l);
    }
    /// Rotated a quarter turn.
    fn normal(a: Point) Point {
        return .{ .x = -a.y, .y = a.x };
    }
};

/// An axis-aligned rectangle, in the coordinates of the drawing.
pub const Box = struct {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,

    fn around(c: Point, half_w: f64, half_h: f64) Box {
        return .{ .x0 = c.x - half_w, .y0 = c.y - half_h, .x1 = c.x + half_w, .y1 = c.y + half_h };
    }

    fn overlaps(a: Box, b: Box) bool {
        return a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1;
    }

    /// Whether the segment passes through the box (Liang-Barsky).
    pub fn hitsSegment(self: Box, a: Point, b: Point) bool {
        var t0: f64 = 0;
        var t1: f64 = 1;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const p = [4]f64{ -dx, dx, -dy, dy };
        const q = [4]f64{ a.x - self.x0, self.x1 - a.x, a.y - self.y0, self.y1 - a.y };
        for (p, q) |pi, qi| {
            if (@abs(pi) < 1e-12) {
                if (qi < 0) return false;
            } else {
                const r = qi / pi;
                if (pi < 0) {
                    if (r > t1) return false;
                    t0 = @max(t0, r);
                } else {
                    if (r < t0) return false;
                    t1 = @min(t1, r);
                }
            }
        }
        return true;
    }
};

/// A line of a bond as drawn, for checking that nothing is written on top
/// of it.
pub const Segment = struct { a: [2]f64, b: [2]f64 };

fn elementColor(atomic_num: u8) ?[]const u8 {
    return switch (atomic_num) {
        7 => "#2b4fd8",
        8 => "#d6291f",
        9, 17 => "#1e8c2b",
        15 => "#d1690a",
        16 => "#a8820a",
        35 => "#8f2a1c",
        53 => "#6a1fa3",
        5 => "#b0603a",
        else => null,
    };
}

const Label = struct {
    symbol: []const u8,
    hydrogens: u8,
    charge: i8,
    isotope: u16,
    radicals: u8,
    atom_map: u32,
    /// Hydrogens are written before the symbol (`H2N`).
    hydrogens_left: bool,
    color: []const u8,
    /// Distance from the atom at which bonds stop.
    radius: f64,
};

/// Text next to an atom or a bond.
const Note = struct {
    text: []const u8,
    center: Point,
    /// A note of a bond, drawn in italics.
    bond: bool = false,
};

const Drawing = struct {
    arena: Allocator,
    options: Options,
    mol: *const Mol,
    /// Kekule structure of `mol`, for bond orders.
    kekule: *const Mol,
    pos: []Point,
    labels: []?Label,
    wedges: []Wedge,
    /// The wedge's narrow end is `end`, not `begin`.
    reversed: []bool,
    font: f64,
    stroke: f64,
    out: std.ArrayList(u8) = .empty,
    /// Where bonds are drawn, for placing notes clear of them.
    segments: std.ArrayList(Segment) = .empty,
    notes: std.ArrayList(Note) = .empty,
    note_boxes: std.ArrayList(Box) = .empty,

    fn print(self: *Drawing, comptime fmt: []const u8, args: anytype) Allocator.Error!void {
        try self.out.print(self.arena, fmt, args);
    }

    fn escaped(self: *Drawing, text: []const u8) Allocator.Error!void {
        try appendEscaped(self.arena, &self.out, text);
    }

    /// End of a bond at `atom`, pulled back from a label.
    fn bondEnd(self: *const Drawing, atom: AtomIdx, towards: AtomIdx) Point {
        const p = self.pos[atom];
        const label = self.labels[atom] orelse return p;
        const dir = self.pos[towards].sub(p);
        const room = dir.len() * 0.45;
        return p.add(dir.unit().scale(@min(label.radius, room)));
    }

    fn line(self: *Drawing, a: Point, b: Point, extra: []const u8) Allocator.Error!void {
        try self.print("<line x1=\"{d:.2}\" y1=\"{d:.2}\" x2=\"{d:.2}\" y2=\"{d:.2}\"{s}/>\n", .{ a.x, a.y, b.x, b.y, extra });
    }

    /// The side of bond `bi` its second line goes to: towards the centre of
    /// the smallest ring through it, else towards the more substituted side.
    /// Null for a bond that is drawn as two lines around its axis.
    fn doubleBondSide(self: *Drawing, bi: BondIdx) Allocator.Error!?f64 {
        const mol = self.mol;
        const bond = mol.bonds.items[bi];
        const a = self.pos[bond.begin];
        const b = self.pos[bond.end];
        const n = b.sub(a).unit().normal();
        const mid = a.add(b).scale(0.5);

        if (try self.ringSide(bi)) |side| return side;

        // A chain: beside the bond where the neighbours are, around it when
        // one end has none (C=O) or when they balance.
        var balance: f64 = 0;
        var substituents: usize = 0;
        for ([_]AtomIdx{ bond.begin, bond.end }) |atom| {
            for (mol.bondsOf(atom)) |other| {
                if (other == bi) continue;
                substituents += 1;
                const d = self.pos[mol.neighbor(atom, other)].sub(mid);
                balance += std.math.sign(d.x * n.x + d.y * n.y);
            }
        }
        if (mol.degree(bond.begin) == 1 or mol.degree(bond.end) == 1 or substituents == 0) return null;
        if (balance == 0) return null;
        return if (balance > 0) 1 else -1;
    }

    /// For a bond in a ring, the side (+1 or -1 along the bond's normal)
    /// that the centre of the smallest ring through it lies on.
    fn ringSide(self: *Drawing, bi: BondIdx) Allocator.Error!?f64 {
        const mol = self.mol;
        const bond = mol.bonds.items[bi];
        const a = self.pos[bond.begin];
        const b = self.pos[bond.end];
        const n = b.sub(a).unit().normal();
        const mid = a.add(b).scale(0.5);
        const info = try @constCast(mol).ringInfo();
        var best: ?usize = null;
        for (info.bond_rings, 0..) |ring, r| {
            if (std.mem.indexOfScalar(BondIdx, ring, bi) == null) continue;
            if (best == null or ring.len < info.bond_rings[best.?].len) best = r;
        }
        const r = best orelse return null;
        var centre: Point = .{ .x = 0, .y = 0 };
        const atoms = info.atom_rings[r];
        for (atoms) |atom| centre = centre.add(self.pos[atom]);
        centre = centre.scale(1 / @as(f64, @floatFromInt(atoms.len)));
        const d = centre.sub(mid);
        return if (d.x * n.x + d.y * n.y >= 0) 1 else -1;
    }

    fn drawBond(self: *Drawing, bi: BondIdx) Allocator.Error!void {
        const bond = self.kekule.bonds.items[bi];
        const a = self.bondEnd(bond.begin, bond.end);
        const b = self.bondEnd(bond.end, bond.begin);
        const dir = b.sub(a).unit();
        const n = dir.normal();
        const gap = self.options.bond_length * 0.12;

        switch (self.wedges[bi]) {
            .none => {},
            .up, .down, .either => |wedge| {
                const narrow = if (self.reversed[bi]) b else a;
                const wide = if (self.reversed[bi]) a else b;
                return self.drawWedge(narrow, wide, wedge);
            },
        }

        switch (bond.order) {
            .single => try self.line(a, b, ""),
            .zero => try self.line(a, b, " stroke-dasharray=\"1 4\""),
            .dative => {
                try self.line(a, b, "");
                const tip = b;
                const back = b.sub(dir.scale(gap * 2.2));
                try self.print("<polygon points=\"{d:.2},{d:.2} {d:.2},{d:.2} {d:.2},{d:.2}\" stroke=\"none\"/>\n", .{
                    tip.x,                    tip.y,
                    back.x + n.x * gap * 0.9, back.y + n.y * gap * 0.9,
                    back.x - n.x * gap * 0.9, back.y - n.y * gap * 0.9,
                });
            },
            .double, .aromatic => {
                const dash: []const u8 = if (bond.order == .aromatic) " stroke-dasharray=\"4 3\"" else "";
                if (try self.doubleBondSide(bi)) |side| {
                    // The second line is shorter, as in a ring drawing.
                    const trim = dir.scale(gap * 1.1);
                    const shift = n.scale(side * gap * 1.6);
                    const a_inner = if (self.labels[bond.begin] == null) a.add(trim) else a;
                    const b_inner = if (self.labels[bond.end] == null) b.sub(trim) else b;
                    try self.line(a, b, "");
                    try self.line(a_inner.add(shift), b_inner.add(shift), dash);
                } else {
                    const shift = n.scale(gap * 0.8);
                    try self.line(a.add(shift), b.add(shift), "");
                    try self.line(a.sub(shift), b.sub(shift), dash);
                }
            },
            .triple, .quadruple => {
                const shift = n.scale(gap * 1.5);
                try self.line(a, b, "");
                try self.line(a.add(shift), b.add(shift), "");
                try self.line(a.sub(shift), b.sub(shift), "");
                if (bond.order == .quadruple) try self.line(a.add(shift.scale(2)), b.add(shift.scale(2)), "");
            },
        }
    }

    fn drawWedge(self: *Drawing, narrow: Point, wide: Point, wedge: Wedge) Allocator.Error!void {
        const dir = wide.sub(narrow);
        const n = dir.unit().normal();
        const half = self.options.bond_length * 0.085;
        switch (wedge) {
            .up => try self.print("<polygon points=\"{d:.2},{d:.2} {d:.2},{d:.2} {d:.2},{d:.2}\" stroke-linejoin=\"round\"/>\n", .{
                narrow.x,            narrow.y,
                wide.x + n.x * half, wide.y + n.y * half,
                wide.x - n.x * half, wide.y - n.y * half,
            }),
            .down => {
                const steps: usize = @max(4, @as(usize, @intFromFloat(dir.len() / (self.stroke * 2.4))));
                for (1..steps + 1) |i| {
                    const t = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(steps));
                    const p = narrow.add(dir.scale(t));
                    const w = n.scale(half * t);
                    try self.line(p.add(w), p.sub(w), "");
                }
            },
            .either => {
                // A wavy line: the configuration is not known.
                const steps: usize = 8;
                try self.out.appendSlice(self.arena, "<polyline fill=\"none\" points=\"");
                for (0..steps + 1) |i| {
                    const t = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(steps));
                    const p = narrow.add(dir.scale(t));
                    const side: f64 = if (i % 2 == 0) 1 else -1;
                    const w = n.scale(half * side * @as(f64, if (i == 0) 0 else 1));
                    try self.print("{d:.2},{d:.2} ", .{ p.x + w.x, p.y + w.y });
                }
                try self.out.appendSlice(self.arena, "\"/>\n");
            },
            .none => unreachable,
        }
    }

    fn drawLabel(self: *Drawing, atom: AtomIdx) Allocator.Error!void {
        const label = self.labels[atom] orelse return;
        const p = self.pos[atom];
        const small = self.font * 0.7;
        // The symbol is centred on the atom; whatever else is written
        // extends away from the bonds.
        const symbol_width = self.font * 0.62 * @as(f64, @floatFromInt(label.symbol.len));
        const anchor: []const u8 = if (label.hydrogens_left) "end" else "start";
        const x = if (label.hydrogens_left) p.x + symbol_width / 2 else p.x - symbol_width / 2;
        try self.print("<text x=\"{d:.2}\" y=\"{d:.2}\" text-anchor=\"{s}\" fill=\"{f}\">", .{ x, p.y + self.font * 0.36, anchor, esc(label.color) });

        if (label.hydrogens_left) try self.hydrogens(label.hydrogens, small);
        if (label.isotope != 0) {
            try self.print("<tspan font-size=\"{d:.1}\" dy=\"{d:.1}\">{d}</tspan><tspan dy=\"{d:.1}\">", .{ small, -self.font * 0.38, label.isotope, self.font * 0.38 });
            try self.escaped(label.symbol);
            try self.out.appendSlice(self.arena, "</tspan>");
        } else {
            try self.escaped(label.symbol);
        }
        if (!label.hydrogens_left) try self.hydrogens(label.hydrogens, small);

        if (label.charge != 0 or label.radicals != 0) {
            try self.print("<tspan font-size=\"{d:.1}\" dy=\"{d:.1}\">", .{ small, -self.font * 0.38 });
            for (0..label.radicals) |_| try self.out.appendSlice(self.arena, "\u{2022}");
            const magnitude = @abs(@as(i16, label.charge));
            if (magnitude > 1) try self.print("{d}", .{magnitude});
            if (label.charge > 0) try self.out.append(self.arena, '+');
            if (label.charge < 0) try self.out.appendSlice(self.arena, "\u{2212}");
            try self.out.appendSlice(self.arena, "</tspan>");
        }
        try self.out.appendSlice(self.arena, "</text>\n");

        if (label.atom_map != 0) {
            try self.print("<text x=\"{d:.2}\" y=\"{d:.2}\" font-size=\"{d:.1}\" text-anchor=\"middle\" fill=\"{f}\">{d}</text>\n", .{
                p.x, p.y - self.font * 0.75, small, esc(self.options.color), label.atom_map,
            });
        }
    }

    fn hydrogens(self: *Drawing, n_hydrogens: u8, small: f64) Allocator.Error!void {
        if (n_hydrogens == 0) return;
        try self.out.append(self.arena, 'H');
        if (n_hydrogens > 1) {
            try self.print("<tspan font-size=\"{d:.1}\" dy=\"{d:.1}\">{d}</tspan><tspan dy=\"{d:.1}\">\u{200B}</tspan>", .{
                small, self.font * 0.22, n_hydrogens, -self.font * 0.22,
            });
        }
    }

    // -----------------------------------------------------------------
    // Notes: indices, stereo labels and the like

    fn noteFont(self: *const Drawing) f64 {
        return self.font * 0.8;
    }

    fn noteBox(self: *const Drawing, center: Point, text: []const u8) Box {
        const size = self.noteFont();
        return Box.around(center, textWidth(text, size) / 2 + size * 0.1, size * 0.55);
    }

    /// The area the label of `atom` covers, with a little room.
    fn labelBox(self: *const Drawing, atom: AtomIdx) ?Box {
        const l = self.labels[atom] orelse return null;
        const e = labelExtent(l, self.font);
        const p = self.pos[atom];
        return .{ .x0 = p.x - e.left, .y0 = p.y - self.font * 0.55, .x1 = p.x + e.right, .y1 = p.y + self.font * 0.55 };
    }

    fn clear(self: *const Drawing, box: Box) bool {
        for (self.segments.items) |s| {
            if (box.hitsSegment(.{ .x = s.a[0], .y = s.a[1] }, .{ .x = s.b[0], .y = s.b[1] })) return false;
        }
        for (self.note_boxes.items) |other| {
            if (box.overlaps(other)) return false;
        }
        for (0..self.pos.len) |i| {
            if (self.labelBox(@intCast(i))) |lb| {
                if (box.overlaps(lb)) return false;
            }
        }
        return true;
    }

    fn addNote(self: *Drawing, text: []const u8, center: Point, bond: bool) Allocator.Error!void {
        try self.notes.append(self.arena, .{ .text = text, .center = center, .bond = bond });
        try self.note_boxes.append(self.arena, self.noteBox(center, text));
    }

    /// Puts `text` next to `atom`, in the direction that leaves the most
    /// room between the bonds, away from other drawing.
    fn placeAtomNote(self: *Drawing, atom: AtomIdx, text: []const u8) Allocator.Error!void {
        const mol = self.mol;
        const p = self.pos[atom];
        var blockers: std.ArrayList(f64) = .empty;
        for (mol.bondsOf(atom)) |bi| {
            const d = self.pos[mol.neighbor(atom, bi)].sub(p);
            try blockers.append(self.arena, std.math.atan2(d.y, d.x));
        }
        const pi = std.math.pi;
        // The inside of a ring is where the second lines of double bonds
        // are: keep out of it.
        const info = try @constCast(mol).ringInfo();
        var smallest: ?usize = null;
        for (info.atom_rings, 0..) |ring, r| {
            if (std.mem.indexOfScalar(AtomIdx, ring, atom) == null) continue;
            if (smallest == null or ring.len < info.atom_rings[smallest.?].len) smallest = r;
        }
        if (smallest) |r| {
            var centre: Point = .{ .x = 0, .y = 0 };
            for (info.atom_rings[r]) |a| centre = centre.add(self.pos[a]);
            centre = centre.scale(1 / @as(f64, @floatFromInt(info.atom_rings[r].len)));
            const d = centre.sub(p);
            try blockers.append(self.arena, std.math.atan2(d.y, d.x));
        }
        if (self.labels[atom]) |l| {
            if (l.hydrogens > 0) try blockers.append(self.arena, if (l.hydrogens_left) pi else 0);
            if (l.charge != 0 or l.radicals != 0) try blockers.append(self.arena, -pi / 6.0);
            if (l.isotope != 0) try blockers.append(self.arena, -5 * pi / 6.0);
            if (l.atom_map != 0) try blockers.append(self.arena, -pi / 2.0);
        }

        const n_dirs = 24;
        const size = self.noteFont();
        const half_w = textWidth(text, size) / 2 + size * 0.1;
        const half_h = size * 0.55;
        const near: f64 = if (self.labels[atom] != null) self.font * 0.75 else self.font * 0.55;
        // The best direction at the usual distance; failing that, further
        // out; failing that, the best direction with no regard for others.
        var fallback: ?Point = null;
        var fallback_score: f64 = -1;
        for ([_]f64{ 1.0, 1.5, 2.1 }) |stretch| {
            var best_score: f64 = -1;
            var best_center: Point = p;
            for (0..n_dirs) |k| {
                const angle = -pi / 4.0 + 2 * pi * @as(f64, @floatFromInt(k)) / n_dirs;
                var score: f64 = pi;
                for (blockers.items) |b| {
                    var d = @abs(angle - b);
                    d = @mod(d, 2 * pi);
                    if (d > pi) d = 2 * pi - d;
                    score = @min(score, d);
                }
                const dir: Point = .{ .x = libm.cos(angle), .y = libm.sin(angle) };
                // Out to where the box just clears the atom, in that direction.
                const reach = near * stretch + @abs(dir.x) * half_w + @abs(dir.y) * half_h;
                const center = p.add(dir.scale(reach));
                if (fallback == null or (stretch == 1.0 and score > fallback_score + 1e-9)) {
                    fallback = center;
                    fallback_score = score;
                }
                if (score > best_score + 1e-9 and self.clear(Box.around(center, half_w, half_h))) {
                    best_score = score;
                    best_center = center;
                }
            }
            if (best_score >= 0) {
                try self.addNote(text, best_center, false);
                return;
            }
        }
        try self.addNote(text, fallback.?, false);
    }

    /// Puts `text` beside bond `bi`, on the side with room.
    fn placeBondNote(self: *Drawing, bi: BondIdx, text: []const u8) Allocator.Error!void {
        const bond = self.mol.bonds.items[bi];
        const a = self.pos[bond.begin];
        const b = self.pos[bond.end];
        const n = b.sub(a).unit().normal();
        const size = self.noteFont();
        const half_w = textWidth(text, size) / 2 + size * 0.1;
        const half_h = size * 0.55;
        // The second line of a double bond lies on one side; start on the
        // other.
        var first: f64 = 1;
        if (try self.ringSide(bi)) |side| {
            first = -side;
        } else if (try self.doubleBondSide(bi)) |side| first = -side;
        const distances = [_]f64{ 0.16, 0.24, 0.36, 0.5 };
        const along = [_]f64{ 0.5, 0.35, 0.65 };
        var fallback: ?Point = null;
        for (distances) |extra| {
            for (along) |t| {
                for ([_]f64{ first, -first }) |side| {
                    const reach = self.options.bond_length * extra + @abs(n.x) * half_w + @abs(n.y) * half_h;
                    const center = a.add(b.sub(a).scale(t)).add(n.scale(side * reach));
                    if (fallback == null) fallback = center;
                    if (self.clear(Box.around(center, half_w, half_h))) {
                        try self.addNote(text, center, true);
                        return;
                    }
                }
            }
        }
        try self.addNote(text, fallback.?, true);
    }

    fn drawNotes(self: *Drawing, color: []const u8) Allocator.Error!void {
        if (self.notes.items.len == 0) return;
        try self.print("<g font-family=\"Helvetica, Arial, sans-serif\" font-size=\"{d:.1}\" text-anchor=\"middle\" fill=\"", .{self.noteFont()});
        try self.escaped(color);
        try self.out.appendSlice(self.arena, "\">\n");
        for ([_]bool{ false, true }) |bonds| {
            var any = false;
            for (self.notes.items) |note| {
                if (note.bond != bonds) continue;
                if (!any and bonds) try self.out.appendSlice(self.arena, "<g font-style=\"italic\">\n");
                any = true;
                try self.print("<text x=\"{d:.2}\" y=\"{d:.2}\">", .{ note.center.x, note.center.y + self.noteFont() * 0.35 });
                try self.escaped(note.text);
                try self.out.appendSlice(self.arena, "</text>\n");
            }
            if (any and bonds) try self.out.appendSlice(self.arena, "</g>\n");
        }
        try self.out.appendSlice(self.arena, "</g>\n");
    }
};

/// Text written through `print` with `{f}`, escaped as `appendEscaped`
/// escapes it: every option text (a colour) goes into the drawing this way,
/// so that no value can close an attribute.
const Escaped = struct {
    text: []const u8,

    pub fn format(self: Escaped, w: *std.Io.Writer) std.Io.Writer.Error!void {
        var i: usize = 0;
        while (i < self.text.len) {
            const p = escapedPiece(self.text, i);
            try w.writeAll(p.out);
            i += p.len;
        }
    }
};

fn esc(text: []const u8) Escaped {
    return .{ .text = text };
}

fn appendEscaped(arena: Allocator, out: *std.ArrayList(u8), text: []const u8) Allocator.Error!void {
    var i: usize = 0;
    while (i < text.len) {
        const p = escapedPiece(text, i);
        try out.appendSlice(arena, p.out);
        i += p.len;
    }
}

/// What the text at `i` becomes in the drawing, and how many bytes of it
/// that takes: the markup characters as entities, and a character XML does
/// not allow (a control character other than tab, line feed and carriage
/// return, U+FFFE, U+FFFF) or a byte that is not UTF-8 as U+FFFD, so that a
/// name read from a file cannot make the drawing malformed.
fn escapedPiece(text: []const u8, i: usize) struct { out: []const u8, len: usize } {
    const replacement = "\u{FFFD}";
    const c = text[i];
    switch (c) {
        '&' => return .{ .out = "&amp;", .len = 1 },
        '<' => return .{ .out = "&lt;", .len = 1 },
        '>' => return .{ .out = "&gt;", .len = 1 },
        '"' => return .{ .out = "&quot;", .len = 1 },
        '\t', '\n', '\r' => return .{ .out = text[i .. i + 1], .len = 1 },
        else => {},
    }
    if (c < 0x20) return .{ .out = replacement, .len = 1 };
    if (c < 0x80) return .{ .out = text[i .. i + 1], .len = 1 };
    const n = std.unicode.utf8ByteSequenceLength(c) catch return .{ .out = replacement, .len = 1 };
    if (i + n > text.len) return .{ .out = replacement, .len = 1 };
    const cp = std.unicode.utf8Decode(text[i .. i + n]) catch return .{ .out = replacement, .len = 1 };
    if (cp == 0xFFFE or cp == 0xFFFF) return .{ .out = replacement, .len = n };
    return .{ .out = text[i .. i + n], .len = n };
}

test "text that XML does not allow is replaced" {
    var buf: [128]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try w.print("{f}", .{esc("a\x01b\xffc<\u{e9}\t\u{FFFF}\xe2\x82")});
    try std.testing.expectEqualStrings("a\u{FFFD}b\u{FFFD}c&lt;\u{e9}\t\u{FFFD}\u{FFFD}\u{FFFD}", w.buffered());

    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    var out: std.ArrayList(u8) = .empty;
    try appendEscaped(arena_state.allocator(), &out, "x\x00\"&y");
    try std.testing.expectEqualStrings("x\u{FFFD}&quot;&amp;y", out.items);
}

/// Width of `text` at font size `size`, roughly.
fn textWidth(text: []const u8, size: f64) f64 {
    const chars = std.unicode.utf8CountCodepoints(text) catch text.len;
    return @as(f64, @floatFromInt(chars)) * size * 0.6;
}

const Extent = struct { left: f64, right: f64, up: f64, down: f64 };

/// How far a label reaches from its atom, in each direction.
fn labelExtent(l: Label, font: f64) Extent {
    const extra = font * 0.62 * (@as(f64, @floatFromInt(l.symbol.len)) / 2 +
        @as(f64, if (l.hydrogens > 1) 1.6 else if (l.hydrogens == 1) 1 else 0) +
        @as(f64, if (l.charge != 0 or l.radicals != 0) 1.2 else 0) +
        @as(f64, if (l.isotope != 0) 1.4 else 0));
    const near = font * 0.62 * @as(f64, @floatFromInt(l.symbol.len)) / 2 + font * (if (l.isotope != 0) @as(f64, 1.0) else 0.1);
    return .{
        .left = if (l.hydrogens_left) extra else near,
        .right = if (l.hydrogens_left) near + font * 0.8 else extra,
        .up = font * (if (l.atom_map != 0) @as(f64, 1.4) else 0.75),
        .down = font * 0.6,
    };
}

fn makeLabel(mol: *const Mol, pos: []const Point, atom: AtomIdx, options: Options, font: f64) ?Label {
    const a = mol.atoms.items[atom];
    const degree = mol.degree(atom);
    const atom_map: u32 = if (options.atom_map_numbers) a.atom_map else 0;
    const custom: ?[]const u8 = if (atom < options.atom_labels.len) options.atom_labels[atom] else null;
    const plain_carbon = a.atomic_num == 6 and a.formal_charge == 0 and a.isotope == 0 and
        a.radical_electrons == 0 and atom_map == 0;
    if (custom == null) {
        if (plain_carbon and degree >= 2) return null;
        if (plain_carbon and degree == 1 and !options.label_terminal_carbons) return null;
    }

    // Hydrogens go to the side the bonds do not come from.
    var pull: f64 = 0;
    for (mol.bondsOf(atom)) |bi| pull += pos[mol.neighbor(atom, bi)].x - pos[atom].x;
    // A dummy atom with a label (an abbreviation) shows the label.
    const alias: ?[]const u8 = custom orelse if (a.atomic_num == 0) mol.atomLabel(atom) else null;
    const symbol: []const u8 = alias orelse if (a.atomic_num == 0) "*" else element.symbol(a.atomic_num);
    const color = if (options.element_colors) elementColor(a.atomic_num) orelse options.color else options.color;
    if (alias != null) return .{
        .symbol = symbol,
        .hydrogens = 0,
        .charge = 0,
        .isotope = 0,
        .radicals = 0,
        .atom_map = atom_map,
        .hydrogens_left = false,
        .color = color,
        .radius = font * @as(f64, if (symbol.len > 2) 0.31 * @as(f64, @floatFromInt(symbol.len)) + 0.1 else if (symbol.len > 1) 0.78 else 0.58),
    };
    return .{
        .symbol = symbol,
        .hydrogens = a.totalHs(),
        .charge = a.formal_charge,
        .isotope = a.isotope,
        .radicals = a.radical_electrons,
        .atom_map = atom_map,
        // On its own, a chalcogen or halogen is written hydrogen first (HCl,
        // H2O), anything else hydrogen last (NH3, CH4).
        .hydrogens_left = if (degree == 0) hydrogenFirst(a.atomic_num) else pull > font * 0.1,
        .color = color,
        .radius = font * @as(f64, if (symbol.len > 1) 0.78 else 0.58),
    };
}

fn hydrogenFirst(atomic_num: u8) bool {
    return switch (atomic_num) {
        8, 16, 34, 52, 9, 17, 35, 53 => true,
        else => false,
    };
}

/// The bond a wavy line is drawn on for an unspecified stereocentre: a
/// single bond to the smallest substituent, outside rings when possible.
fn wavyBond(mol: *Mol, atom: AtomIdx, wedges: []const Wedge) Allocator.Error!?BondIdx {
    const info = try mol.ringInfo();
    var best: ?BondIdx = null;
    var best_cost: u32 = std.math.maxInt(u32);
    for (mol.bondsOf(atom)) |bi| {
        const b = mol.bonds.items[bi];
        if (b.order != .single or wedges[bi] != .none) continue;
        var cost: u32 = 10 * mol.degree(b.other(atom));
        if (info.isBondInRing(bi)) cost += 100;
        if (cost < best_cost) {
            best_cost = cost;
            best = bi;
        }
    }
    return best;
}

/// A drawing before it is wrapped into an `<svg>` element.
pub const Rendered = struct {
    /// Everything that goes inside the element.
    body: []const u8,
    /// Size of the content, in pixels at the requested bond length.
    width: f64,
    height: f64,
    /// `viewBox` of the element and the size it is displayed at. They are
    /// the content's size unless the options fix a size.
    view: [4]f64,
    out_width: f64,
    out_height: f64,
    explicit: bool,
    /// With a fixed size: the height of the band under the drawing that the
    /// legend is written in, the legend, and what the composer needs to
    /// write it (`emitFixed`). Not part of `body`.
    band: f64 = 0,
    legend: ?[]const u8 = null,
    legend_font: f64 = 0,
    color: []const u8 = "",
    background: ?[]const u8 = null,
    /// Where notes were placed and the bond lines, in the coordinates of
    /// the content; they allow checking that nothing is written over a bond.
    note_boxes: []const Box,
    segments: []const Segment,
};

/// Draws the molecule; everything is allocated from `arena`.
pub fn render(arena: Allocator, given: *Mol, options: Options) Allocator.Error!Rendered {
    // A drawing needs 2D positions; a 3D geometry is not one.
    var mol = given;
    if ((given.coords == null or given.coords_3d) and given.numAtoms() > 0) {
        const drawn = try arena.create(Mol);
        drawn.* = try given.clone(arena);
        _ = try depict.compute2DCoords(arena, drawn, .{});
        mol = drawn;
    }
    const n_atoms = mol.numAtoms();
    const n_bonds = mol.numBonds();

    const kekule = try arena.create(Mol);
    kekule.* = try mol.clone(arena);
    valence.update(kekule, false, null) catch {};
    var has_aromatic = false;
    for (kekule.bonds.items) |b| has_aromatic = has_aromatic or b.order == .aromatic;
    if (has_aromatic) {
        const info = try kekule.ringInfo();
        kekulize.kekulize(arena, kekule, info) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            // Aromatic bonds no Kekule structure fits stay, and are dashed.
            error.CannotKekulize, error.AromaticOutsideRing => kekule.* = try mol.clone(arena),
        };
    }

    const wedges = try arena.alloc(Wedge, n_bonds);
    @memset(wedges, .none);
    const reversed = try arena.alloc(bool, n_bonds);
    @memset(reversed, false);
    var chiral = false;
    for (mol.atoms.items) |a| chiral = chiral or a.chiral_tag != .none;
    if (chiral and mol.coords != null) _ = try coord_stereo.wedgesFromChiralTags(mol, wedges, reversed);
    // Atropisomers: a wedge next to the bond, chosen on the Kekule
    // structure drawn so that it sits on a single bond (as in Molfiles).
    if (mol.coords != null and atrop.hasAny(mol)) _ = coord_stereo.wedgesFromAtropisomers(kekule, wedges, reversed, true, null);

    // Wavy bonds on stereocentres that are marked as unknown.
    if (options.wavy_atoms.len != 0 or options.wavy_unspecified) {
        const flags = try arena.alloc(bool, n_atoms);
        @memset(flags, false);
        if (options.wavy_unspecified) try stereo.unspecifiedCenters(arena, mol, flags);
        for (options.wavy_atoms) |atom| {
            if (atom < n_atoms) flags[atom] = true;
        }
        for (flags, 0..) |on, i| {
            if (!on or mol.atoms.items[i].chiral_tag != .none) continue;
            const bi = try wavyBond(mol, @intCast(i), wedges) orelse continue;
            wedges[bi] = .either;
            reversed[bi] = mol.bonds.items[bi].end == i;
        }
    }

    // Scale so that the typical bond has the requested length; flip y,
    // which points down in SVG.
    const pos = try arena.alloc(Point, n_atoms);
    var scale: f64 = options.bond_length;
    if (mol.coords) |coords| {
        var total: f64 = 0;
        for (mol.bonds.items) |b| {
            const dx = coords[b.begin][0] - coords[b.end][0];
            const dy = coords[b.begin][1] - coords[b.end][1];
            total += @sqrt(dx * dx + dy * dy);
        }
        if (n_bonds > 0 and total > 1e-9) scale = options.bond_length * @as(f64, @floatFromInt(n_bonds)) / total;
        for (coords, pos) |c, *p| p.* = .{ .x = c[0] * scale, .y = -c[1] * scale };
    }

    const font = options.font_size orelse options.bond_length * 0.4;
    const stroke = options.line_width orelse options.bond_length * 0.045;
    const labels = try arena.alloc(?Label, n_atoms);
    for (labels, 0..) |*l, i| l.* = makeLabel(mol, pos, @intCast(i), options, font);

    var d: Drawing = .{
        .arena = arena,
        .options = options,
        .mol = mol,
        .kekule = kekule,
        .pos = pos,
        .labels = labels,
        .wedges = wedges,
        .reversed = reversed,
        .font = font,
        .stroke = stroke,
    };

    // Notes next to atoms and bonds.
    const want_notes = options.atom_indices or options.bond_indices or options.stereo_labels or
        options.stereo_group_labels or options.atom_notes.len != 0 or options.bond_notes.len != 0;
    if (want_notes) {
        for (0..n_bonds) |bi| {
            const bond = kekule.bonds.items[bi];
            const main = segmentOf(&d, bond.begin, bond.end);
            try d.segments.append(arena, main);
            // The other lines of a multiple bond.
            const extra: f64 = switch (bond.order) {
                .double, .aromatic => if (try d.doubleBondSide(@intCast(bi))) |side| side * options.bond_length * 0.12 * 1.6 else 0,
                .triple, .quadruple => options.bond_length * 0.12 * 1.5,
                else => 0,
            };
            if (extra != 0) {
                const n = (Point{ .x = main.b[0] - main.a[0], .y = main.b[1] - main.a[1] }).unit().normal().scale(extra);
                try d.segments.append(arena, .{ .a = .{ main.a[0] + n.x, main.a[1] + n.y }, .b = .{ main.b[0] + n.x, main.b[1] + n.y } });
                if (bond.order == .triple or bond.order == .quadruple) {
                    try d.segments.append(arena, .{ .a = .{ main.a[0] - n.x, main.a[1] - n.y }, .b = .{ main.b[0] - n.x, main.b[1] - n.y } });
                }
            }
        }
        try placeNotes(&d, mol);
    }

    // Bounding box: the atoms, plus room for the labels.
    var min: Point = .{ .x = 0, .y = 0 };
    var max: Point = .{ .x = 0, .y = 0 };
    for (pos, labels, 0..) |p, label, i| {
        var left: f64 = 0;
        var right: f64 = 0;
        var up: f64 = 0;
        var down: f64 = 0;
        if (label) |l| {
            const e = labelExtent(l, font);
            left = e.left;
            right = e.right;
            up = e.up;
            down = e.down;
        }
        const lo: Point = .{ .x = p.x - left, .y = p.y - up };
        const hi: Point = .{ .x = p.x + right, .y = p.y + down };
        if (i == 0) {
            min = lo;
            max = hi;
        } else {
            min = .{ .x = @min(min.x, lo.x), .y = @min(min.y, lo.y) };
            max = .{ .x = @max(max.x, hi.x), .y = @max(max.y, hi.y) };
        }
    }
    for (d.note_boxes.items) |box| {
        min = .{ .x = @min(min.x, box.x0), .y = @min(min.y, box.y0) };
        max = .{ .x = @max(max.x, box.x1), .y = @max(max.y, box.y1) };
    }
    for (options.atom_highlights) |h| {
        if (h.atom >= n_atoms) continue;
        const r = (h.radius orelse 0.22) * options.bond_length;
        min = .{ .x = @min(min.x, pos[h.atom].x - r), .y = @min(min.y, pos[h.atom].y - r) };
        max = .{ .x = @max(max.x, pos[h.atom].x + r), .y = @max(max.y, pos[h.atom].y + r) };
    }
    const pad = options.padding;
    var width = max.x - min.x + 2 * pad;
    var height = max.y - min.y + 2 * pad;

    // A legend widens the drawing if it has to, and adds a line below.
    const legend_font = options.legend_font_size orelse options.bond_length * 0.42;
    var shift_x: f64 = 0;
    var legend_y: f64 = 0;
    const fixed_size = options.width != null or options.height != null;
    // With a fixed size the legend is a band of its own below the drawing,
    // in the units of the image, so that its text stays the same size
    // whatever the drawing is scaled by.
    const band: f64 = if (fixed_size and options.legend != null) legend_font * 1.5 else 0;
    if (options.legend) |text| if (!fixed_size) {
        const text_width = textWidth(text, legend_font) + 2 * pad;
        if (text_width > width) {
            shift_x = (text_width - width) / 2;
            width = text_width;
        }
        legend_y = height + legend_font * 0.9 - pad * 0.5;
        height += legend_font * 1.2;
    };

    const dx = -min.x + pad + shift_x;
    const dy = -min.y + pad;
    for (pos) |*p| p.* = .{ .x = p.x + dx, .y = p.y + dy };
    for (d.notes.items) |*note| note.center = .{ .x = note.center.x + dx, .y = note.center.y + dy };
    for (d.note_boxes.items) |*b| b.* = .{ .x0 = b.x0 + dx, .y0 = b.y0 + dy, .x1 = b.x1 + dx, .y1 = b.y1 + dy };
    for (d.segments.items) |*s| s.* = .{ .a = .{ s.a[0] + dx, s.a[1] + dy }, .b = .{ s.b[0] + dx, s.b[1] + dy } };

    // The size of the element and what it shows.
    const fit = fitView(width, height, options.width, if (options.height) |h| @max(h - band, 1) else null, options.scale_up);
    const view = fit.view;
    const out_width = fit.out_width;
    const out_height = fit.out_height;
    const explicit = fit.explicit;

    if (options.background) |fill| {
        if (!explicit) try d.print("<rect width=\"100%\" height=\"100%\" fill=\"{f}\"/>\n", .{esc(fill)});
    }

    if (options.highlight_atoms.len != 0) {
        const marked = try arena.alloc(bool, n_atoms);
        @memset(marked, false);
        for (options.highlight_atoms) |atom| {
            if (atom < n_atoms) marked[atom] = true;
        }
        try d.print("<g stroke=\"{f}\" fill=\"{f}\" stroke-width=\"{d:.2}\" stroke-linecap=\"round\">\n", .{
            esc(options.highlight_color), esc(options.highlight_color), options.bond_length * 0.36,
        });
        for (mol.bonds.items) |b| {
            if (marked[b.begin] and marked[b.end]) try d.line(pos[b.begin], pos[b.end], "");
        }
        for (pos, marked) |p, on| {
            if (on) try d.print("<circle cx=\"{d:.2}\" cy=\"{d:.2}\" r=\"{d:.2}\" stroke=\"none\"/>\n", .{ p.x, p.y, options.bond_length * 0.22 });
        }
        try d.out.appendSlice(arena, "</g>\n");
    }

    if (options.bond_highlights.len != 0 or options.atom_highlights.len != 0) {
        try d.out.appendSlice(arena, "<g stroke-linecap=\"round\">\n");
        for (options.bond_highlights) |h| {
            if (h.bond >= n_bonds) continue;
            const b = mol.bonds.items[h.bond];
            try d.out.appendSlice(arena, "<line x1=\"");
            try d.print("{d:.2}\" y1=\"{d:.2}\" x2=\"{d:.2}\" y2=\"{d:.2}\" stroke=\"", .{ pos[b.begin].x, pos[b.begin].y, pos[b.end].x, pos[b.end].y });
            try d.escaped(h.color orelse options.highlight_color);
            try d.print("\" stroke-width=\"{d:.2}\"/>\n", .{(h.width orelse 0.36) * options.bond_length});
        }
        for (options.atom_highlights) |h| {
            if (h.atom >= n_atoms) continue;
            try d.print("<circle cx=\"{d:.2}\" cy=\"{d:.2}\" r=\"{d:.2}\" fill=\"", .{ pos[h.atom].x, pos[h.atom].y, (h.radius orelse 0.22) * options.bond_length });
            try d.escaped(h.color orelse options.highlight_color);
            try d.out.appendSlice(arena, "\"/>\n");
        }
        try d.out.appendSlice(arena, "</g>\n");
    }

    try d.print("<g stroke=\"{f}\" fill=\"{f}\" stroke-width=\"{d:.2}\" stroke-linecap=\"round\">\n", .{ esc(options.color), esc(options.color), stroke });
    for (0..n_bonds) |bi| try d.drawBond(@intCast(bi));
    try d.out.appendSlice(arena, "</g>\n");

    try d.print("<g font-family=\"Helvetica, Arial, sans-serif\" font-size=\"{d:.1}\">\n", .{font});
    for (0..n_atoms) |i| try d.drawLabel(@intCast(i));
    try d.out.appendSlice(arena, "</g>\n");

    try d.drawNotes(options.note_color orelse if (options.element_colors) "#14919b" else options.color);

    if (options.legend) |text| if (!explicit) {
        try d.print("<text x=\"{d:.2}\" y=\"{d:.2}\" font-family=\"Helvetica, Arial, sans-serif\" font-size=\"{d:.1}\" text-anchor=\"middle\" fill=\"", .{
            width / 2, legend_y, legend_font,
        });
        try d.escaped(options.color);
        try d.out.appendSlice(arena, "\">");
        try d.escaped(text);
        try d.out.appendSlice(arena, "</text>\n");
    };

    return .{
        .body = d.out.items,
        .width = width,
        .height = height,
        .view = view,
        .out_width = out_width,
        .out_height = out_height,
        .explicit = explicit,
        .band = band,
        .legend = if (explicit) options.legend else null,
        .legend_font = legend_font,
        .color = options.color,
        .background = options.background,
        .note_boxes = d.note_boxes.items,
        .segments = d.segments.items,
    };
}

fn segmentOf(d: *const Drawing, a: AtomIdx, b: AtomIdx) Segment {
    const p = d.bondEnd(a, b);
    const q = d.bondEnd(b, a);
    return .{ .a = .{ p.x, p.y }, .b = .{ q.x, q.y } };
}

/// Builds the text next to each atom and bond and places it.
fn placeNotes(d: *Drawing, mol: *Mol) Allocator.Error!void {
    const arena = d.arena;
    const options = d.options;
    const n_atoms = mol.numAtoms();
    const n_bonds = mol.numBonds();

    var cip_labels: ?cip.Labels = null;
    if (options.stereo_labels) cip_labels = try cip.assign(arena, mol, .{});

    const atom_text = try arena.alloc(std.ArrayList(u8), n_atoms);
    for (atom_text) |*t| t.* = .empty;
    const bond_text = try arena.alloc(std.ArrayList(u8), n_bonds);
    for (bond_text) |*t| t.* = .empty;

    for (0..n_atoms) |i| {
        const t = &atom_text[i];
        if (options.atom_indices) try t.print(arena, "{d}", .{i});
        if (i < options.atom_notes.len) if (options.atom_notes[i]) |note| {
            if (t.items.len > 0) try t.append(arena, ' ');
            try t.appendSlice(arena, note);
        };
        if (cip_labels) |labels| {
            const label = labels.atoms[i];
            if (label != .none and label != .unknown) {
                if (t.items.len > 0) try t.append(arena, ' ');
                try t.print(arena, "({s})", .{label.text()});
            }
        }
    }
    if (options.stereo_group_labels) {
        var n_or: u32 = 0;
        var n_and: u32 = 0;
        for (mol.stereo_groups.items) |g| {
            var text: std.ArrayList(u8) = .empty;
            switch (g.kind) {
                .absolute => try text.appendSlice(arena, "abs"),
                .@"or" => {
                    n_or += 1;
                    try text.print(arena, "or{d}", .{if (g.id != 0) g.id else n_or});
                },
                .@"and" => {
                    n_and += 1;
                    try text.print(arena, "and{d}", .{if (g.id != 0) g.id else n_and});
                },
            }
            for (g.atoms) |atom| {
                if (atom >= n_atoms) continue;
                const t = &atom_text[atom];
                if (t.items.len > 0) try t.append(arena, ' ');
                try t.appendSlice(arena, text.items);
            }
        }
    }
    for (0..n_bonds) |i| {
        const t = &bond_text[i];
        if (options.bond_indices) try t.print(arena, "{d}", .{i});
        if (i < options.bond_notes.len) if (options.bond_notes[i]) |note| {
            if (t.items.len > 0) try t.append(arena, ' ');
            try t.appendSlice(arena, note);
        };
        if (cip_labels) |labels| {
            const label = labels.bonds[i];
            if (label != .none and label != .unknown) {
                if (t.items.len > 0) try t.append(arena, ' ');
                try t.appendSlice(arena, label.text());
            }
        }
    }

    for (atom_text, 0..) |t, i| {
        if (t.items.len > 0) try d.placeAtomNote(@intCast(i), t.items);
    }
    for (bond_text, 0..) |t, i| {
        if (t.items.len > 0) try d.placeBondNote(@intCast(i), t.items);
    }
}

/// Draws the molecule and returns the SVG text, owned by the caller.
pub fn write(allocator: Allocator, given: *Mol, options: Options) Allocator.Error![]u8 {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const r = try render(arena, given, options);
    var out: std.ArrayList(u8) = .empty;
    if (r.explicit) {
        const total = r.out_height + r.band;
        try out.print(arena, "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{d:.0}\" height=\"{d:.0}\" viewBox=\"0 0 {d:.0} {d:.0}\">\n", .{
            r.out_width, total, r.out_width, total,
        });
        if (r.background) |fill| try appendBackground(arena, &out, fill, .{ .view = .{ 0, 0, r.out_width, total }, .out_width = r.out_width, .out_height = total, .explicit = true });
        try emitFixed(arena, &out, r, 0, 0);
    } else {
        try out.print(arena, "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{d:.0}\" height=\"{d:.0}\" viewBox=\"0 0 {d:.2} {d:.2}\">\n", .{
            r.out_width, r.out_height, r.width, r.height,
        });
        try out.appendSlice(arena, r.body);
    }
    try out.appendSlice(arena, "</svg>\n");
    return allocator.dupe(u8, out.items);
}

// ---------------------------------------------------------------------------
// Grids, reactions and weight maps

/// Writes a drawing with a fixed size as a nested `<svg>` at (`x`, `y`) of
/// the image, and its legend under it.
fn emitFixed(arena: Allocator, out: *std.ArrayList(u8), r: Rendered, x: f64, y: f64) Allocator.Error!void {
    try out.print(arena, "<svg x=\"{d:.2}\" y=\"{d:.2}\" width=\"{d:.2}\" height=\"{d:.2}\" viewBox=\"{d:.2} {d:.2} {d:.2} {d:.2}\">\n", .{
        x, y, r.out_width, r.out_height, r.view[0], r.view[1], r.view[2], r.view[3],
    });
    try out.appendSlice(arena, r.body);
    try out.appendSlice(arena, "</svg>\n");
    if (r.legend) |text| {
        // Shrink a legend that does not fit.
        const font = @min(r.legend_font, r.out_width * 0.94 / @max(textWidth(text, 1), 1));
        try out.print(arena, "<text x=\"{d:.2}\" y=\"{d:.2}\" font-family=\"Helvetica, Arial, sans-serif\" font-size=\"{d:.1}\" text-anchor=\"middle\" fill=\"", .{
            x + r.out_width / 2, y + r.out_height + r.band * 0.68, font,
        });
        try appendEscaped(arena, out, r.color);
        try out.appendSlice(arena, "\">");
        try appendEscaped(arena, out, text);
        try out.appendSlice(arena, "</text>\n");
    }
}

const Fit = struct { view: [4]f64, out_width: f64, out_height: f64, explicit: bool };

/// The `viewBox` and element size for content of `width` x `height`.
fn fitView(width: f64, height: f64, fixed_width: ?f64, fixed_height: ?f64, scale_up: bool) Fit {
    if (fixed_width == null and fixed_height == null) {
        return .{ .view = .{ 0, 0, width, height }, .out_width = @ceil(width), .out_height = @ceil(height), .explicit = false };
    }
    var ow = fixed_width orelse 0;
    var oh = fixed_height orelse 0;
    if (fixed_width == null) ow = oh * width / height;
    if (fixed_height == null) oh = ow * height / width;
    var s = @min(ow / width, oh / height);
    if (!scale_up) s = @min(s, 1);
    const vw = ow / s;
    const vh = oh / s;
    return .{
        .view = .{ (width - vw) / 2, (height - vh) / 2, vw, vh },
        .out_width = @round(ow),
        .out_height = @round(oh),
        .explicit = true,
    };
}

fn appendBackground(arena: Allocator, out: *std.ArrayList(u8), fill: []const u8, f: Fit) Allocator.Error!void {
    try out.print(arena, "<rect x=\"{d:.2}\" y=\"{d:.2}\" width=\"{d:.2}\" height=\"{d:.2}\" fill=\"", .{ f.view[0], f.view[1], f.view[2], f.view[3] });
    try appendEscaped(arena, out, fill);
    try out.appendSlice(arena, "\"/>\n");
}

pub const GridOptions = struct {
    /// Molecules per row.
    columns: usize = 3,
    /// Size of one cell in pixels; every molecule is scaled to fit it.
    cell_width: f64 = 260,
    cell_height: f64 = 220,
    /// Text under each molecule (index = molecule; missing ones have none).
    legends: []const []const u8 = &.{},
    /// Atoms to highlight in each molecule (index = molecule).
    highlights: []const []const AtomIdx = &.{},
    /// `Options.atom_highlights` of each molecule (index = molecule).
    atom_highlights: []const []const AtomHighlight = &.{},
    /// Enlarge molecules that are smaller than their cell. Off draws them
    /// at their natural size (`draw.bond_length`), so that a methanol and a
    /// steroid in one grid have bonds of one length.
    scale_up: bool = false,
    /// Colour of a frame around every cell; null draws none.
    border: ?[]const u8 = null,
    /// Options of every drawing. `width`, `height`, `legend`,
    /// `highlight_atoms` and `background` are set per cell.
    draw: Options = .{},
    /// Fill behind the whole grid.
    background: ?[]const u8 = null,
};

/// Draws several molecules in rows and columns as one image (RDKit's
/// `MolsToGridImage`). The text is owned by the caller.
pub fn writeGrid(allocator: Allocator, mols: []const *Mol, options: GridOptions) Allocator.Error![]u8 {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const columns = @max(options.columns, 1);
    const rows = @max((mols.len + columns - 1) / columns, 1);
    const total_w = @as(f64, @floatFromInt(@min(columns, @max(mols.len, 1)))) * options.cell_width;
    const total_h = @as(f64, @floatFromInt(rows)) * options.cell_height;

    var out: std.ArrayList(u8) = .empty;
    try out.print(arena, "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{d:.0}\" height=\"{d:.0}\" viewBox=\"0 0 {d:.0} {d:.0}\">\n", .{ total_w, total_h, total_w, total_h });
    if (options.background) |fill| try appendBackground(arena, &out, fill, .{ .view = .{ 0, 0, total_w, total_h }, .out_width = total_w, .out_height = total_h, .explicit = true });

    for (mols, 0..) |m, i| {
        const x = @as(f64, @floatFromInt(i % columns)) * options.cell_width;
        const y = @as(f64, @floatFromInt(i / columns)) * options.cell_height;
        var cell = options.draw;
        cell.width = options.cell_width;
        cell.height = options.cell_height;
        cell.scale_up = options.scale_up;
        cell.background = null;
        cell.legend = if (i < options.legends.len) options.legends[i] else null;
        if (i < options.highlights.len) cell.highlight_atoms = options.highlights[i];
        if (i < options.atom_highlights.len) cell.atom_highlights = options.atom_highlights[i];
        const r = try render(arena, m, cell);
        try emitFixed(arena, &out, r, x, y);
        if (options.border) |color| {
            try out.print(arena, "<rect x=\"{d:.2}\" y=\"{d:.2}\" width=\"{d:.2}\" height=\"{d:.2}\" fill=\"none\" stroke-width=\"1\" stroke=\"", .{
                x + 0.5, y + 0.5, options.cell_width - 1, options.cell_height - 1,
            });
            try appendEscaped(arena, &out, color);
            try out.appendSlice(arena, "\" stroke-opacity=\"0.35\"/>\n");
        }
    }
    try out.appendSlice(arena, "</svg>\n");
    return allocator.dupe(u8, out.items);
}

pub const ReactionOptions = struct {
    /// Options of the molecules.
    draw: Options = .{},
    /// Show atom map numbers; they are what a reaction SMARTS uses to say
    /// which atom becomes which, and usually clutter a drawing.
    atom_map_numbers: bool = false,
    /// Length of the arrow in pixels; null makes it as long as the agents
    /// above it need, at least three bond lengths.
    arrow_length: ?f64 = null,
    /// Agents are drawn smaller than the reactants and products.
    agent_scale: f64 = 0.7,
    /// Fix the size of the image, as `Options.width` does.
    width: ?f64 = null,
    height: ?f64 = null,
    /// Text centred under the reaction.
    legend: ?[]const u8 = null,
};

const Placed = struct { r: Rendered, scale: f64, x: f64 = 0, y: f64 = 0 };

/// Draws a reaction: the reactants joined by plus signs, an arrow with the
/// agents above it, the products (RDKit's `ReactionToImage`). The molecules
/// are drawn with the bond length of `options.draw`, the agents smaller.
pub fn writeReaction(
    allocator: Allocator,
    reactants: []const *Mol,
    agents: []const *Mol,
    products: []const *Mol,
    options: ReactionOptions,
) Allocator.Error![]u8 {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var dopts = options.draw;
    dopts.atom_map_numbers = options.atom_map_numbers;
    dopts.width = null;
    dopts.height = null;
    dopts.legend = null;
    dopts.background = null;
    const bl = dopts.bond_length;

    const sides = [_][]const *Mol{ reactants, agents, products };
    var placed: [3][]Placed = undefined;
    for (sides, &placed, 0..) |mols, *list, k| {
        list.* = try arena.alloc(Placed, mols.len);
        for (mols, list.*) |m, *p| p.* = .{ .r = try render(arena, m, dopts), .scale = if (k == 1) options.agent_scale else 1 };
    }

    const plus_w = bl * 0.8;
    const arrow_gap = bl * 0.25;
    var side_h: f64 = 0;
    for ([_]usize{ 0, 2 }) |k| {
        for (placed[k]) |p| side_h = @max(side_h, p.r.height);
    }
    var agents_w: f64 = 0;
    var agents_h: f64 = 0;
    for (placed[1], 0..) |p, i| {
        agents_w += p.r.width * p.scale + if (i > 0) bl * 0.2 else 0;
        agents_h = @max(agents_h, p.r.height * p.scale);
    }
    const arrow_len = options.arrow_length orelse @max(3 * bl, agents_w + bl * 0.6);

    // Vertical: the arrow and the middle of every molecule on one line.
    const above = @max(side_h / 2, if (agents.len > 0) agents_h + bl * 0.15 else 0);
    const below = side_h / 2;
    const middle = above;

    var out: std.ArrayList(u8) = .empty;
    var plus_signs: std.ArrayList(Point) = .empty;
    var x: f64 = 0;
    // Reactants.
    for (placed[0], 0..) |*p, i| {
        if (i > 0) {
            try plus_signs.append(arena, .{ .x = x + plus_w / 2, .y = middle });
            x += plus_w;
        }
        p.x = x;
        p.y = middle - p.r.height / 2;
        x += p.r.width;
    }
    const arrow_x0 = x + arrow_gap;
    const arrow_x1 = arrow_x0 + arrow_len;
    x = arrow_x1 + arrow_gap;
    // Agents above the arrow, centred on it.
    var ax = arrow_x0 + (arrow_len - agents_w) / 2;
    for (placed[1]) |*p| {
        p.x = ax;
        p.y = middle - bl * 0.15 - p.r.height * p.scale;
        ax += p.r.width * p.scale + bl * 0.2;
    }
    for (placed[2], 0..) |*p, i| {
        if (i > 0) {
            try plus_signs.append(arena, .{ .x = x + plus_w / 2, .y = middle });
            x += plus_w;
        }
        p.x = x;
        p.y = middle - p.r.height / 2;
        x += p.r.width;
    }
    const width = @max(x, arrow_x1 + arrow_gap);
    var height = above + below;
    const legend_font = bl * 0.42;
    var legend_y: f64 = 0;
    if (options.legend != null) {
        legend_y = height + legend_font * 0.9 - dopts.padding * 0.5;
        height += legend_font * 1.2;
    }
    const fit = fitView(width, @max(height, 1), options.width, options.height, true);

    try out.print(arena, "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{d:.0}\" height=\"{d:.0}\" viewBox=\"{d:.2} {d:.2} {d:.2} {d:.2}\">\n", .{
        fit.out_width, fit.out_height, fit.view[0], fit.view[1], fit.view[2], fit.view[3],
    });
    if (dopts.background) |fill| try appendBackground(arena, &out, fill, fit);
    for (placed) |list| {
        for (list) |p| {
            try out.print(arena, "<svg x=\"{d:.2}\" y=\"{d:.2}\" width=\"{d:.2}\" height=\"{d:.2}\" viewBox=\"0 0 {d:.2} {d:.2}\">\n", .{
                p.x, p.y, p.r.width * p.scale, p.r.height * p.scale, p.r.width, p.r.height,
            });
            try out.appendSlice(arena, p.r.body);
            try out.appendSlice(arena, "</svg>\n");
        }
    }

    const stroke = (dopts.line_width orelse bl * 0.045) * 1.4;
    const head = bl * 0.3;
    try out.appendSlice(arena, "<g stroke=\"");
    try appendEscaped(arena, &out, dopts.color);
    try out.appendSlice(arena, "\" fill=\"");
    try appendEscaped(arena, &out, dopts.color);
    try out.print(arena, "\" stroke-width=\"{d:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\">\n", .{stroke});
    try out.print(arena, "<line x1=\"{d:.2}\" y1=\"{d:.2}\" x2=\"{d:.2}\" y2=\"{d:.2}\"/>\n", .{ arrow_x0, middle, arrow_x1 - head * 0.5, middle });
    try out.print(arena, "<polygon points=\"{d:.2},{d:.2} {d:.2},{d:.2} {d:.2},{d:.2}\"/>\n", .{
        arrow_x1,        middle,
        arrow_x1 - head, middle - head * 0.42,
        arrow_x1 - head, middle + head * 0.42,
    });
    try out.appendSlice(arena, "</g>\n");
    if (plus_signs.items.len > 0) {
        const plus_font = bl * 0.6;
        try out.print(arena, "<g font-family=\"Helvetica, Arial, sans-serif\" font-size=\"{d:.1}\" text-anchor=\"middle\" fill=\"", .{plus_font});
        try appendEscaped(arena, &out, dopts.color);
        try out.appendSlice(arena, "\">\n");
        for (plus_signs.items) |p| try out.print(arena, "<text x=\"{d:.2}\" y=\"{d:.2}\">+</text>\n", .{ p.x, p.y + plus_font * 0.35 });
        try out.appendSlice(arena, "</g>\n");
    }
    if (options.legend) |text| {
        try out.print(arena, "<text x=\"{d:.2}\" y=\"{d:.2}\" font-family=\"Helvetica, Arial, sans-serif\" font-size=\"{d:.1}\" text-anchor=\"middle\" fill=\"", .{ width / 2, legend_y, legend_font });
        try appendEscaped(arena, &out, dopts.color);
        try out.appendSlice(arena, "\">");
        try appendEscaped(arena, &out, text);
        try out.appendSlice(arena, "</text>\n");
    }
    try out.appendSlice(arena, "</svg>\n");
    return allocator.dupe(u8, out.items);
}

pub const WeightColors = struct {
    /// RGB of positive and of negative weights.
    positive: [3]u8 = .{ 224, 49, 49 },
    negative: [3]u8 = .{ 47, 111, 224 },
    /// Radius of the circle of the largest weight, in bond lengths.
    max_radius: f64 = 0.55,
    /// Weights below this fraction of the largest are not drawn.
    cutoff: f64 = 0.02,
};

/// Turns one weight per atom into highlights for `Options.atom_highlights`:
/// a translucent circle whose radius and opacity grow with the size of the
/// weight, red for positive and blue for negative ones, as in RDKit's
/// similarity maps (`SimilarityMaps.GetSimilarityMapFromWeights`, without
/// the contour plot). The result and the colour strings are allocated from
/// `arena`.
pub fn weightHighlights(arena: Allocator, weights: []const f64, colors: WeightColors) Allocator.Error![]AtomHighlight {
    var largest: f64 = 0;
    for (weights) |w| largest = @max(largest, @abs(w));
    var list: std.ArrayList(AtomHighlight) = .empty;
    if (largest <= 0) return list.items;
    for (weights, 0..) |w, i| {
        const f = @abs(w) / largest;
        if (f < colors.cutoff) continue;
        const rgb = if (w >= 0) colors.positive else colors.negative;
        const color = try std.fmt.allocPrint(arena, "rgba({d},{d},{d},{d:.2})", .{ rgb[0], rgb[1], rgb[2], 0.2 + 0.5 * f });
        try list.append(arena, .{ .atom = @intCast(i), .color = color, .radius = colors.max_radius * (0.35 + 0.65 * f) });
    }
    return list.items;
}

const testing = std.testing;
const root = @import("root.zig");

fn draw(smiles: []const u8, options: Options) ![]u8 {
    var mol = try root.parseSmiles(testing.allocator, smiles, .{});
    defer mol.deinit();
    return write(testing.allocator, &mol, options);
}

fn count(haystack: []const u8, needle: []const u8) usize {
    return std.mem.count(u8, haystack, needle);
}

test "a drawing has a line per bond line and a label per heteroatom" {
    const svg = try draw("CC(=O)Oc1ccccc1C(=O)O", .{});
    defer testing.allocator.free(svg);
    try testing.expect(std.mem.startsWith(u8, svg, "<svg xmlns=\"http://www.w3.org/2000/svg\""));
    try testing.expect(std.mem.endsWith(u8, svg, "</svg>\n"));
    // 13 bonds, five of them double (two C=O, three in the ring).
    try testing.expectEqual(@as(usize, 18), count(svg, "<line "));
    // Four oxygens, one of them with a hydrogen; no carbon is labelled.
    try testing.expectEqual(@as(usize, 4), count(svg, "<text "));
    try testing.expectEqual(@as(usize, 1), count(svg, ">OH<") + count(svg, ">HO<"));
    try testing.expectEqual(@as(usize, 0), count(svg, "NaN"));
}

test "the molecule is not changed, with or without coordinates" {
    var mol = try root.parseSmiles(testing.allocator, "C[C@H](N)C(=O)O", .{});
    defer mol.deinit();
    const svg = try write(testing.allocator, &mol, .{});
    defer testing.allocator.free(svg);
    try testing.expectEqual(@as(?[]mol_mod.Coord, null), mol.coords);
    // One stereocentre: one wedge, solid (a polygon) or hashed (extra lines).
    try testing.expect(count(svg, "<polygon ") == 1 or count(svg, "<line ") > 6);

    _ = try depict.compute2DCoords(testing.allocator, &mol, .{});
    const again = try write(testing.allocator, &mol, .{});
    defer testing.allocator.free(again);
    try testing.expectEqualStrings(svg, again);
}

test "labels carry hydrogens, charges, isotopes and radicals" {
    const svg = try draw("[NH3+]CC(=O)[O-].[13CH4].[CH3].[Na+]", .{});
    defer testing.allocator.free(svg);
    try testing.expect(count(svg, "H<tspan") >= 2); // H3 and H4
    try testing.expect(count(svg, ">+</tspan>") == 2);
    try testing.expect(count(svg, "\u{2212}</tspan>") == 1);
    try testing.expect(count(svg, ">13</tspan>") == 1);
    try testing.expect(count(svg, "\u{2022}") == 1);
    try testing.expect(count(svg, ">Na<") == 1);

    const acid = try draw("Cl.O.N", .{});
    defer testing.allocator.free(acid);
    try testing.expect(count(acid, ">HCl<") == 1 and count(acid, ">NH<tspan") == 1);
    try testing.expect(count(acid, ">H<tspan") == 1); // H2O
}

test "options: monochrome, background, highlight, empty molecule" {
    const plain = try draw("CCO", .{ .element_colors = false, .color = "currentColor", .background = "#fff" });
    defer testing.allocator.free(plain);
    try testing.expectEqual(@as(usize, 0), count(plain, "#d6291f"));
    try testing.expect(count(plain, "<rect ") == 1);

    const marked = try draw("CCO", .{ .highlight_atoms = &.{ 1, 2 } });
    defer testing.allocator.free(marked);
    try testing.expectEqual(@as(usize, 2), count(marked, "<circle "));
    try testing.expectEqual(@as(usize, 3), count(marked, "<line ")); // one highlight, two bonds

    const empty = try draw("", .{});
    defer testing.allocator.free(empty);
    try testing.expect(std.mem.endsWith(u8, empty, "</svg>\n"));
}

test "colour options are escaped" {
    const bad = "\"/><script>alert(1)</script><x a=\"";
    const cases = [_]Options{
        .{ .color = bad, .element_colors = false },
        .{ .color = bad, .legend = "x" },
        .{ .background = bad },
        .{ .background = bad, .width = 200, .height = 100 },
        .{ .highlight_color = bad, .highlight_atoms = &.{ 0, 1 } },
        .{ .note_color = bad, .atom_indices = true },
    };
    for (cases) |o| {
        const svg = try draw("CC[OH:3]", o);
        defer testing.allocator.free(svg);
        try testing.expectEqual(@as(usize, 0), count(svg, "<script"));
        try testing.expect(count(svg, "&lt;script&gt;") > 0);
    }
}

test "every kind of bond can be drawn" {
    const svg = try draw("C#CC=C/C=C/N.[NH3]->[Cu].c1ccccc1", .{});
    defer testing.allocator.free(svg);
    try testing.expect(count(svg, "<polygon ") == 1); // the arrow head
    try testing.expectEqual(@as(usize, 0), count(svg, "NaN"));
}

// ---------------------------------------------------------------------------
// Tests of the additions

/// A small well-formedness check: tags nest, attribute values are quoted,
/// `&` starts an entity, and there is no stray `<` or `>` in the text.
fn wellFormed(text: []const u8) bool {
    var stack: [64][]const u8 = undefined;
    var depth: usize = 0;
    var roots: usize = 0;
    var i: usize = 0;
    while (i < text.len) {
        const c = text[i];
        if (c == '<') {
            const end = std.mem.indexOfScalarPos(u8, text, i, '>') orelse return false;
            const inner = text[i + 1 .. end];
            if (inner.len == 0) return false;
            if (std.mem.count(u8, inner, "\"") % 2 != 0) return false;
            if (inner[0] == '/') {
                if (depth == 0 or !std.mem.eql(u8, stack[depth - 1], inner[1..])) return false;
                depth -= 1;
            } else {
                const name_end = std.mem.indexOfAny(u8, inner, " /\n") orelse inner.len;
                if (name_end == 0) return false;
                if (inner[inner.len - 1] != '/') {
                    if (depth == stack.len) return false;
                    stack[depth] = inner[0..name_end];
                    depth += 1;
                }
                if (depth == 1 and inner[inner.len - 1] != '/') roots += 1;
            }
            i = end + 1;
        } else if (c == '>') {
            return false;
        } else if (c == '&') {
            const semi = std.mem.indexOfScalarPos(u8, text, i, ';') orelse return false;
            const entity = text[i .. semi + 1];
            const known = [_][]const u8{ "&amp;", "&lt;", "&gt;", "&quot;" };
            var ok = false;
            for (known) |k| ok = ok or std.mem.eql(u8, entity, k);
            if (!ok) return false;
            i = semi + 1;
        } else i += 1;
    }
    return depth == 0 and roots == 1 and std.mem.indexOf(u8, text, "NaN") == null and std.mem.indexOf(u8, text, "inf") == null;
}

test "the plain drawing of ethanol does not change" {
    const svg = try draw("CCO", .{});
    defer testing.allocator.free(svg);
    const expected =
        \\<svg xmlns="http://www.w3.org/2000/svg" width="104" height="55" viewBox="0 0 103.75 54.64">
        \\<g stroke="#1a1a1a" fill="#1a1a1a" stroke-width="1.62" stroke-linecap="round">
        \\<line x1="89.75" y1="32.00" x2="58.57" y2="14.00"/>
        \\<line x1="58.57" y1="14.00" x2="34.63" y2="27.82"/>
        \\</g>
        \\<g font-family="Helvetica, Arial, sans-serif" font-size="14.4">
        \\<text x="31.86" y="37.18" text-anchor="end" fill="#d6291f">HO</text>
        \\</g>
        \\</svg>
        \\
    ;
    try testing.expectEqualStrings(expected, svg);
    try testing.expect(wellFormed(svg));
}

test "every kind of drawing is well-formed XML" {
    const cases = [_]Options{
        .{},
        .{ .atom_indices = true, .bond_indices = true, .stereo_labels = true },
        .{ .legend = "a <b> & \"c\"", .width = 200, .height = 120, .background = "#fff" },
        .{ .atom_labels = &.{ null, "R<1>" }, .atom_notes = &.{ "x&y", null, "z" } },
        .{ .atom_highlights = &.{.{ .atom = 1, .color = "rgba(1,2,3,0.5)", .radius = 0.5 }}, .bond_highlights = &.{.{ .bond = 0 }} },
    };
    for (cases) |options| {
        const svg = try draw("C[C@H](O)C(=O)O[NH3+]", options);
        defer testing.allocator.free(svg);
        try testing.expect(wellFormed(svg));
    }
}

test "atom and bond notes: indices, custom text" {
    const svg = try draw("CC(=O)Oc1ccccc1C(=O)O", .{ .atom_indices = true });
    defer testing.allocator.free(svg);
    // 13 atoms, each with an index, and the four labels of the heteroatoms.
    try testing.expectEqual(@as(usize, 13 + 4), count(svg, "<text "));
    try testing.expect(count(svg, ">12</text>") == 1);

    const custom = try draw("CCO", .{ .atom_labels = &.{ "Me", null, "X" }, .atom_notes = &.{ null, "hub" } });
    defer testing.allocator.free(custom);
    try testing.expect(count(custom, ">Me<") == 1 and count(custom, ">X<") == 1 and count(custom, ">hub</text>") == 1);
}

test "notes keep clear of bonds and of each other" {
    const molecules = [_][]const u8{
        "CC(=O)Oc1ccccc1C(=O)O",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
        "C[C@]12CC[C@H]3[C@@H](CCc4cc(O)ccc34)[C@@H]1CC[C@@H]2O",
        "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O",
        "C1CCC2(CC1)CCCCC2",
        "O=C1CCCN1c1ccc(cc1)S(N)(=O)=O",
        "CC/C=C\\C/C=C/CCO",
    };
    for (molecules, 0..) |smiles, k| {
        const bonds_too = k < 3;
        var m = try root.parseSmiles(testing.allocator, smiles, .{});
        defer m.deinit();
        var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena_state.deinit();
        const r = try render(arena_state.allocator(), &m, .{ .atom_indices = true, .bond_indices = bonds_too, .stereo_labels = true });
        try testing.expect(r.note_boxes.len >= m.numAtoms());
        for (r.note_boxes, 0..) |box, i| {
            for (r.segments) |s| {
                const hit = box.hitsSegment(.{ .x = s.a[0], .y = s.a[1] }, .{ .x = s.b[0], .y = s.b[1] });
                if (hit) std.debug.print("note {d} of {s} is on a bond\n", .{ i, smiles });
                try testing.expect(!hit);
            }
            for (r.note_boxes[i + 1 ..], i + 1..) |other, j| {
                if (box.overlaps(other)) std.debug.print("notes {d} and {d} of {s} overlap\n", .{ i, j, smiles });
                try testing.expect(!box.overlaps(other));
            }
            // Inside the image.
            try testing.expect(box.x0 >= 0 and box.y0 >= 0 and box.x1 <= r.width and box.y1 <= r.height);
        }
    }
}

test "CIP and enhanced stereo labels" {
    const svg = try draw("C[C@H](N)C(=O)O", .{ .stereo_labels = true });
    defer testing.allocator.free(svg);
    try testing.expect(count(svg, ">(S)</text>") == 1);

    const alkene = try draw("C/C=C/C(=O)O.C/C=C\\C", .{ .stereo_labels = true });
    defer testing.allocator.free(alkene);
    try testing.expect(count(alkene, ">E</text>") == 1 and count(alkene, ">Z</text>") == 1);

    const groups = try draw("C[C@H](N)C[C@@H](C)O |o1:1,4|", .{ .stereo_group_labels = true });
    defer testing.allocator.free(groups);
    try testing.expectEqual(@as(usize, 2), count(groups, ">or1</text>"));
    const absolute = try draw("C[C@H](N)C[C@@H](C)O |a:1,&1:4|", .{ .stereo_group_labels = true });
    defer testing.allocator.free(absolute);
    try testing.expect(count(absolute, ">abs</text>") == 1 and count(absolute, ">and1</text>") == 1);
}

test "unspecified stereocentres can be drawn wavy" {
    const plain = try draw("CC(N)C(=O)O", .{});
    defer testing.allocator.free(plain);
    try testing.expectEqual(@as(usize, 0), count(plain, "<polyline"));
    const wavy = try draw("CC(N)C(=O)O", .{ .wavy_unspecified = true });
    defer testing.allocator.free(wavy);
    try testing.expectEqual(@as(usize, 1), count(wavy, "<polyline"));
    const marked = try draw("CC(N)C(=O)O", .{ .wavy_atoms = &.{1} });
    defer testing.allocator.free(marked);
    try testing.expectEqualStrings(wavy, marked);
    // A centre that is specified is not touched.
    const specified = try draw("C[C@H](N)C(=O)O", .{ .wavy_unspecified = true });
    defer testing.allocator.free(specified);
    try testing.expectEqual(@as(usize, 0), count(specified, "<polyline"));
}

test "highlights with their own colours and radii" {
    const svg = try draw("CCO", .{
        .atom_highlights = &.{
            .{ .atom = 0, .color = "#ff0000" },
            .{ .atom = 2, .color = "rgba(0,0,255,0.4)", .radius = 0.5 },
        },
        .bond_highlights = &.{.{ .bond = 1, .color = "#00ff00", .width = 0.5 }},
    });
    defer testing.allocator.free(svg);
    try testing.expectEqual(@as(usize, 2), count(svg, "<circle "));
    try testing.expect(count(svg, "fill=\"#ff0000\"") == 1 and count(svg, "rgba(0,0,255,0.4)") == 1);
    try testing.expect(count(svg, "stroke=\"#00ff00\" stroke-width=\"18.00\"") == 1);
    try testing.expect(wellFormed(svg));
}

test "a fixed size fits the drawing and a legend goes below it" {
    const svg = try draw("c1ccccc1CCCCCCCC", .{ .width = 300, .height = 100, .legend = "octylbenzene", .background = "#eee" });
    defer testing.allocator.free(svg);
    try testing.expect(std.mem.startsWith(u8, svg, "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"300\" height=\"100\" viewBox=\""));
    try testing.expect(count(svg, ">octylbenzene</text>") == 1);
    // The viewBox has the aspect ratio of the image.
    const start = std.mem.indexOf(u8, svg, "viewBox=\"").? + 9;
    const end = std.mem.indexOfScalarPos(u8, svg, start, '"').?;
    var it = std.mem.tokenizeScalar(u8, svg[start..end], ' ');
    _ = it.next();
    _ = it.next();
    const vw = try std.fmt.parseFloat(f64, it.next().?);
    const vh = try std.fmt.parseFloat(f64, it.next().?);
    try testing.expectApproxEqAbs(@as(f64, 3), vw / vh, 0.01);
    try testing.expect(wellFormed(svg));

    // One side given: the other follows from the aspect ratio.
    const wide = try draw("CCCCCCCCCC", .{ .width = 400 });
    defer testing.allocator.free(wide);
    try testing.expect(std.mem.indexOf(u8, wide, "width=\"400\"") != null);
}

test "a grid has a cell per molecule" {
    var a = try root.parseSmiles(testing.allocator, "CCO", .{});
    defer a.deinit();
    var b = try root.parseSmiles(testing.allocator, "c1ccccc1C(=O)O", .{});
    defer b.deinit();
    var c = try root.parseSmiles(testing.allocator, "C[C@H](N)C(=O)O", .{});
    defer c.deinit();
    const mols = [_]*Mol{ &a, &b, &c };
    const svg = try writeGrid(testing.allocator, &mols, .{
        .columns = 2,
        .cell_width = 200,
        .cell_height = 150,
        .legends = &.{ "ethanol", "benzoic acid <b>", "alanine" },
        .highlights = &.{ &.{ 0, 1 }, &.{}, &.{} },
        .border = "#888",
    });
    defer testing.allocator.free(svg);
    try testing.expect(wellFormed(svg));
    try testing.expect(std.mem.startsWith(u8, svg, "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"400\" height=\"300\" viewBox=\"0 0 400 300\">"));
    // The grid and one nested element per cell.
    try testing.expectEqual(@as(usize, 4), count(svg, "<svg "));
    try testing.expect(count(svg, ">ethanol</text>") == 1 and count(svg, ">benzoic acid &lt;b&gt;</text>") == 1);
    try testing.expectEqual(@as(usize, 3), count(svg, "<rect "));
    try testing.expect(count(svg, "x=\"200.00\" y=\"0.00\"") == 1 and count(svg, "x=\"0.00\" y=\"150.00\"") == 1);

    const empty = try writeGrid(testing.allocator, &.{}, .{});
    defer testing.allocator.free(empty);
    try testing.expect(wellFormed(empty));
}

test "a reaction has reactants, an arrow, agents and products" {
    var ms: [5]Mol = undefined;
    const smiles = [_][]const u8{ "CC(=O)O", "OCC", "[H+]", "CC(=O)OCC", "O" };
    for (&ms, smiles) |*m, s| m.* = try root.parseSmiles(testing.allocator, s, .{});
    defer for (&ms) |*m| m.deinit();
    const svg = try writeReaction(testing.allocator, &.{ &ms[0], &ms[1] }, &.{&ms[2]}, &.{ &ms[3], &ms[4] }, .{ .legend = "esterification" });
    defer testing.allocator.free(svg);
    try testing.expect(wellFormed(svg));
    // Five molecules, one arrow head, two plus signs, a legend.
    try testing.expectEqual(@as(usize, 6), count(svg, "<svg "));
    try testing.expectEqual(@as(usize, 1), count(svg, "<polygon points=\"")); // the arrow head
    try testing.expectEqual(@as(usize, 2), count(svg, ">+</text>"));
    try testing.expectEqual(@as(usize, 1), count(svg, ">esterification</text>"));

    // Reactants, then the arrow with its agent, then the products.
    var xs: [5]f64 = undefined;
    var pos: usize = 0;
    for (&xs) |*x| {
        const at = std.mem.indexOfPos(u8, svg, pos, "<svg x=\"").? + 8;
        const stop = std.mem.indexOfScalarPos(u8, svg, at, '"').?;
        x.* = try std.fmt.parseFloat(f64, svg[at..stop]);
        pos = stop;
    }
    try testing.expect(xs[0] < xs[1] and xs[1] < xs[3] and xs[3] < xs[4]);
    // The agent lies between the last reactant and the first product.
    try testing.expect(xs[2] > xs[1] and xs[2] < xs[3]);

    // No agents, one molecule each side.
    const simple = try writeReaction(testing.allocator, &.{&ms[0]}, &.{}, &.{&ms[3]}, .{ .width = 400, .height = 100 });
    defer testing.allocator.free(simple);
    try testing.expect(wellFormed(simple));
    try testing.expectEqual(@as(usize, 0), count(simple, ">+</text>"));
}

test "weights become circles that grow with the weight" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const h = try weightHighlights(arena, &.{ 0.5, -1.0, 0.001, 0 }, .{});
    try testing.expectEqual(@as(usize, 2), h.len);
    try testing.expect(h[1].radius.? > h[0].radius.?);
    try testing.expect(std.mem.startsWith(u8, h[0].color.?, "rgba(224,49,49,"));
    try testing.expect(std.mem.startsWith(u8, h[1].color.?, "rgba(47,111,224,"));
    const none = try weightHighlights(arena, &.{ 0, 0 }, .{});
    try testing.expectEqual(@as(usize, 0), none.len);
}

test "atropisomers are drawn with a wedge" {
    const plain = try draw("CC(=O)N(CC)c1c(C)cccc1Cl", .{});
    defer testing.allocator.free(plain);
    const up = try draw("CC(=O)N(CC)c1c(C)cccc1Cl |wU:6.6|", .{});
    defer testing.allocator.free(up);
    const down = try draw("CC(=O)N(CC)c1c(C)cccc1Cl |wD:6.6|", .{});
    defer testing.allocator.free(down);
    // No wedge without the mark; one wedge (solid, or hashed lines) with
    // it, the two configurations drawn differently.
    try testing.expectEqual(@as(usize, 0), count(plain, "<polygon "));
    for ([_][]const u8{ up, down }) |svg| {
        try testing.expect(count(svg, "<polygon ") == 1 or count(svg, "<line ") > count(plain, "<line "));
        try testing.expect(wellFormed(svg));
    }
    try testing.expect(!std.mem.eql(u8, up, down));
}
