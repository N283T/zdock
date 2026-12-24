//! EState: atom-type E-state counts, sums, maxima and minima (Hall and Kier,
//! JCICS 35 (1995) 1039), with RDKit's atom-type SMARTS
//! (`rdkit.Chem.EState.AtomTypes`) and E-state indices (`EStateIndices`).

const std = @import("std");
const ctx_mod = @import("context.zig");
const moe = @import("moe.zig");
const substructure = @import("../substructure.zig");

const Context = ctx_mod.Context;
const Value = ctx_mod.Value;
const Family = ctx_mod.Family;
const Error = ctx_mod.Error;

pub const AtomType = struct { name: []const u8, smarts: []const u8 };

/// `AtomTypes._rawD`, in RDKit's (and mordred's) order.
pub const atom_types = [_]AtomType{
    .{ .name = "sLi", .smarts = "[LiD1]-*" },
    .{ .name = "ssBe", .smarts = "[BeD2](-*)-*" },
    .{ .name = "ssssBe", .smarts = "[BeD4](-*)(-*)(-*)-*" },
    .{ .name = "ssBH", .smarts = "[BD2H](-*)-*" },
    .{ .name = "sssB", .smarts = "[BD3](-*)(-*)-*" },
    .{ .name = "ssssB", .smarts = "[BD4](-*)(-*)(-*)-*" },
    .{ .name = "sCH3", .smarts = "[CD1H3]-*" },
    .{ .name = "dCH2", .smarts = "[CD1H2]=*" },
    .{ .name = "ssCH2", .smarts = "[CD2H2](-*)-*" },
    .{ .name = "tCH", .smarts = "[CD1H]#*" },
    .{ .name = "dsCH", .smarts = "[CD2H](=*)-*" },
    .{ .name = "aaCH", .smarts = "[C,c;D2H](:*):*" },
    .{ .name = "sssCH", .smarts = "[CD3H](-*)(-*)-*" },
    .{ .name = "ddC", .smarts = "[CD2H0](=*)=*" },
    .{ .name = "tsC", .smarts = "[CD2H0](#*)-*" },
    .{ .name = "dssC", .smarts = "[CD3H0](=*)(-*)-*" },
    .{ .name = "aasC", .smarts = "[C,c;D3H0](:*)(:*)-*" },
    .{ .name = "aaaC", .smarts = "[C,c;D3H0](:*)(:*):*" },
    .{ .name = "ssssC", .smarts = "[CD4H0](-*)(-*)(-*)-*" },
    .{ .name = "sNH3", .smarts = "[ND1H3]-*" },
    .{ .name = "sNH2", .smarts = "[ND1H2]-*" },
    .{ .name = "ssNH2", .smarts = "[ND2H2](-*)-*" },
    .{ .name = "dNH", .smarts = "[ND1H]=*" },
    .{ .name = "ssNH", .smarts = "[ND2H](-*)-*" },
    .{ .name = "aaNH", .smarts = "[N,nD2H](:*):*" },
    .{ .name = "tN", .smarts = "[ND1H0]#*" },
    .{ .name = "sssNH", .smarts = "[ND3H](-*)(-*)-*" },
    .{ .name = "dsN", .smarts = "[ND2H0](=*)-*" },
    .{ .name = "aaN", .smarts = "[N,nD2H0](:*):*" },
    .{ .name = "sssN", .smarts = "[ND3H0](-*)(-*)-*" },
    .{ .name = "ddsN", .smarts = "[ND3H0](~[OD1H0])(~[OD1H0])-,:*" },
    .{ .name = "aasN", .smarts = "[N,nD3H0](:*)(:*)-,:*" },
    .{ .name = "ssssN", .smarts = "[ND4H0](-*)(-*)(-*)-*" },
    .{ .name = "sOH", .smarts = "[OD1H]-*" },
    .{ .name = "dO", .smarts = "[OD1H0]=*" },
    .{ .name = "ssO", .smarts = "[OD2H0](-*)-*" },
    .{ .name = "aaO", .smarts = "[O,oD2H0](:*):*" },
    .{ .name = "sF", .smarts = "[FD1]-*" },
    .{ .name = "sSiH3", .smarts = "[SiD1H3]-*" },
    .{ .name = "ssSiH2", .smarts = "[SiD2H2](-*)-*" },
    .{ .name = "sssSiH", .smarts = "[SiD3H1](-*)(-*)-*" },
    .{ .name = "ssssSi", .smarts = "[SiD4H0](-*)(-*)(-*)-*" },
    .{ .name = "sPH2", .smarts = "[PD1H2]-*" },
    .{ .name = "ssPH", .smarts = "[PD2H1](-*)-*" },
    .{ .name = "sssP", .smarts = "[PD3H0](-*)(-*)-*" },
    .{ .name = "dsssP", .smarts = "[PD4H0](=*)(-*)(-*)-*" },
    .{ .name = "sssssP", .smarts = "[PD5H0](-*)(-*)(-*)(-*)-*" },
    .{ .name = "sSH", .smarts = "[SD1H1]-*" },
    .{ .name = "dS", .smarts = "[SD1H0]=*" },
    .{ .name = "ssS", .smarts = "[SD2H0](-*)-*" },
    .{ .name = "aaS", .smarts = "[S,sD2H0](:*):*" },
    .{ .name = "dssS", .smarts = "[SD3H0](=*)(-*)-*" },
    .{ .name = "ddssS", .smarts = "[SD4H0](~[OD1H0])(~[OD1H0])(-*)-*" },
    .{ .name = "sCl", .smarts = "[ClD1]-*" },
    .{ .name = "sGeH3", .smarts = "[GeD1H3](-*)" },
    .{ .name = "ssGeH2", .smarts = "[GeD2H2](-*)-*" },
    .{ .name = "sssGeH", .smarts = "[GeD3H1](-*)(-*)-*" },
    .{ .name = "ssssGe", .smarts = "[GeD4H0](-*)(-*)(-*)-*" },
    .{ .name = "sAsH2", .smarts = "[AsD1H2]-*" },
    .{ .name = "ssAsH", .smarts = "[AsD2H1](-*)-*" },
    .{ .name = "sssAs", .smarts = "[AsD3H0](-*)(-*)-*" },
    .{ .name = "sssdAs", .smarts = "[AsD4H0](=*)(-*)(-*)-*" },
    .{ .name = "sssssAs", .smarts = "[AsD5H0](-*)(-*)(-*)(-*)-*" },
    .{ .name = "sSeH", .smarts = "[SeD1H1]-*" },
    .{ .name = "dSe", .smarts = "[SeD1H0]=*" },
    .{ .name = "ssSe", .smarts = "[SeD2H0](-*)-*" },
    .{ .name = "aaSe", .smarts = "[SeD2H0](:*):*" },
    .{ .name = "dssSe", .smarts = "[SeD3H0](=*)(-*)-*" },
    .{ .name = "ddssSe", .smarts = "[SeD4H0](=*)(=*)(-*)-*" },
    .{ .name = "sBr", .smarts = "[BrD1]-*" },
    .{ .name = "sSnH3", .smarts = "[SnD1H3]-*" },
    .{ .name = "ssSnH2", .smarts = "[SnD2H2](-*)-*" },
    .{ .name = "sssSnH", .smarts = "[SnD3H1](-*)(-*)-*" },
    .{ .name = "ssssSn", .smarts = "[SnD4H0](-*)(-*)(-*)-*" },
    .{ .name = "sI", .smarts = "[ID1]-*" },
    .{ .name = "sPbH3", .smarts = "[PbD1H3]-*" },
    .{ .name = "ssPbH2", .smarts = "[PbD2H2](-*)-*" },
    .{ .name = "sssPbH", .smarts = "[PbD3H1](-*)(-*)-*" },
    .{ .name = "ssssPb", .smarts = "[PbD4H0](-*)(-*)(-*)-*" },
};

/// Each pattern as a test on its first atom, the atom being typed.
pub const recursive_smarts = blk: {
    var out: [atom_types.len][]const u8 = undefined;
    for (atom_types, 0..) |t, i| out[i] = "[$(" ++ t.smarts ++ ")]";
    break :blk out;
};

pub const estate: Family = .{
    .name = "EState",
    .names = blk: {
        @setEvalBranchQuota(100_000);
        var names: []const []const u8 = &.{};
        for ([_][]const u8{ "N", "S", "MAX", "MIN" }) |prefix| {
            for (atom_types) |t| names = names ++ [1][]const u8{prefix ++ t.name};
        }
        break :blk names;
    },
    .compute = compute,
};

fn compute(ctx: *Context, out: []Value) Error!void {
    const m = ctx.mol;
    const allocator = ctx.allocator;
    const indices = try moe.rdkitEStateIndices(ctx);
    const target = try ctx.matcher();
    const nt = atom_types.len;
    for (ctx.shared.estate, 0..) |*q, t| {
        var test_ = try substructure.AtomTest.init(allocator, target, q);
        var count: u32 = 0;
        var sum: f64 = 0;
        var max: f64 = -std.math.inf(f64);
        var min: f64 = std.math.inf(f64);
        for (0..m.numAtoms()) |i| {
            if (!try test_.matches(@intCast(i))) continue;
            count += 1;
            const e = indices[i];
            sum += e;
            max = @max(max, e);
            min = @min(min, e);
        }
        out[t] = Value.int(count);
        out[nt + t] = Value.of(sum);
        const none: Value = .{ .missing = .undefined };
        out[2 * nt + t] = if (count == 0) none else Value.of(max);
        out[3 * nt + t] = if (count == 0) none else Value.of(min);
    }
}
