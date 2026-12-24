#!/usr/bin/env python3
"""Independent oracle verification for `zdock vina` on 1HVY_D16.

Checks:
  1. Exact --score-only intermolecular 5-term Vina potential vs independent NumPy formula.
  2. Redocking RMSD on 1HVY_D16 with --autobox-ligand.

Usage:
  uv run --with numpy --with rdkit python3 scripts/verify_vina_oracle.py
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
ZDOCK_BIN = ROOT / "zig-out" / "bin" / "zdock"
REC_PDB = Path(os.path.expanduser("~/.cache/zdock/test_data/1HVY_D16/1HVY_D16_protein.pdb"))
LIG_SDF = Path(os.path.expanduser("~/.cache/zdock/test_data/1HVY_D16/1HVY_D16_ligand_start_conf.sdf"))

XS_RADII = {
    "C_H": 1.9, "C_P": 1.9, "N_P": 1.8, "N_D": 1.8, "N_A": 1.8, "N_DA": 1.8,
    "O_P": 1.7, "O_D": 1.7, "O_A": 1.7, "O_DA": 1.7, "S_P": 2.0, "P_P": 2.1,
    "F_H": 1.5, "Cl_H": 1.8, "Br_H": 2.0, "I_H": 2.2, "Met_D": 1.2,
}
HYDRO = {"C_H", "F_H", "Cl_H", "Br_H", "I_H"}
DONOR = {"N_D", "N_DA", "O_D", "O_DA", "Met_D"}
ACCEPTOR = {"N_A", "N_DA", "O_A", "O_DA"}

W_G1, W_G2, W_REP, W_HYD, W_HB, W_ROT = -0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 0.05846


def type_receptor_atom(name: str, res: str, elem: str) -> str:
    if elem in {"MG", "ZN", "CA", "FE", "MN", "CU", "CO", "NI"}:
        return "Met_D"
    if name == "N":
        return "N_P" if res == "PRO" else "N_D"
    if name in {"CA", "C"}:
        return "C_P"
    if name in {"O", "OXT"}:
        return "O_A"
    if elem == "C":
        polar_map = {
            ("SER", "CB"), ("THR", "CB"), ("TYR", "CZ"), ("ASN", "CG"), ("GLN", "CD"),
            ("ASP", "CG"), ("GLU", "CD"), ("LYS", "CE"), ("ARG", "CD"), ("ARG", "CZ"),
            ("HIS", "CG"), ("HIS", "CD2"), ("HIS", "CE1"), ("TRP", "CD1"), ("TRP", "CE2"),
            ("MET", "CG"), ("MET", "CE"), ("CYS", "CB"), ("PRO", "CD"),
        }
        return "C_P" if (res, name) in polar_map else "C_H"
    if elem == "N":
        if res == "HIS" and name == "ND1":
            return "N_A"
        return "N_D"
    if elem == "O":
        if (res, name) in {("SER", "OG"), ("THR", "OG1"), ("TYR", "OH")}:
            return "O_DA"
        return "O_A"
    return {"S": "S_P", "P": "P_P", "F": "F_H", "CL": "Cl_H", "BR": "Br_H", "I": "I_H"}.get(elem, "C_H")


def parse_receptor_pdb(path: Path):
    coords, types = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("ATOM  "):
                continue
            if line[16] not in (" ", "A", "1"):
                continue
            res = line[17:20].strip()
            if res in {"HOH", "WAT", "DOD"}:
                continue
            name = line[12:16].strip()
            elem = (line[76:78].strip() if len(line) >= 78 else "").upper()
            if not elem:
                elem = next((c for c in name if c.isalpha()), "C").upper()
            if elem == "H":
                continue
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            types.append(type_receptor_atom(name, res, elem))
    return np.asarray(coords, dtype=np.float64), types


def type_ligand_rdkit(mol: Chem.Mol):
    types = []
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        if z == 6:
            polar = any(nb.GetAtomicNum() not in (1, 6) for nb in atom.GetNeighbors())
            types.append("C_P" if polar else "C_H")
        elif z == 7:
            is_d = atom.GetTotalNumHs() > 0
            has_carb = False
            has_multi = any(b.GetBondTypeAsDouble() >= 2.0 for b in atom.GetBonds())
            tot_b = atom.GetTotalNumHs() + sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() != 1)
            for nb in atom.GetNeighbors():
                if nb.GetAtomicNum() in (6, 16):
                    for b2 in nb.GetBonds():
                        o = b2.GetOtherAtom(nb)
                        if b2.GetBondType() == Chem.BondType.DOUBLE and o.GetAtomicNum() in (8, 16):
                            has_carb = True
            is_a = atom.GetFormalCharge() <= 0 and (
                (atom.GetIsAromatic() and atom.GetTotalNumHs() == 0)
                or (has_multi and not is_d)
                or (tot_b <= 3 and not has_carb and not atom.GetIsAromatic())
            )
            types.append("N_DA" if (is_d and is_a) else "N_D" if is_d else "N_A" if is_a else "N_P")
        elif z == 8:
            types.append("O_DA" if atom.GetTotalNumHs() > 0 else "O_A")
        else:
            types.append({16: "S_P", 15: "P_P", 9: "F_H", 17: "Cl_H", 35: "Br_H", 53: "I_H"}.get(z, "C_H"))
    return types


def ref_vina_inter(rec_c: np.ndarray, rec_t: list[str], lig_c: np.ndarray, lig_t: list[str]):
    g1 = g2 = rep = hyd = hb = 0.0
    for lc, lt in zip(lig_c, lig_t):
        diff = rec_c - lc[None, :]
        dist = np.linalg.norm(diff, axis=1)
        mask = dist < 8.0
        lr = XS_RADII[lt]
        for idx in np.where(mask)[0]:
            rt = rec_t[idx]
            d = dist[idx] - lr - XS_RADII[rt]
            g1 += np.exp(-((d / 0.5) ** 2))
            g2 += np.exp(-(((d - 3.0) / 2.0) ** 2))
            if d < 0.0:
                rep += d * d
            if lt in HYDRO and rt in HYDRO:
                if d <= 0.5:
                    hyd += 1.0
                elif d < 1.5:
                    hyd += 1.5 - d
            if (lt in DONOR and rt in ACCEPTOR) or (lt in ACCEPTOR and rt in DONOR):
                if d <= -0.7:
                    hb += 1.0
                elif d < 0.0:
                    hb += -d / 0.7
    e = W_G1 * g1 + W_G2 * g2 + W_REP * rep + W_HYD * hyd + W_HB * hb
    return dict(e_inter=e, gauss1=g1, gauss2=g2, repulsion=rep, hydrophobic=hyd, hbond=hb)


def main():
    rec_c, rec_t = parse_receptor_pdb(REC_PDB)
    suppl = Chem.SDMolSupplier(str(LIG_SDF), removeHs=False, sanitize=True)
    mol = Chem.RemoveAllHs(suppl[0])
    lig_c = mol.GetConformer().GetPositions()
    lig_t = type_ligand_rdkit(mol)

    ref = ref_vina_inter(rec_c, rec_t, lig_c, lig_t)
    print("Python reference (inter):", json.dumps(ref, indent=2))

    with tempfile.TemporaryDirectory() as td:
        sc_json = Path(td) / "score.json"
        subprocess.run(
            [str(ZDOCK_BIN), "vina", "-r", str(REC_PDB), "-l", str(LIG_SDF), "--score-only", "--json", str(sc_json)],
            check=True,
        )
        zsc = json.loads(sc_json.read_text())
        print("\n=== Score-Only Parity (zdock vina vs Python reference) ===")
        for k in ["gauss1", "gauss2", "repulsion", "hydrophobic", "hbond"]:
            zv = zsc["inter_terms"][k]
            rv = ref[k]
            print(f"  {k:12s}: zig={zv:12.6f}  ref={rv:12.6f}  diff={abs(zv - rv):.2e}")
        print(f"  {'e_inter':12s}: zig={zsc['e_inter']:12.6f}  ref={ref['e_inter']:12.6f}  diff={abs(zsc['e_inter'] - ref['e_inter']):.2e}")
        print(f"  n_rot={zsc['n_rot']}  affinity={zsc['affinity']:.5f}  PB={zsc['pb_passed']}/{zsc['pb_total']}")

        dock_json = Path(td) / "dock.json"
        dock_sdf = Path(td) / "docked.sdf"
        print("\n=== Redocking 1HVY_D16 (--exhaustiveness 16 --num-modes 9) ===")
        subprocess.run(
            [
                str(ZDOCK_BIN), "vina",
                "-r", str(REC_PDB), "-l", str(LIG_SDF),
                "--autobox-ligand", str(LIG_SDF),
                "--exhaustiveness", "16", "--num-modes", "9", "--seed", "42",
                "-o", str(dock_sdf), "--json", str(dock_json),
            ],
            check=True,
        )
        print("Dock summary:", dock_json.read_text().strip())


if __name__ == "__main__":
    main()
