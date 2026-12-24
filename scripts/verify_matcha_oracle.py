#!/usr/bin/env python3
"""Oracle verification for `zdock matcha` against official `LigandPro/Matcha` PyTorch.

Computes real ESM2-t12-35M embeddings (480-d) for the chains of 1HVY_D16 interacting with
the ligand (< 4.5 Å), runs PyTorch `MatchaModel` (stage1/2/3) AND Zig `zdock matcha`
(--cpu and --gpu), and prints exact forward-pass and 3-stage Euler ODE parity tables.

Usage:
  uv run --with torch --with transformers --with timm --with safetensors --with numpy \
         --with rdkit --with scipy --with networkx --with omegaconf --with prody \
         --with biopython --with loguru --with rich --with pyyaml --with posebusters \
         --with pandas --with deli --with spyrmsd python3 scripts/verify_matcha_oracle.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import safetensors.torch
import torch

# Compatibility shim for PyTorch versions without torch.jit.script
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn, *args, **kwargs: fn  # type: ignore[attr-defined]

ROOT = Path(__file__).resolve().parents[1]
ZDOCK_BIN = ROOT / "zig-out" / "bin" / "zdock"
MATCHA_REPO = Path(os.path.expanduser("~/.cache/zdock/matcha_repo"))
WEIGHTS_DIR = Path(os.path.expanduser("~/.cache/zdock/matcha"))
REC_PDB = Path(os.path.expanduser("~/.cache/zdock/test_data/1HVY_D16/1HVY_D16_protein.pdb"))
LIG_SDF = Path(os.path.expanduser("~/.cache/zdock/test_data/1HVY_D16/1HVY_D16_ligand_start_conf.sdf"))
CACHE_ESM = Path(os.path.expanduser("~/.cache/zdock/test_data/1HVY_D16/esm_t12_chain.npy"))
CACHE_CHAINS = Path(os.path.expanduser("~/.cache/zdock/test_data/1HVY_D16/chains.txt"))

sys.path.insert(0, str(MATCHA_REPO))


AA_LIST = ['-', 'A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y']
AA_MAP = {aa: i for i, aa in enumerate(AA_LIST)}


def parse_pdb_chains(pdb_path: Path, lig_coords: np.ndarray, cutoff: float = 4.5):
    from rdkit import Chem

    aa_long2short = {
        'ALA': 'A', 'CYS': 'C', 'CYX': 'C', 'CYM': 'C', 'ASP': 'D', 'ASH': 'D',
        'GLU': 'E', 'GLH': 'E', 'PHE': 'F', 'GLY': 'G', 'HIS': 'H', 'HID': 'H',
        'HIE': 'H', 'HIP': 'H', 'ILE': 'I', 'LYS': 'K', 'LYN': 'K', 'LEU': 'L',
        'MET': 'M', 'MSE': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
        'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y',
    }
    chains = {}
    res_seen = {}
    with open(pdb_path) as f:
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
            ch = line[21]
            rseq = int(line[22:26].strip())
            icode = line[26]
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            chains.setdefault(ch, {"atoms": [], "res": []})
            chains[ch]["atoms"].append(xyz)
            key = (ch, rseq, icode, res)
            if key not in res_seen:
                res_seen[key] = len(chains[ch]["res"])
                chains[ch]["res"].append({"aa": aa_long2short.get(res, "X"), "ca": None})
            ridx = res_seen[key]
            if name == "CA" and chains[ch]["res"][ridx]["ca"] is None:
                chains[ch]["res"][ridx]["ca"] = xyz

    kept_chains = []
    ca_coords = []
    aa_tokens = []
    chain_seqs = []
    for ch in chains:
        atom_arr = np.asarray(chains[ch]["atoms"], dtype=np.float32)
        dmin = np.linalg.norm(atom_arr[:, None, :] - lig_coords[None, :, :], axis=-1).min()
        if dmin < cutoff:
            kept_chains.append(ch)
            seq = "".join(r["aa"] for r in chains[ch]["res"] if r["ca"] is not None)
            chain_seqs.append(seq)
            for r in chains[ch]["res"]:
                if r["ca"] is None:
                    continue
                ca_coords.append(r["ca"])
                aa_tokens.append(AA_MAP.get(r["aa"], 0))
    return kept_chains, chain_seqs, np.asarray(ca_coords, dtype=np.float32), np.asarray(aa_tokens, dtype=np.int64)


def get_or_compute_esm(chain_seqs: list[str], kept_chains: list[str]) -> np.ndarray:
    if CACHE_ESM.exists() and CACHE_CHAINS.exists():
        if CACHE_CHAINS.read_text().strip() == ",".join(kept_chains):
            return np.load(CACHE_ESM)
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    ckpt = "facebook/esm2_t12_35M_UR50D"
    print(f"Computing ESM2 embeddings via {ckpt} for chains {kept_chains} ...")
    tok = AutoTokenizer.from_pretrained(ckpt)
    esm = AutoModelForMaskedLM.from_pretrained(ckpt)
    esm.eval()
    embs = []
    with torch.no_grad():
        for seq in chain_seqs:
            ids = tok([seq], padding=False, truncation=True, return_tensors="pt")["input_ids"]
            out = esm(ids, output_hidden_states=True)["hidden_states"][-1][0, 1:-1].cpu().numpy().astype(np.float32)
            embs.append(out)
    arr = np.concatenate(embs, axis=0)
    np.save(CACHE_ESM, arr)
    CACHE_CHAINS.write_text(",".join(kept_chains))
    return arr


def build_batch(lig_x, lig_pos, rot_bonds, mask_rotate, prot_ca, prot_aa, prot_esm, t_val=0.0):
    n_lig = lig_pos.shape[0]
    n_prot = prot_ca.shape[0]
    n_rot = len(rot_bonds)
    lig = SimpleNamespace(
        x=torch.tensor(lig_x[None, :, :], dtype=torch.long),
        pos=torch.tensor(lig_pos[None, :, :], dtype=torch.float32),
        num_atoms=torch.tensor([n_lig], dtype=torch.long),
        is_padded_mask=torch.zeros((1, n_lig), dtype=torch.bool),
        t=torch.tensor([t_val], dtype=torch.float32),
        rotatable_bonds=torch.tensor(rot_bonds, dtype=torch.long) if n_rot > 0 else torch.empty((0, 2), dtype=torch.long),
        mask_rotate=[torch.tensor(mask_rotate, dtype=torch.bool)] if n_rot > 0 else [torch.empty((0, n_lig), dtype=torch.bool)],
        num_rotatable_bonds=torch.tensor([n_rot], dtype=torch.long),
        tor_ptr=[0, n_rot],
        init_tr=torch.tensor(lig_pos.mean(axis=0, keepdims=True), dtype=torch.float32),
        init_rot=torch.eye(3, dtype=torch.float32)[None, :, :],
        init_tor=torch.zeros((n_rot,), dtype=torch.float32),
    )
    prot = SimpleNamespace(
        x=torch.tensor(prot_esm[None, :, :], dtype=torch.float32),
        pos=torch.tensor(prot_ca[None, :, :], dtype=torch.float32),
        seq=torch.tensor(prot_aa[None, :, None], dtype=torch.long),
        is_padded_mask=torch.zeros((1, n_prot), dtype=torch.bool),
    )
    class _Batch:
        def __init__(self, ligand, protein):
            self.ligand = ligand
            self.protein = protein
        def __len__(self):
            return 1
    return _Batch(lig, prot)


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 and nb < 1e-12:
        return 1.0
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a.ravel(), b.ravel()) / (na * nb))


def main():
    from matcha.models.models import MatchaModel
    from matcha.utils.bond_processing import get_rotatable_and_nonrotatable_bonds
    from matcha.utils.inference import euler
    from matcha.utils.preprocessing import lig_atom_featurizer, read_molecule
    from rdkit import Chem

    torch.manual_seed(42)
    mol = read_molecule(str(LIG_SDF), sanitize=True, remove_hs=True)
    ref_pos = mol.GetConformer().GetPositions().astype(np.float32)

    kept_chains, chain_seqs, ca_raw, aa_toks = parse_pdb_chains(REC_PDB, ref_pos, cutoff=4.5)
    print(f"Kept chains: {kept_chains} ({len(ca_raw)} residues)")
    esm_emb = get_or_compute_esm(chain_seqs, kept_chains)
    assert esm_emb.shape == (len(ca_raw), 480), f"shape mismatch: {esm_emb.shape}"

    prot_center = ca_raw.mean(axis=0)
    ca_centered = ca_raw - prot_center
    lig_centered = ref_pos - prot_center

    lig_x = lig_atom_featurizer(mol)
    _, rot_bonds, _, mask_rotate_fixed, _ = get_rotatable_and_nonrotatable_bonds(mol)
    print(f"Ligand: {len(lig_centered)} heavy atoms, {len(rot_bonds)} rotatable bonds")

    conf = SimpleNamespace(
        num_heads=8,
        feature_dim=320,
        num_transformer_blocks=12,
        llm_emb_dim=480,
        use_time=True,
        dropout_rate=0.0,
        num_kernel_pos_encoder=128,
        predict_torsion_angles=True,
    )

    chains_arg = ",".join(kept_chains)
    models = {}
    with tempfile.TemporaryDirectory() as td:
        print("\n=== Single forwardStep Parity (1HVY_D16, t=0.0) ===")
        for stage in (1, 2, 3):
            use_qk = (stage != 2)
            m = MatchaModel(conf=conf, use_qk_bias=use_qk)
            sd = safetensors.torch.load_file(str(WEIGHTS_DIR / f"stage{stage}" / "model.safetensors"), device="cpu")
            res_load = m.load_state_dict(sd, strict=False)
            assert len(res_load.missing_keys) == 0, f"missing keys: {res_load.missing_keys}"
            assert all("inv_freq" in k for k in res_load.unexpected_keys), f"unexpected keys: {res_load.unexpected_keys}"
            m.eval()
            models[stage] = m

            batch = build_batch(lig_x, lig_centered, rot_bonds, mask_rotate_fixed, ca_centered, aa_toks, esm_emb, t_val=0.0)
            t0 = time.perf_counter()
            with torch.no_grad():
                pt_tr, pt_rot, pt_tor, _ = m.forward_step(batch)
            pt_ms = (time.perf_counter() - t0) * 1e3
            pt_tr = pt_tr[0].numpy()
            pt_rot = pt_rot[0].numpy()
            pt_tor = pt_tor.numpy() if pt_tor is not None else np.zeros(0)

            for backend in ("cpu", "gpu"):
                out_json = Path(td) / f"s{stage}_{backend}.json"
                subprocess.run(
                    [
                        str(ZDOCK_BIN), "matcha",
                        "-r", str(REC_PDB), "-l", str(LIG_SDF),
                        "--esm-emb", str(CACHE_ESM), "--chains", chains_arg,
                        "--weights-dir", str(WEIGHTS_DIR),
                        "--stage", str(stage), "--t", "0.0", "--forward-only",
                        f"--{backend}", "--dump-json", str(out_json),
                    ],
                    check=True, stdout=subprocess.DEVNULL,
                )
                z = json.loads(out_json.read_text())
                z_tr = np.asarray(z["v_tr"], dtype=np.float32)
                z_rot = np.asarray(z["v_rot"], dtype=np.float32)
                z_tor = np.asarray(z["v_tor"], dtype=np.float32)
                tr_err = float(np.max(np.abs(z_tr - pt_tr)))
                rot_err = float(np.max(np.abs(z_rot - pt_rot)))
                tor_err = float(np.max(np.abs(z_tor - pt_tor))) if len(pt_tor) == len(z_tor) and len(pt_tor) > 0 else float("nan")
                print(
                    f"  stage{stage} ({backend:3s}, qk={str(use_qk):5s}): "
                    f"v_tr max={tr_err:.2e} cos={cos_sim(z_tr, pt_tr):.6f} | "
                    f"v_rot max={rot_err:.2e} cos={cos_sim(z_rot, pt_rot):.6f} | "
                    f"v_tor({len(z_tor)}/{len(pt_tor)}) max={tor_err:.2e} cos={cos_sim(z_tor, pt_tor) if len(z_tor)==len(pt_tor) else 0:.6f} | "
                    f"zig={z['elapsed_ms']:.1f}ms pt={pt_ms:.1f}ms"
                )

        print("\n=== Full 3-Stage Deterministic Euler ODE Parity (10 steps/stage) ===")
        cur_pos = lig_centered.copy()
        t_pt0 = time.perf_counter()
        for stage in (1, 2, 3):
            b = build_batch(lig_x, cur_pos, rot_bonds, mask_rotate_fixed, ca_centered, aa_toks, esm_emb, t_val=0.0)
            b.ligand.pos = b.ligand.pos.clone()
            opt, _, _, _, _, _ = euler(models[stage], b, device="cpu", num_steps=10, record_history=False, record_trajectory=False, copy_batch=False)
            cur_pos = opt.ligand.pos[0].numpy().copy()
        pt_ode_ms = (time.perf_counter() - t_pt0) * 1e3
        pt_world = cur_pos + prot_center
        pt_ref_rmsd = float(np.sqrt(((pt_world - ref_pos) ** 2).sum(axis=1).mean()))
        print(f"  PyTorch 3-stage CPU: {pt_ode_ms:.1f} ms | RMSD to ref: {pt_ref_rmsd:.4f} Å")

        for backend in ("cpu", "gpu"):
            out_json = Path(td) / f"ode_{backend}.json"
            out_sdf = Path(td) / f"ode_{backend}.sdf"
            subprocess.run(
                [
                    str(ZDOCK_BIN), "matcha",
                    "-r", str(REC_PDB), "-l", str(LIG_SDF),
                    "--esm-emb", str(CACHE_ESM), "--chains", chains_arg,
                    "--weights-dir", str(WEIGHTS_DIR),
                    "--stage", "all", "--num-steps", "10", "--n-samples", "1",
                    f"--{backend}", "-o", str(out_sdf), "--dump-json", str(out_json),
                ],
                check=True, stdout=subprocess.DEVNULL,
            )
            z = json.loads(out_json.read_text())
            s0 = z["samples"][0]
            z_world = np.asarray(s0["coords"], dtype=np.float32)
            ode_rmsd = float(np.sqrt(((z_world - pt_world) ** 2).sum(axis=1).mean()))
            max_coord = float(np.max(np.abs(z_world - pt_world)))
            print(
                f"  Zig {z['backend']:5s} 3-stage: {s0['elapsed_ms']:.1f} ms | "
                f"RMSD(zig,pt)={ode_rmsd:.5f} Å (max={max_coord:.5f} Å) | "
                f"RMSD(zig,ref)={s0['rmsd_to_ref']:.4f} Å | "
                f"vina_aff={s0['vina_affinity']:.3f} | PB={s0['pb_passed']}/{s0['pb_total']}"
            )


if __name__ == "__main__":
    main()
