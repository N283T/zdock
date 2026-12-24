#!/usr/bin/env python3
"""Oracle verification for pure-Zig ESM2-35M (`zdock esm2`) against HuggingFace PyTorch.

Usage:
  uv run --with torch --with transformers --with numpy \
    python3 scripts/verify_esm2_oracle.py
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
ZDOCK_BIN = ROOT / "zig-out" / "bin" / "zdock"
ESM_WEIGHTS = Path(os.path.expanduser("~/.cache/zdock/esm2_t12_35m/model.safetensors"))
REC_PDB = Path(os.path.expanduser("~/.cache/zdock/test_data/1HVY_D16/1HVY_D16_protein.pdb"))
CACHE_ESM = Path(os.path.expanduser("~/.cache/zdock/test_data/1HVY_D16/esm_t12_chain.npy"))

AA_LONG2SHORT = {
    "ALA": "A", "CYS": "C", "CYX": "C", "CYM": "C", "ASP": "D", "ASH": "D",
    "GLU": "E", "GLH": "E", "PHE": "F", "GLY": "G", "HIS": "H", "HID": "H",
    "HIE": "H", "HIP": "H", "ILE": "I", "LYS": "K", "LYN": "K", "LEU": "L",
    "MET": "M", "MSE": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}


def extract_chain_seq(pdb_path: Path, chain: str) -> str:
    seen = set()
    seq = []
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("ATOM  "):
                continue
            if line[16] not in (" ", "A", "1"):
                continue
            if line[21] != chain:
                continue
            res = line[17:20].strip()
            if res in {"HOH", "WAT", "DOD"}:
                continue
            name = line[12:16].strip()
            if name != "CA":
                continue
            key = (line[21], int(line[22:26]), line[26], res)
            if key in seen:
                continue
            seen.add(key)
            seq.append(AA_LONG2SHORT.get(res, "X"))
    return "".join(seq)


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a.ravel(), b.ravel()) / (na * nb))


def main() -> None:
    if not ESM_WEIGHTS.exists():
        raise FileNotFoundError(f"Export weights first: {ESM_WEIGHTS}")

    seq = extract_chain_seq(REC_PDB, "D")
    print(f"1HVY chain D length: {len(seq)} aa")

    tok = AutoTokenizer.from_pretrained("facebook/esm2_t12_35M_UR50D")
    esm = AutoModelForMaskedLM.from_pretrained("facebook/esm2_t12_35M_UR50D")
    esm.eval()
    ids = tok([seq], padding=False, truncation=True, return_tensors="pt")["input_ids"]
    t0 = time.perf_counter()
    with torch.no_grad():
        pt = esm(ids, output_hidden_states=True)["hidden_states"][-1][0, 1:-1].numpy().astype(np.float32)
    pt_ms = (time.perf_counter() - t0) * 1e3
    print(f"PyTorch CPU: shape={pt.shape} in {pt_ms:.1f} ms")

    if CACHE_ESM.exists():
        c_arr = np.load(CACHE_ESM)
        if c_arr.shape == pt.shape:
            print(f"  vs cached esm_t12_chain.npy: max_abs={np.max(np.abs(c_arr - pt)):.2e} cos={cos_sim(c_arr, pt):.7f}")

    with tempfile.TemporaryDirectory() as td:
        for backend in ("cpu", "gpu"):
            out_npy = Path(td) / f"esm_{backend}.npy"
            t1 = time.perf_counter()
            subprocess.run(
                [
                    str(ZDOCK_BIN), "esm2",
                    "--weights", str(ESM_WEIGHTS),
                    "--seq", seq,
                    f"--{backend}",
                    "-o", str(out_npy),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            z_ms = (time.perf_counter() - t1) * 1e3
            z = np.load(out_npy)
            diff = np.abs(z - pt)
            max_abs = float(np.max(diff))
            rmse = float(np.sqrt(np.mean(diff ** 2)))
            cs = cos_sim(z, pt)
            print(
                f"Zig {backend:3s} (incl. load): {z_ms:.1f} ms | shape={z.shape} | "
                f"max_abs={max_abs:.2e} | rmse={rmse:.2e} | cos={cs:.7f}"
            )
            assert max_abs < 1e-4, f"FAIL {backend}: max_abs={max_abs}"
            assert cs > 0.99999, f"FAIL {backend}: cos={cs}"
    print("PASS: ESM2-35M matches HF PyTorch (< 1e-4 max abs, > 0.99999 cos)!")


if __name__ == "__main__":
    main()
