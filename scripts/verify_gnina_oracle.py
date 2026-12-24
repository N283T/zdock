#!/usr/bin/env python3
"""Oracle verification for pure-Zig `zdock gnina` against `RMeli/gnina-torch` PyTorch models.

Verifies BOTH:
  1. Exact 3D Gaussian-quadratic atomic density grid (`[28, 48, 48, 48]`) dumped by `zdock gnina --dump-grid`
     and fed into PyTorch `Default2018Affinity` / `DenseAffinity` / `GNINAModelEnsemble`.
  2. End-to-end `CNNscore`, `CNNaffinity`, and `CNNvariance` parity (`< 1e-4` abs diff) on `1HVY_D16`.

Usage:
  uv run --with torch --with numpy --with safetensors \
    python3 scripts/verify_gnina_oracle.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ZDOCK_BIN = ROOT / "zig-out" / "bin" / "zdock"
GNINA_TORCH_REPO = Path(os.path.expanduser("~/.cache/zdock/gnina/gnina-torch"))
SAFETENSORS_DIR = Path(os.path.expanduser("~/.cache/zdock/gnina/safetensors"))
REC_PDB = Path(os.path.expanduser("~/.cache/zdock/test_data/1HVY_D16/1HVY_D16_protein.pdb"))
LIG_SDF = Path(os.path.expanduser("~/.cache/zdock/test_data/1HVY_D16/1HVY_D16_ligand_start_conf.sdf"))

DEFAULT_ENSEMBLE = [
    "dense",
    "general_default2018_3",
    "dense_3",
    "crossdock_default2018",
    "redock_default2018_2",
]

sys.path.insert(0, str(GNINA_TORCH_REPO))


def _rename_gnina_key(key: str) -> str:
    if "dense_block" in key:
        names = key.split(".")
        return f"features.{names[0]}.blocks.{'.'.join(names[1:])}"
    if "conv" in key or "data_enc" in key:
        return f"features.{key}"
    if "pose_output" in key:
        return f"pose.{key}"
    if "affinity_output" in key:
        return f"affinity.{key}"
    raise RuntimeError(f"Unknown layer name: {key}")


def load_pt_model(name: str):
    import importlib.util

    # Import gninatorch/models.py directly without triggering gninatorch/__init__ -> molgrid
    spec = importlib.util.spec_from_file_location("gnina_models_direct", GNINA_TORCH_REPO / "gninatorch" / "models.py")
    assert spec and spec.loader
    models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(models)

    pt_path = GNINA_TORCH_REPO / "gninatorch" / "weights" / f"{name}.pt"
    sd = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    renamed = {_rename_gnina_key(k): v for k, v in sd.items()}
    if "dense" in name:
        m = models.DenseAffinity(input_dims=(28, 48, 48, 48))
    else:
        m = models.Default2018Affinity(input_dims=(28, 48, 48, 48))
    m.load_state_dict(renamed)
    m.eval()
    return m


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        grid_npy = Path(td) / "grid.npy"
        dump_json = Path(td) / "gnina_default.json"
        t0 = time.perf_counter()
        subprocess.run(
            [
                str(ZDOCK_BIN), "gnina",
                "-r", str(REC_PDB), "-l", str(LIG_SDF),
                "--weights-dir", str(SAFETENSORS_DIR),
                "--cnn", "default",
                "--dump-grid", str(grid_npy),
                "--json", str(dump_json),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        z_ms = (time.perf_counter() - t0) * 1e3
        grid = np.load(grid_npy)
        assert grid.shape == (28, 48, 48, 48), f"Unexpected grid shape {grid.shape}"
        assert np.isfinite(grid).all(), "Non-finite values in grid!"
        nz_rec = int((grid[:14] > 0).sum())
        nz_lig = int((grid[14:] > 0).sum())
        print(f"Grid shape={grid.shape} rec_nonzero={nz_rec} lig_nonzero={nz_lig} max={grid.max():.4f}")

        x = torch.from_numpy(grid[None, :, :, :, :]).float()
        z_def = json.loads(dump_json.read_text())

        print("\n=== GNINA Single-Model Parity (1HVY_D16, exact grid) ===")
        pt_scores = []
        pt_affs = []
        for name in DEFAULT_ENSEMBLE:
            m = load_pt_model(name)
            t1 = time.perf_counter()
            with torch.no_grad():
                log_pose, aff = m(x)
            pt_ms = (time.perf_counter() - t1) * 1e3
            p_score = float(torch.exp(log_pose[0, 1]).item())
            p_aff = float(aff[0].item())
            pt_scores.append(p_score)
            pt_affs.append(p_aff)

            for backend in ("cpu", "gpu"):
                sj = Path(td) / f"{name}_{backend}.json"
                t2 = time.perf_counter()
                subprocess.run(
                    [
                        str(ZDOCK_BIN), "gnina",
                        "-r", str(REC_PDB), "-l", str(LIG_SDF),
                        "--weights-dir", str(SAFETENSORS_DIR),
                        "--cnn", name,
                        f"--{backend}",
                        "--json", str(sj),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                zm = (time.perf_counter() - t2) * 1e3
                zj = json.loads(sj.read_text())
                ds = abs(zj["cnn_score"] - p_score)
                da = abs(zj["cnn_affinity"] - p_aff)
                print(
                    f"  {name:24s} ({backend:3s}) | score zig={zj['cnn_score']:.6f} pt={p_score:.6f} (|d|={ds:.2e}) | "
                    f"aff zig={zj['cnn_affinity']:.6f} pt={p_aff:.6f} (|d|={da:.2e}) | "
                    f"grid={zj['grid_ms']:.1f}ms infer={zj['infer_ms']:.1f}ms cli={zm:.0f}ms pt={pt_ms:.0f}ms"
                )
                assert ds < 1e-5, f"FAIL score parity {name}/{backend}: {ds}"
                assert da < 1e-5, f"FAIL affinity parity {name}/{backend}: {da}"

        # Also benchmark default 5-model ensemble on GPU vs CPU
        ens_score = float(np.mean(pt_scores))
        ens_aff = float(np.mean(pt_affs))
        ens_var = float(np.var(pt_affs))
        print("\n=== GNINA Default 5-Model Ensemble Parity & Timing (1HVY_D16) ===")
        for backend in ("cpu", "gpu"):
            dj = Path(td) / f"ens_{backend}.json"
            t3 = time.perf_counter()
            subprocess.run(
                [
                    str(ZDOCK_BIN), "gnina",
                    "-r", str(REC_PDB), "-l", str(LIG_SDF),
                    "--weights-dir", str(SAFETENSORS_DIR),
                    "--cnn", "default",
                    f"--{backend}",
                    "--json", str(dj),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            cm = (time.perf_counter() - t3) * 1e3
            z = json.loads(dj.read_text())
            print(
                f"  [{backend:3s}] score={z['cnn_score']:.6f} (|d|={abs(z['cnn_score'] - ens_score):.2e}) | "
                f"aff={z['cnn_affinity']:.6f} (|d|={abs(z['cnn_affinity'] - ens_aff):.2e}) | "
                f"var={z['cnn_variance']:.6f} (|d|={abs(z['cnn_variance'] - ens_var):.2e}) | "
                f"grid={z['grid_ms']:.1f}ms infer={z['infer_ms']:.1f}ms cli={cm:.0f}ms"
            )
            assert abs(z["cnn_score"] - ens_score) < 1e-5
            assert abs(z["cnn_affinity"] - ens_aff) < 1e-5
            assert abs(z["cnn_variance"] - ens_var) < 1e-5
        print("PASS: GNINA 3D CNN CPU & Metal GPU match gnina-torch PyTorch (< 1e-5 abs diff)!")


if __name__ == "__main__":
    main()
