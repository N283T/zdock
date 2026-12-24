#!/usr/bin/env python3
"""Export official GNINA CNN weights (from `RMeli/gnina-torch` `.pt` converted from `gnina/models`)
to F32 `.safetensors` for pure-Zig `zdock gnina` and `zdock ... --score-gnina`.

Exports both single models (`crossdock_default2018`, `dense`, etc.) and the 5-model GNINA 2021
default ensemble (`dense`, `general_default2018_3`, `dense_3`, `crossdock_default2018`, `redock_default2018_2`).

Usage:
  uv run --with torch --with safetensors \
    python3 scripts/export_gnina.py --out-dir ~/.cache/zdock/gnina/safetensors
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

DEFAULT_ENSEMBLE = [
    "dense",
    "general_default2018_3",
    "dense_3",
    "crossdock_default2018",
    "redock_default2018_2",
]


def export_one(pt_path: Path, out_path: Path) -> None:
    sd = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    out_sd: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if v.ndim == 0:
            continue  # skip num_batches_tracked scalar
        out_sd[k] = v.detach().float().contiguous()
    arch = "dense" if "dense" in pt_path.stem else "default2018"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, str(out_path), metadata={"arch": arch, "source": pt_path.name})
    print(f"Exported {pt_path.stem:24s} ({arch:11s}, {len(out_sd):2d} tensors, {out_path.stat().st_size / 1e6:.2f} MB) -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src-dir",
        type=Path,
        default=Path.home() / ".cache" / "zdock" / "gnina" / "gnina-torch" / "gninatorch" / "weights",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / ".cache" / "zdock" / "gnina" / "safetensors",
    )
    parser.add_argument("--models", nargs="*", default=DEFAULT_ENSEMBLE)
    args = parser.parse_args()

    for name in args.models:
        pt = args.src_dir / f"{name}.pt"
        if not pt.exists():
            raise FileNotFoundError(f"Missing {pt}")
        export_one(pt, args.out_dir / f"{name}.safetensors")


if __name__ == "__main__":
    main()
