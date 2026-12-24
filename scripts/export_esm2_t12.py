#!/usr/bin/env python3
"""Export `facebook/esm2_t12_35M_UR50D` weights to F32 `.safetensors` for `zdock matcha --esm-weights`.

Usage:
  uv run --with torch --with transformers --with safetensors \
    python3 scripts/export_esm2_t12.py --out ~/.cache/zdock/esm2_t12_35m/model.safetensors
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForMaskedLM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path.home() / ".cache" / "zdock" / "esm2_t12_35m" / "model.safetensors",
    )
    parser.add_argument("--model-id", type=str, default="facebook/esm2_t12_35M_UR50D")
    args = parser.parse_args()

    print(f"Loading {args.model_id} ...")
    model = AutoModelForMaskedLM.from_pretrained(args.model_id)
    model.eval()
    sd = model.state_dict()
    cfg = model.config
    print(
        f"Config: layers={cfg.num_hidden_layers} hidden={cfg.hidden_size} "
        f"heads={cfg.num_attention_heads} ffn={cfg.intermediate_size} "
        f"vocab={cfg.vocab_size} eps={cfg.layer_norm_eps} token_dropout={cfg.token_dropout}"
    )

    out_sd: dict[str, torch.Tensor] = {}
    out_sd["embed_tokens.weight"] = sd["esm.embeddings.word_embeddings.weight"].detach().float().contiguous()
    for i in range(cfg.num_hidden_layers):
        p = f"esm.encoder.layer.{i}"
        o = f"layers.{i}"
        out_sd[f"{o}.attn_ln.weight"] = sd[f"{p}.attention.LayerNorm.weight"].detach().float().contiguous()
        out_sd[f"{o}.attn_ln.bias"] = sd[f"{p}.attention.LayerNorm.bias"].detach().float().contiguous()
        for proj, dst in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj")):
            out_sd[f"{o}.{dst}.weight"] = sd[f"{p}.attention.self.{proj}.weight"].detach().float().contiguous()
            out_sd[f"{o}.{dst}.bias"] = sd[f"{p}.attention.self.{proj}.bias"].detach().float().contiguous()
        out_sd[f"{o}.out_proj.weight"] = sd[f"{p}.attention.output.dense.weight"].detach().float().contiguous()
        out_sd[f"{o}.out_proj.bias"] = sd[f"{p}.attention.output.dense.bias"].detach().float().contiguous()
        out_sd[f"{o}.ffn_ln.weight"] = sd[f"{p}.LayerNorm.weight"].detach().float().contiguous()
        out_sd[f"{o}.ffn_ln.bias"] = sd[f"{p}.LayerNorm.bias"].detach().float().contiguous()
        out_sd[f"{o}.fc1.weight"] = sd[f"{p}.intermediate.dense.weight"].detach().float().contiguous()
        out_sd[f"{o}.fc1.bias"] = sd[f"{p}.intermediate.dense.bias"].detach().float().contiguous()
        out_sd[f"{o}.fc2.weight"] = sd[f"{p}.output.dense.weight"].detach().float().contiguous()
        out_sd[f"{o}.fc2.bias"] = sd[f"{p}.output.dense.bias"].detach().float().contiguous()
        # Save per-layer inv_freq (12 floats)
        inv_key = f"{p}.attention.self.rotary_embeddings.inv_freq"
        if inv_key in sd:
            out_sd[f"{o}.inv_freq"] = sd[inv_key].detach().float().contiguous()
        else:
            head_dim = cfg.hidden_size // cfg.num_attention_heads
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
            out_sd[f"{o}.inv_freq"] = inv_freq.contiguous()

    out_sd["final_ln.weight"] = sd["esm.encoder.emb_layer_norm_after.weight"].detach().float().contiguous()
    out_sd["final_ln.bias"] = sd["esm.encoder.emb_layer_norm_after.bias"].detach().float().contiguous()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, str(args.out), metadata={"model_id": args.model_id, "token_dropout": str(bool(cfg.token_dropout))})
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Saved {len(out_sd)} tensors ({size_mb:.1f} MiB) to {args.out}")


if __name__ == "__main__":
    main()
