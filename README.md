# zdock

Pure-Zig (`0.17.1`) molecular docking suite combining:

1. **Classical AutoDock Vina / smina engine** (`zdock vina`)
   - AutoDock Vina X-Score atom typing (`C_H`, `C_P`, `N_P`, `N_D`, `N_A`, `N_DA`, `O_P`, `O_D`, `O_A`, `O_DA`, `S_P`, `P_P`, `F_H`, `Cl_H`, `Br_H`, `I_H`, `Met_D`) derived via `zchem` connectivity, aromaticity, and hydrogen counts (ligand SDF) plus standard residue-atom typing (receptor PDB).
   - Rooted torsion tree (`T`, quaternion `q`, torsions `φ_1..φ_k`) with exact analytical forward kinematics and gradient backpropagation (`∂E/∂x_i → ∂E/∂T, ∂E/∂ω, ∂E/∂φ_j`).
   - Exact 5-term Vina potential (`gauss1`, `gauss2`, `repulsion`, `hydrophobic`, `hbond`, `8.0 Å` cutoff, torsion normalization `1 + 0.05846 * N_rot`).
   - Precomputed 3D trilinear affinity grids (`0.375 Å` spacing) with analytical trilinear gradients and exact intramolecular 1-4+ non-bonded pairs (graph distance `> 3`).
   - Multi-threaded Iterated Local Search (MC perturbations + Metropolis + BFGS with Armijo backtracking line search), RMSD pose clustering, `--score-only`, `--local-only`, `--center`/`--size`, smina-style `--autobox-ligand`, and optional `--score-gnina`.
2. **Neural `LigandPro/Matcha` v2 docking engine** (`zdock matcha`)
   - Exact 260-tensor F32 safetensors loader (zero-copy mmap), `TimestepEmbedder`, `AtomEncoder` (`lig_feature_dims`), `ProteinEmbedder` (`480 → 480 → 320`), Uni-Mol `DistanceBias` (reduced lig-lig / lig-prot / prot-lig bias), 2 ligand + 12 complex `SelfAttentionDiTBlock` layers with adaLN-Zero (`use_qk_bias=true` for stages 1 & 3, `use_qk_bias=false` for stage 2), 2-layer RoPE `EsmEncoder` torsion decoder, and `R³ × SO(3) × SO(2)` Euler flow-matching ODE integration.
   - **GPU-resident single-command-buffer Apple Metal backend** (`src/metal_matcha.zig`): pre-uploads all weights once at stage load, reuses unified-memory scratch buffers across steps, uses `simdgroup_float8x8` FP32 GEMM, fused LayerNorm+adaLN, fused activations (`SiLU`, exact `erf` `GELU`, `tanh` `GELU`), on-GPU `DistanceBias` feature generation & scatter, and zero-barrier register-resident `float4` online-softmax attention (`biased_mha_d40`, `biased_mha_d24`). Each full `forwardStep` submits **one** `MTLCommandBuffer`.
   - Hybrid `--refine-vina` local BFGS refinement and optional `--score-gnina` 3D CNN rescoring.
3. **Standalone pure-Zig ESM2-35M encoder** (`src/esm2_t12.zig`, `zdock esm2`, `--esm-weights`)
   - Full `facebook/esm2_t12_35M_UR50D` encoder (`12` layers, `d = 480`, `20` heads, `head_dim = 24`, `FFN = 1920`, Pre-LN `eps = 1e-5`, split-half RoPE, exact GELU, HF `token_dropout` scale `0.88`).
   - Runs natively from raw `.pdb + .sdf` with **zero Python runtime dependency** (both Apple Metal GPU and SIMD CPU fallback).
4. **Pure-Zig GNINA 3D CNN pose & affinity scorer** (`src/gnina.zig`, `zdock gnina`, `--score-gnina`)
   - `libmolgrid`-compatible `[28, 48, 48, 48]` atomic density gridding (`dimension = 23.5 Å`, `resolution = 0.5 Å`, `14` `completerec` + `14` `completelig` smina channels, piecewise Gaussian + C¹ quadratic kernel with `grm = 1.0`, `frm = 1.5`).
   - Supports both `Default2018Affinity` (`crossdock_default2018`, `general_default2018_3`, `redock_default2018_2`) and `DenseAffinity` (`dense`, `dense_3`, pre-activation `BatchNorm3d` folded at load), plus the official GNINA 2021 5-model `default` ensemble (`CNNscore`, `CNNaffinity`, `CNNvariance`).
5. **Pure-Zig PoseBusters-style sanity filters** (`src/posebusters.zig`)
   - 7 checks via `zchem`: `all_atoms_connected`, `not_too_far_away`, `no_protein_clash`, `no_internal_clash`, `bond_lengths_within_bounds`, `bond_angles_within_bounds`, `aromatic_ring_flatness`.

## Build

Requires Zig `0.17.1` and sibling repo `../zchem`.

```bash
zig build -Doptimize=ReleaseFast
zig build test --summary all
```

## Usage

### Classical Vina / smina (+ optional GNINA rescoring)

```bash
# Score only with term breakdown and GNINA 5-model ensemble
./zig-out/bin/zdock vina -r receptor.pdb -l ligand.sdf --score-only --score-gnina

# Autobox redocking (smina-style)
./zig-out/bin/zdock vina -r receptor.pdb -l ligand.sdf --autobox-ligand ref.sdf \
  --exhaustiveness 16 --num-modes 9 --score-gnina -o docked.sdf

# Local BFGS refinement from input pose
./zig-out/bin/zdock vina -r receptor.pdb -l ligand.sdf --local-only -o refined.sdf
```

### Standalone Neural Matcha v2 (zero Python deps)

Weights are cached under `~/.cache/zdock/` (never committed to git):
- Matcha checkpoints (`stage{1,2,3}/model.safetensors`, ~113 MiB each) from `LigandPro/Matcha`
- ESM2-35M (`esm2_t12_35m/model.safetensors`, 126.9 MiB) via `scripts/export_esm2_t12.py`
- GNINA 5-model ensemble (`gnina/safetensors/*.safetensors`, ~10.2 MB total) via `scripts/export_gnina.py`

```bash
# Fully standalone: raw PDB + SDF -> ESM2-35M -> 3-stage Matcha (Metal) -> Vina refine -> GNINA CNN
./zig-out/bin/zdock matcha -r receptor.pdb -l ligand.sdf \
  --esm-weights ~/.cache/zdock/esm2_t12_35m/model.safetensors \
  --chains D --weights-dir ~/.cache/zdock/matcha --num-steps 10 \
  --gpu --refine-vina --score-gnina -o matcha.sdf

# Standalone ESM2-35M embedding dump
./zig-out/bin/zdock esm2 --weights ~/.cache/zdock/esm2_t12_35m/model.safetensors \
  --seq <SEQUENCE> --gpu -o emb.npy

# Standalone GNINA 3D CNN scoring
./zig-out/bin/zdock gnina -r receptor.pdb -l ligand.sdf --cnn default
```

## Oracle Verification (`1HVY_D16`, Apple M5 Ultra)

Test complex: `1HVY_D16` from `LigandPro/Matcha` (`9,276` receptor heavy atoms across chains A–D; chain D = `287` residues within `4.5 Å` of ligand; `32` ligand heavy atoms; `9` Vina torsions / `10` Matcha rotatable bonds including amide bond).

### Matcha Forward-Pass Parity (`t = 0.0`)

| Stage | `use_qk_bias` | Backend | `v_tr` max \|diff\| (cos) | `v_rot` max \|diff\| (cos) | `v_tor` (10/10) max \|diff\| (cos) | Zig ms | PyTorch CPU ms |
|-------|---------------|---------|--------------------------|---------------------------|-----------------------------------|--------|----------------|
| stage1 | `true` | CPU | `2.50e-06` (`1.000000`) | `5.84e-07` (`1.000000`) | `5.14e-06` (`1.000000`) | 544.9 | 57.6 |
| stage1 | `true` | Metal (new) | `5.09e-07` (`1.000000`) | `1.01e-06` (`1.000000`) | `5.53e-06` (`1.000000`) | **21.8** | 57.6 |
| stage2 | `false` | CPU | `2.88e-06` (`1.000000`) | `6.41e-07` (`1.000000`) | `4.11e-06` (`1.000000`) | 527.9 | 39.5 |
| stage2 | `false` | Metal (new) | `1.19e-06` (`1.000000`) | `9.09e-07` (`1.000000`) | `5.00e-06` (`1.000000`) | **23.3** | 39.5 |
| stage3 | `true` | CPU | `1.12e-06` (`1.000000`) | `5.92e-07` (`1.000000`) | `1.18e-06` (`1.000000`) | 524.1 | 40.4 |
| stage3 | `true` | Metal (new) | `1.28e-06` (`1.000000`) | `4.52e-07` (`1.000000`) | `5.03e-07` (`1.000000`) | **23.7** | 40.4 |

### Matcha Full 3-Stage Deterministic Euler ODE (10 steps/stage, 30 passes)

| Backend | Elapsed (ms) | Speedup vs old Metal | RMSD vs PyTorch (Å) | Max coord diff (Å) | RMSD vs input ref (Å) | Vina (kcal/mol) | GNINA score / aff | PB |
|---------|--------------|----------------------|---------------------|--------------------|-----------------------|-----------------|-------------------|----|
| Zig CPU (single-thread SIMD) | 16002.2 | 0.26× | `0.00001` | `0.00001` | 0.6355 | -6.683 | — | 7/7 |
| Zig Metal (before: per-kernel alloc+wait) | 4129.1 | 1.0× | `0.00001` | `0.00001` | 0.6355 | -6.683 | — | 7/7 |
| PyTorch CPU (Accelerate BLAS) | 1473.4 | 2.8× | — | — | 0.6355 | — | — | — |
| **Zig Metal (after: GPU-resident single-CB)** | **301.3** | **13.7×** | `0.00001` | `0.00001` | 0.6355 | -6.683 | `0.8287` / `6.679` | 7/7 |
| Zig Metal + `--refine-vina` | 295.7 | 14.0× | — | — | 1.185 | -8.277 | `0.7587` / `6.473` | 7/7 |

Steady-state standalone CLI (`n_samples = 3`, `--esm-weights --score-gnina`): ESM2-35M `42.1–46.0 ms`, Matcha 30-step ODE `294.7–303.0 ms` (`~9.8 ms/step`).

*(Note: Previous PyTorch CPU baseline was `1304.4 ms`; even against the faster run, `301.3 ms` is `4.3×` faster than PyTorch CPU.)*

### Standalone Pure-Zig ESM2-35M Parity (`1HVY` chain D, `287` aa vs HF `facebook/esm2_t12_35M_UR50D`)

| Backend | Time incl. load (ms) | Shape | Max \|diff\| | RMSE | Cosine sim |
|---------|----------------------|-------|--------------|------|------------|
| PyTorch CPU (in-process) | 223.7 (67.8 warm) | `(287, 480)` | — | — | — |
| Zig CPU (SIMD) | 974.5 | `(287, 480)` | `1.05e-05` | `8.08e-07` | `0.9999999` |
| **Zig Metal GPU** | **103.8** (42–46 warm) | `(287, 480)` | `1.36e-05` | `1.02e-06` | `1.0000000` |

### GNINA 3D CNN Parity (`1HVY_D16`, `[28, 48, 48, 48]` grid vs `RMeli/gnina-torch`)

| Model | `CNNscore` Zig (PyTorch) | \|diff\| | `CNNaffinity` Zig (PyTorch) | \|diff\| | Zig CLI ms | PyTorch ms |
|-------|--------------------------|----------|-----------------------------|----------|------------|------------|
| `dense` | `0.990788` (`0.990788`) | `4.13e-09` | `6.892953` (`6.892951`) | `1.51e-06` | 569 | 69 |
| `general_default2018_3` | `0.843120` (`0.843120`) | `2.28e-09` | `6.379067` (`6.379064`) | `3.39e-06` | 136 | 8 |
| `dense_3` | `0.993687` (`0.993687`) | `8.86e-10` | `7.249410` (`7.249410`) | `2.44e-08` | 576 | 60 |
| `crossdock_default2018` | `0.612912` (`0.612912`) | `1.18e-07` | `6.667401` (`6.667400`) | `9.40e-07` | 138 | 8 |
| `redock_default2018_2` | `0.833450` (`0.833450`) | `1.21e-07` | `6.554980` (`6.554982`) | `1.41e-06` | 138 | 8 |
| **`default` (5-model ensemble)** | **`0.854791`** (`0.854791`) | `3.21e-09` | **`6.748762`** (`6.748761`) | `6.32e-07` | 1520 | — |

Ensemble `CNNvariance`: Zig `0.090457` vs PyTorch `0.090457` (`|diff| = 3.25e-07`).

### Vina Score-Only Parity (`1HVY_D16` vs independent NumPy reference)

| Term | Zig | Python Reference | Abs Diff |
|------|-----|------------------|----------|
| `gauss1` | 85.987834 | 85.987834 | `2.40e-09` |
| `gauss2` | 1529.646720 | 1529.646720 | `4.53e-09` |
| `repulsion` | 2.592025 | 2.592025 | `3.68e-09` |
| `hydrophobic` | 43.103945 | 43.103945 | `1.42e-09` |
| `hbond` | 0.693881 | 0.693881 | `4.39e-09` |
| `e_inter` | -10.687508 | -10.687508 | `4.61e-09` |

`n_rot = 9`, `affinity = -7.00297 kcal/mol`, `e_intra = -0.48972 kcal/mol`, PoseBusters `7/7`.

### Vina Docking on `1HVY_D16`

- `--local-only`: affinity `-8.1652 kcal/mol` (`e_inter = -12.461`), RMSD to start pose `1.237 Å`, PoseBusters `7/7`.
- Global redocking (`--autobox-ligand`, `--exhaustiveness 16`, `--num-modes 9`): best mode `-10.1962 kcal/mol` (RMSD `10.262 Å`), mode 4 `-9.6598 kcal/mol` (RMSD `3.359 Å`); all 9/9 modes pass PoseBusters `7/7`.

## Scripts

```bash
# Export weights to ~/.cache/zdock/
uv run --python 3.12 --with "torch>=2.9.1,<2.11" --with "transformers==4.57.2" --with safetensors \
  python3 scripts/export_esm2_t12.py
uv run --python 3.12 --with "torch>=2.9.1,<2.11" --with numpy --with safetensors \
  python3 scripts/export_gnina.py

# Oracle verification
uv run --with numpy --with rdkit python3 scripts/verify_vina_oracle.py
uv run --python 3.12 --with "torch>=2.9.1,<2.11" --with "transformers==4.57.2" --with numpy \
  python3 scripts/verify_esm2_oracle.py
uv run --python 3.12 --with "torch>=2.9.1,<2.11" --with numpy --with safetensors \
  python3 scripts/verify_gnina_oracle.py
uv run --python 3.12 --with "torch>=2.9.1,<2.11" --with "transformers==4.57.2" \
  --with timm --with safetensors --with numpy --with rdkit --with scipy \
  --with networkx --with omegaconf --with prody --with biopython --with loguru \
  --with rich --with pyyaml --with posebusters --with pandas --with deli \
  --with spyrmsd python3 scripts/verify_matcha_oracle.py
```

## Survey: Additional Open Docking Models (`LULA-1`, `FABind+`)

- **`LULA-1` (`omtx/lula-1`, `omtx/lula-1.1` on Hugging Face)**: Open-weight under **Om LULA Community License 1.3** (not OSI-approved open source; permits local research/benchmarking/fine-tuning, restricts commercial local inference, hosted APIs, and bulk redistribution of outputs/embeddings). Not integrated into `zdock` due to licensing restrictions.
- **`FABind+` (`QizhiPei/FABind`)**: Permissive **MIT License** on GitHub. Regression-based pocket prediction + iterative docking GNN; good future candidate for pure-Zig porting, though it requires ESM2 + RDKit-style 2D/3D graph preprocessing and additional validation before inclusion.

## Limitations & Caveats

- **Matcha v2 input dimension & `use_qk_bias`**: All three released `LigandPro/Matcha` v2 checkpoints (`stage1/2/3`) take **480-d** `facebook/esm2_t12_35M_UR50D` embeddings (`protein_embedder.fc1` is `[480, 480]`). Per upstream `matcha/utils/inference_utils.py`, `stage1` and `stage3` use `use_qk_bias = true` whereas `stage2` uses `use_qk_bias = false`.
- **GNINA atom-typing validation scope**: `verify_gnina_oracle.py` validates exact 3D CNN inference parity (`|diff| <= 3.39e-06`) by feeding `zdock gnina`'s `[28, 48, 48, 48]` grid into `RMeli/gnina-torch`'s PyTorch models. Direct cross-check against the native C++ `gnina`/`libmolgrid` binary (OpenBabel atom typing for unusual protonation states, tautomer donor/acceptor rules, and non-standard residues) has not yet been performed because `libmolgrid` wheels are unavailable on macOS arm64.
- **GNINA CPU latency**: 3D CNN inference currently runs single-threaded on CPU (`~138 ms` for one `default2018` model, `~570 ms` for one `dense` model, `~1.52 s` for the 5-model ensemble including gridding). Moving `Conv3d` / pooling to Metal would reduce ensemble scoring to milliseconds if high-throughput rescoring is needed.
- **Vina-vs-CNN refinement trade-off on `1HVY_D16`**: Local Vina BFGS refinement on Matcha's pose improves Vina affinity (`-6.683 → -8.277 kcal/mol`) while shifting RMSD from `0.636 → 1.185 Å` and slightly lowering GNINA `CNNscore` (`0.8287 → 0.7587`, `CNNaffinity 6.679 → 6.473`), illustrating the expected objective mismatch between empirical Vina and CNN pose classifiers.
- **`1HVY_D16` global Vina redocking**: `1HVY_D16_protein.pdb` omits the co-crystallized dUMP cofactor of human thymidylate synthase, so global Vina search places the top-scoring mode (`-10.196 kcal/mol`) in the adjacent empty cofactor subpocket (`~10.3 Å` from the reference ligand), while mode 4 lands near the raltitrexed site (`3.359 Å`).
- **Deterministic Matcha ODE metric**: The `0.6355 Å` RMSD vs reference starts from the unrandomized `1HVY_D16_ligand_start_conf.sdf` pose solely to verify deterministic ODE parity against PyTorch (`0.00001 Å` RMSD between Zig and PyTorch); it is not a blind-docking benchmark score.
- **Pose clustering & PoseBusters**: Vina clustering uses symmetry-unaware heavy-atom RMSD (no graph automorphism), and PoseBusters checks cover 7 core geometric/steric criteria (no RDKit `ShapeTversky` volume overlap or 3D chirality inversion check yet).
