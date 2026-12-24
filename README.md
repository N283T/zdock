# zdock

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25595746.svg)](https://doi.org/10.5281/zenodo.25595746)

Pure-Zig (`0.17.1`) molecular docking suite combining:

1. **Classical AutoDock Vina / smina engine** (`zdock vina`)
   - AutoDock Vina X-Score atom typing (`C_H`, `C_P`, `N_P`, `N_D`, `N_A`, `N_DA`, `O_P`, `O_D`, `O_A`, `O_DA`, `S_P`, `P_P`, `F_H`, `Cl_H`, `Br_H`, `I_H`, `Met_D`) derived via `zchem` connectivity, aromaticity, and hydrogen counts (ligand SDF) plus standard residue-atom typing (receptor PDB).
   - Rooted torsion tree (`T`, quaternion `q`, torsions `φ_1..φ_k`) with exact analytical forward kinematics and gradient backpropagation (`∂E/∂x_i → ∂E/∂T, ∂E/∂ω, ∂E/∂φ_j`).
   - Exact 5-term Vina potential (`gauss1`, `gauss2`, `repulsion`, `hydrophobic`, `hbond`, `8.0 Å` cutoff, torsion normalization `1 + 0.05846 * N_rot`).
   - Precomputed 3D trilinear affinity grids (`0.375 Å` spacing) with analytical trilinear gradients and exact intramolecular 1-4+ non-bonded pairs (graph distance `> 3`).
   - Multi-threaded Iterated Local Search (MC perturbations + Metropolis + BFGS with Armijo backtracking line search), RMSD pose clustering, `--score-only`, `--local-only`, `--center`/`--size`, smina-style `--autobox-ligand`, **`--ligands library.sdf` grid-reused virtual screening**, and optional **`--score-gnina`**.
2. **Neural `LigandPro/Matcha` v2 docking engine** (`zdock matcha`)
   - Exact 260-tensor F32 safetensors loader (zero-copy mmap), `TimestepEmbedder`, `AtomEncoder` (`lig_feature_dims`), `ProteinEmbedder` (`480 → 480 → 320`), Uni-Mol `DistanceBias` (reduced lig-lig / lig-prot / prot-lig bias), 2 ligand + 12 complex `SelfAttentionDiTBlock` layers with adaLN-Zero (`use_qk_bias=true` for stages 1 & 3, `use_qk_bias=false` for stage 2), 2-layer RoPE `EsmEncoder` torsion decoder, and `R³ × SO(3) × SO(2)` Euler flow-matching ODE integration.
   - **GPU-resident single-command-buffer Apple Metal backend** (`src/metal_matcha.zig`): pre-uploads all weights once at stage load, reuses unified-memory scratch buffers across steps, uses `simdgroup_float8x8` FP32 GEMM, fused LayerNorm+adaLN, fused activations (`SiLU`, exact `erf` `GELU`, `tanh` `GELU`), on-GPU `DistanceBias` feature generation & scatter, and zero-barrier register-resident `float4` online-softmax attention (`biased_mha_d40`, `biased_mha_d24`). Each full `forwardStep` submits **one** `MTLCommandBuffer`.
   - **Multi-pose blind docking** (`--num-poses N`, `--blind`, `--tr-std`, `--seed`): initializes poses from Matcha's training prior (`tr ~ N(center, tr_std²)`, `rot ~ Uniform(SO(3))`, `tor ~ Uniform(-π, π)`), runs all 3 ODE stages, and ranks poses by GNINA `CNNscore` descending (with `--score-gnina`) or Vina affinity ascending.
   - Hybrid `--refine-vina` local BFGS refinement and GPU-accelerated `--score-gnina` 3D CNN rescoring.
3. **Standalone pure-Zig ESM2-35M encoder** (`src/esm2_t12.zig`, `zdock esm2`, `--esm-weights`)
   - Full `facebook/esm2_t12_35M_UR50D` encoder (`12` layers, `d = 480`, `20` heads, `head_dim = 24`, `FFN = 1920`, Pre-LN `eps = 1e-5`, split-half RoPE, exact GELU, HF `token_dropout` scale `0.88`).
   - Runs natively from raw `.pdb + .sdf` with **zero Python runtime dependency** (both Apple Metal GPU and SIMD CPU fallback).
4. **Pure-Zig & Metal GPU GNINA 3D CNN pose & affinity scorer** (`src/gnina.zig`, `src/metal_gnina.zig`, `zdock gnina`, `--score-gnina`)
   - `libmolgrid`-compatible `[28, 48, 48, 48]` atomic density gridding (`dimension = 23.5 Å`, `resolution = 0.5 Å`, `14` `completerec` + `14` `completelig` smina channels, piecewise Gaussian + C¹ quadratic kernel with `grm = 1.0`, `frm = 1.5`).
   - Supports both `Default2018Affinity` (`crossdock_default2018`, `general_default2018_3`, `redock_default2018_2`) and `DenseAffinity` (`dense`, `dense_3`), plus the official GNINA 2021 5-model `default` ensemble (`CNNscore`, `CNNaffinity`, `CNNvariance`).
   - **Apple Metal GPU backend (`src/metal_gnina.zig`)**: shares `metal_matcha.MetalContext`, performs deterministic zero-atomic GPU grid splatting, fuses pre-activation `BatchNorm3d` + `Conv3d(3×3×3)` + `ReLU` + zero-copy DenseNet channel concatenation, and encodes grid generation + all 5 models in **one `MTLCommandBuffer`** (`1,445.6 ms` CPU → **`24.0 ms` Metal**, **`60.2×` speedup**).
5. **Pure-Zig PoseBusters-style sanity filters** (`src/posebusters.zig`)
   - 7 checks via `zchem`: `all_atoms_connected`, `not_too_far_away`, `no_protein_clash`, `no_internal_clash`, `bond_lengths_within_bounds`, `bond_angles_within_bounds`, `aromatic_ring_flatness`.

## Build

Requires Zig `0.17.1` (`build.zig.zon` fetches the pinned public [`N283T/zchem`](https://github.com/N283T/zchem) dependency automatically). **Platform focus:** GPU acceleration and kernel tuning currently prioritize **macOS / Apple Silicon (Metal)**; the CPU backend runs cross-platform.

```bash
zig build -Doptimize=ReleaseFast
zig build test --summary all
```

## Usage

### Classical Vina / smina (+ Metal GNINA & library screening)

```bash
# Score only with term breakdown and GNINA 5-model ensemble (Metal GPU)
./zig-out/bin/zdock vina -r receptor.pdb -l ligand.sdf --score-only --score-gnina --gpu

# Multi-ligand virtual screening reusing a single 3D receptor affinity grid
./zig-out/bin/zdock vina -r receptor.pdb --ligands library.sdf --autobox-ligand ref.sdf --score-only

# Autobox redocking (smina-style)
./zig-out/bin/zdock vina -r receptor.pdb -l ligand.sdf --autobox-ligand ref.sdf \
  --exhaustiveness 16 --num-modes 9 --score-gnina -o docked.sdf
```

### Standalone Neural Matcha v2 (zero Python deps, `< 500 ms` end-to-end)

Weights are cached under `~/.cache/zdock/` (never committed to git):
- Matcha checkpoints (`stage{1,2,3}/model.safetensors`, ~113 MiB each) from `LigandPro/Matcha`
- ESM2-35M (`esm2_t12_35m/model.safetensors`, 126.9 MiB) via `scripts/export_esm2_t12.py`
- GNINA 5-model ensemble (`gnina/safetensors/*.safetensors`, ~10.2 MB total) via `scripts/export_gnina.py`

```bash
# Full zero-Python pipeline (~357 ms compute total on M5 Ultra):
# raw PDB + SDF -> ESM2-35M -> 3-stage Matcha -> Vina refine -> 5-model GNINA -> PoseBusters
./zig-out/bin/zdock matcha -r receptor.pdb -l ligand.sdf \
  --esm-weights ~/.cache/zdock/esm2_t12_35m/model.safetensors \
  --chains D --num-steps 10 --gpu --refine-vina --score-gnina -o matcha.sdf

# Multi-pose true blind docking ranked by GNINA CNNscore
./zig-out/bin/zdock matcha -r receptor.pdb -l ligand.sdf \
  --esm-weights ~/.cache/zdock/esm2_t12_35m/model.safetensors \
  --chains D --num-poses 8 --blind --tr-std 15.0 --seed 42 \
  --gpu --score-gnina -o blind_ranked.sdf

# Standalone ESM2-35M / GNINA
./zig-out/bin/zdock esm2 --weights ~/.cache/zdock/esm2_t12_35m/model.safetensors --seq <AA...> --gpu -o emb.npy
./zig-out/bin/zdock gnina -r receptor.pdb -l ligand.sdf --cnn default --gpu
```

## Oracle Verification & Benchmarks (`1HVY_D16`, Apple M5 Ultra)

Test complex: `1HVY_D16` from `LigandPro/Matcha` (`9,276` receptor heavy atoms across chains A–D; chain D = `287` residues within `4.5 Å` of ligand; `32` ligand heavy atoms; `9` Vina torsions / `10` Matcha rotatable bonds).

### End-to-End Zero-Python Pipeline Latency (`zdock matcha`, excl. weight load)

| Stage | Device | Elapsed (ms) |
|-------|--------|--------------|
| Standalone ESM2-35M (`287` aa) | Metal GPU | **21.5** (14.6–21.5) |
| Matcha 3-stage ODE (30 steps) | Metal GPU | **296.2** (288.4–297.3) |
| Exact Vina BFGS refinement | CPU | **24.3** (13.4–26.9) |
| GNINA 5-model `default` (grid + 5 CNNs) | Metal GPU | **14.7** (13.4–15.2) |
| PoseBusters (7 checks) | CPU | `< 0.1` |
| **Total compute pipeline** | **Hybrid Metal+CPU** | **`357.2 ms`** |

### Matcha Forward-Pass Parity (`t = 0.0`)

| Stage | `use_qk_bias` | Backend | `v_tr` max \|diff\| (cos) | `v_rot` max \|diff\| (cos) | `v_tor` (10/10) max \|diff\| (cos) | Zig ms | PyTorch CPU ms |
|-------|---------------|---------|--------------------------|---------------------------|-----------------------------------|--------|----------------|
| stage1 | `true` | CPU | `2.50e-06` (`1.000000`) | `5.84e-07` (`1.000000`) | `5.14e-06` (`1.000000`) | 544.9 | 57.6 |
| stage1 | `true` | Metal | `5.09e-07` (`1.000000`) | `1.01e-06` (`1.000000`) | `5.53e-06` (`1.000000`) | **21.8** | 57.6 |
| stage2 | `false` | CPU | `2.88e-06` (`1.000000`) | `6.41e-07` (`1.000000`) | `4.11e-06` (`1.000000`) | 527.9 | 39.5 |
| stage2 | `false` | Metal | `1.19e-06` (`1.000000`) | `9.09e-07` (`1.000000`) | `5.00e-06` (`1.000000`) | **23.3** | 39.5 |
| stage3 | `true` | CPU | `1.12e-06` (`1.000000`) | `5.92e-07` (`1.000000`) | `1.18e-06` (`1.000000`) | 524.1 | 40.4 |
| stage3 | `true` | Metal | `1.28e-06` (`1.000000`) | `4.52e-07` (`1.000000`) | `5.03e-07` (`1.000000`) | **23.7** | 40.4 |

### Matcha Full 3-Stage Deterministic Euler ODE (10 steps/stage, 30 passes)

| Backend | Elapsed (ms) | Speedup vs old Metal | RMSD vs PyTorch (Å) | Max coord diff (Å) | RMSD vs ref (Å) | PB |
|---------|--------------|----------------------|---------------------|--------------------|-----------------|----|
| Zig CPU (single-thread SIMD) | 16002.2 | 0.26× | `0.00001` | `0.00001` | 0.6355 | 7/7 |
| Zig Metal (Wave 1 old) | 4129.1 | 1.0× | `0.00001` | `0.00001` | 0.6355 | 7/7 |
| PyTorch CPU (Accelerate BLAS) | 1473.4 | 2.8× | — | — | 0.6355 | — |
| **Zig Metal (GPU-resident single-CB)** | **301.3** | **13.7×** | `0.00001` | `0.00001` | 0.6355 | 7/7 |

### True Blind Multi-Pose Matcha (`--blind --num-poses 8 --seed 42 --score-gnina`)

Randomized initial pose: `tr ~ N(0, tr_std²)` (protein-centered, no pocket center), `rot ~ Uniform(SO(3))`, `tor ~ Uniform(-π, π)` across all 10 rotatable bonds. Ranked by GNINA `CNNscore`.

| Condition | Top-1 RMSD (Å) | Top-5 best RMSD (Å) | Range (Å) | Top-1 `CNNscore` / `CNNaff` | Top-1 Vina (kcal/mol) | PB | Total ms |
|-----------|----------------|---------------------|-----------|-----------------------------|-----------------------|----|----------|
| `tr_std = 5.0 Å`, no refine | `0.659` | `0.493` | `0.483–0.868` | `0.8254` / `6.670` | `-6.737` | 8/8 | 2448.2 |
| `tr_std = 15.0 Å`, no refine | **`0.656`** | **`0.475`** | `0.475–0.866` | `0.8275` / `6.665` | `-6.790` | 8/8 | 2440.9 |
| `tr_std = 5.0 Å`, `+refine-vina` | `1.263` | `1.208` | `1.208–1.921` | `0.7995` / `6.558` | `-8.312` | 8/8 | 2601.5 |
| `tr_std = 15.0 Å`, `+refine-vina` | `1.255` | `1.208` | `1.208–1.882` | `0.8000` / `6.542` | `-8.315` | 8/8 | 3977.8 |

*(Notable ranking result: on the refined `tr_std = 5.0 Å` run, the lowest Vina score `-8.684 kcal/mol` corresponded to the worst RMSD pose `1.921 Å`, whereas GNINA `CNNscore` ranked `1.263 Å` #1 and pushed the `1.834/1.921 Å` poses to ranks #7–#8.)*

### Standalone Pure-Zig ESM2-35M Parity (`1HVY` chain D, `287` aa vs HF `facebook/esm2_t12_35M_UR50D`)

| Backend | Time incl. load (ms) | Shape | Max \|diff\| | RMSE | Cosine sim |
|---------|----------------------|-------|--------------|------|------------|
| PyTorch CPU (in-process) | 223.7 (67.8 warm) | `(287, 480)` | — | — | — |
| Zig CPU (SIMD) | 974.5 | `(287, 480)` | `1.05e-05` | `8.08e-07` | `0.9999999` |
| **Zig Metal GPU** | **103.8** (14.6–21.5 warm) | `(287, 480)` | `1.36e-05` | `1.02e-06` | `1.0000000` |

### GNINA 3D CNN Parity & Metal Speedup (`1HVY_D16`, `[28, 48, 48, 48]` vs `RMeli/gnina-torch`)

| Model | Backend | `CNNscore` (\|diff\|) | `CNNaffinity` (\|diff\|) | Infer ms | CLI ms | PyTorch ms |
|-------|---------|-----------------------|--------------------------|----------|--------|------------|
| `dense` | CPU / **Metal** | `0.990788` (`4.13e-09` / `4.13e-09`) | `6.892953` / `6.892952` (`1.51e-06` / `5.12e-07`) | 538.8 / **15.7** | 551 / **57** | 69 |
| `general_default2018_3` | CPU / **Metal** | `0.843120` (`2.28e-09` / `4.23e-08`) | `6.379067` / `6.379065` (`3.39e-06` / `1.39e-06`) | 120.9 / **5.1** | 131 / **51** | 8 |
| `dense_3` | CPU / **Metal** | `0.993687` (`8.86e-10` / `8.86e-10`) | `7.249410` / `7.249411` (`2.44e-08` / `9.24e-07`) | 543.2 / **13.2** | 554 / **58** | 59 |
| `crossdock_default2018` | CPU / **Metal** | `0.612912` (`1.18e-07` / `1.78e-07`) | `6.667401` (`9.40e-07` / `9.40e-07`) | 119.9 / **5.4** | 130 / **49** | 7 |
| `redock_default2018_2` | CPU / **Metal** | `0.833450` (`1.21e-07` / `1.79e-07`) | `6.554980` / `6.554982` (`1.41e-06` / `8.53e-09`) | 122.1 / **5.2** | 131 / **46** | 7 |
| **`default` (5-model)** | CPU | `0.854791` (`3.21e-09`) | `6.748762` (`6.32e-07`) | 1445.6 | 1456 | — |
| **`default` (5-model)** | **Metal** | **`0.854791`** (`5.68e-08`) | **`6.748762`** (`6.32e-07`) | **24.0** (**60.2×**) | **74** (**19.7×**) | — |

Ensemble `CNNvariance`: CPU `0.090457` (`|diff| = 3.25e-07`), Metal `0.090457` (`|diff| = 2.48e-08`).

### Vina Score-Only & Screening (`1HVY_D16`)

| Term | Zig | Python Reference | Abs Diff |
|------|-----|------------------|----------|
| `gauss1` | 85.987834 | 85.987834 | `2.40e-09` |
| `gauss2` | 1529.646720 | 1529.646720 | `4.53e-09` |
| `repulsion` | 2.592025 | 2.592025 | `3.68e-09` |
| `hydrophobic` | 43.103945 | 43.103945 | `1.42e-09` |
| `hbond` | 0.693881 | 0.693881 | `4.39e-09` |
| `e_inter` | -10.687508 | -10.687508 | `4.61e-09` |

`n_rot = 9`, `affinity = -7.00297 kcal/mol`, `e_intra = -0.48972 kcal/mol`, PoseBusters `7/7`.
- `--local-only`: affinity `-8.1652 kcal/mol` (`e_inter = -12.461`), RMSD to start pose `1.237 Å`, PoseBusters `7/7`.
- Global redocking (`--autobox-ligand`, `--exhaustiveness 16`, `--num-modes 9`): best mode `-10.1962 kcal/mol` (RMSD `10.262 Å`), mode 4 `-9.6598 kcal/mol` (RMSD `3.359 Å`); all 9/9 modes pass PoseBusters `7/7`.
- Multi-ligand screening (`--ligands` 1,000 copies of `1HVY_D16`, `--score-only`): shared 17-type `AffinityGrid` build `719.0 ms`, pre-featurized trilinear grid scoring **`0.13 ms`** (`7.95M lig/s` lookup rate; excludes SDF parsing and torsion-tree setup).

## Scripts

```bash
# Export weights to ~/.cache/zdock/
uv run --python 3.12 --with "torch>=2.9.1,<2.11" --with "transformers>=4.57,<5" --with safetensors \
  python3 scripts/export_esm2_t12.py
uv run --python 3.12 --with "torch>=2.9.1,<2.11" --with numpy --with safetensors \
  python3 scripts/export_gnina.py

# Oracle verification
uv run --with numpy --with rdkit python3 scripts/verify_vina_oracle.py
uv run --python 3.12 --with "torch>=2.9.1,<2.11" --with "transformers>=4.57,<5" --with numpy \
  python3 scripts/verify_esm2_oracle.py
uv run --python 3.12 --with "torch>=2.9.1,<2.11" --with numpy --with safetensors \
  python3 scripts/verify_gnina_oracle.py
uv run --python 3.12 --with "torch>=2.9.1,<2.11" --with "transformers>=4.57,<5" \
  --with timm --with safetensors --with numpy --with rdkit --with scipy \
  --with networkx --with omegaconf --with prody --with biopython --with loguru \
  --with rich --with pyyaml --with posebusters --with pandas --with deli \
  --with spyrmsd python3 scripts/verify_matcha_oracle.py
```

## Survey: Additional Open Docking Models (`LULA-1`, `FABind+`)

- **`LULA-1` (`omtx/lula-1`, `omtx/lula-1.1` on Hugging Face)**: Open-weight under **Om LULA Community License 1.3** (not OSI-approved open source; permits local research/benchmarking/fine-tuning, restricts commercial local inference, hosted APIs, and bulk redistribution of outputs/embeddings). Not integrated into `zdock` due to licensing restrictions.
- **`FABind+` (`QizhiPei/FABind`)**: Permissive **MIT License** on GitHub. Regression-based pocket prediction + iterative docking GNN; good future candidate for pure-Zig porting, though it requires ESM2 + RDKit-style 2D/3D graph preprocessing and additional validation before inclusion.

## Limitations & Caveats

- **`transformers<5` pin for Matcha oracle**: `verify_matcha_oracle.py` requires `transformers<5` because unpinned `transformers` 5.x breaks Matcha's upstream `tor_decoder` (`EsmModel` rotary API changes).
- **Matcha v2 input dimension & `use_qk_bias`**: All three released `LigandPro/Matcha` v2 checkpoints (`stage1/2/3`) take **480-d** `facebook/esm2_t12_35M_UR50D` embeddings (`protein_embedder.fc1` is `[480, 480]`). `stage1`/`stage3` use `use_qk_bias = true`; `stage2` uses `use_qk_bias = false`.
- **GNINA atom-typing validation scope**: `verify_gnina_oracle.py` validates exact 3D CNN inference parity (`<= 1.39e-06` across all 5 models on both CPU and Metal GPU) against `RMeli/gnina-torch` using `zdock`'s `[28, 48, 48, 48]` grid. Direct cross-check against native C++ `gnina`/`libmolgrid` (OpenBabel atom typing for unusual protonation states / tautomers) has not yet been performed because `libmolgrid` wheels are unavailable on macOS arm64.
- **Vina-vs-CNN refinement trade-off on `1HVY_D16`**: Local Vina BFGS refinement on Matcha poses improves Vina affinity (`-6.79 → -8.32 kcal/mol`) while shifting RMSD outward (`0.66 → 1.26 Å`) and slightly lowering GNINA `CNNscore` (`0.8275 → 0.8000`).
- **Blind docking scope**: The `--blind` benchmark above tests a single complex (`1HVY_D16`, chain D) where `tr_std = 15.0 Å` perturbations are still centered on the chain-D Cα centroid (which is near the binding pocket of a compact 287-aa monomer). Multi-domain / full-tetramer blind benchmarks (CASF / PoseBusters-v2) are needed before generalizing Top-1 recovery rates.
- **Virtual screening throughput caveat**: The `7.95M lig/s` `grid-score` rate measures pre-featurized `0.375 Å` trilinear lookup (`-6.484` vs exact `-7.003 kcal/mol` due to grid interpolation error) and excludes one-time 17-type grid build (`719 ms`), SDF parsing, and torsion-tree construction.
- **`1HVY_D16` global Vina redocking**: `1HVY_D16_protein.pdb` omits the co-crystallized dUMP cofactor of human thymidylate synthase, so global Vina search places the top-scoring mode (`-10.196 kcal/mol`) in the adjacent empty cofactor subpocket (`~10.3 Å` from the reference ligand), while mode 4 lands near the raltitrexed site (`3.359 Å`).
- **Pose clustering & PoseBusters**: Vina clustering uses symmetry-unaware heavy-atom RMSD (no graph automorphism), and PoseBusters checks cover 7 core geometric/steric criteria (no RDKit `ShapeTversky` volume overlap or 3D chirality inversion check yet).
