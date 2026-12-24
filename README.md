# zdock

Pure-Zig (`0.17.1`) molecular docking suite combining:

1. **Classical AutoDock Vina / smina engine** (`zdock vina`)
   - AutoDock Vina X-Score atom typing (`C_H`, `C_P`, `N_P`, `N_D`, `N_A`, `N_DA`, `O_P`, `O_D`, `O_A`, `O_DA`, `S_P`, `P_P`, `F_H`, `Cl_H`, `Br_H`, `I_H`, `Met_D`) derived via `zchem` connectivity, aromaticity, and hydrogen counts (ligand SDF) plus standard residue-atom typing (receptor PDB).
   - Rooted torsion tree (`T`, quaternion `q`, torsions `φ_1..φ_k`) with exact analytical forward kinematics and gradient backpropagation (`∂E/∂x_i → ∂E/∂T, ∂E/∂ω, ∂E/∂φ_j`).
   - Exact 5-term Vina potential (`gauss1`, `gauss2`, `repulsion`, `hydrophobic`, `hbond`, `8.0 Å` cutoff, torsion normalization `1 + 0.05846 * N_rot`).
   - Precomputed 3D trilinear affinity grids (`0.375 Å` spacing) with analytical trilinear gradients and exact intramolecular 1-4+ non-bonded pairs (graph distance `> 3`).
   - Multi-threaded Iterated Local Search (MC perturbations + Metropolis + BFGS with Armijo backtracking line search), RMSD pose clustering, `--score-only`, `--local-only`, `--center`/`--size`, and smina-style `--autobox-ligand`.
2. **Neural `LigandPro/Matcha` v2 docking engine** (`zdock matcha`)
   - Exact 260-tensor F32 safetensors loader (zero-copy mmap), `TimestepEmbedder`, `AtomEncoder` (`lig_feature_dims`), `ProteinEmbedder` (`480 → 480 → 320`), Uni-Mol `DistanceBias` (reduced lig-lig / lig-prot / prot-lig bias), 2 ligand + 12 complex `SelfAttentionDiTBlock` layers with adaLN-Zero (`use_qk_bias=true` for stages 1 & 3, `use_qk_bias=false` for stage 2), 2-layer RoPE `EsmEncoder` torsion decoder, and `R³ × SO(3) × SO(2)` Euler flow-matching ODE integration.
   - Pure-Zig ligand featurization and collinear rotatable-bond mask construction matching upstream `preprocessing.py` and `bond_processing.py`.
   - Self-contained Apple Metal GPU backend (`dlopen` + `objc_msgSend`, runtime MSL compilation, no Xcode deps) plus SIMD CPU backend (`--cpu`).
   - Hybrid `--refine-vina` local BFGS refinement on top Matcha poses.
3. **Pure-Zig PoseBusters-style sanity filters** (`src/posebusters.zig`)
   - 7 checks via `zchem`: `all_atoms_connected`, `not_too_far_away`, `no_protein_clash`, `no_internal_clash`, `bond_lengths_within_bounds`, `bond_angles_within_bounds`, `aromatic_ring_flatness`.

## Build

Requires Zig `0.17.1` and sibling repo `../zchem`.

```bash
zig build -Doptimize=ReleaseFast
zig build test --summary all
```

## Usage

### Classical Vina / smina

```bash
# Score only with term breakdown
./zig-out/bin/zdock vina -r receptor.pdb -l ligand.sdf --score-only

# Autobox redocking (smina-style)
./zig-out/bin/zdock vina -r receptor.pdb -l ligand.sdf --autobox-ligand ref.sdf \
  --exhaustiveness 16 --num-modes 9 -o docked.sdf

# Local BFGS refinement from input pose
./zig-out/bin/zdock vina -r receptor.pdb -l ligand.sdf --local-only -o refined.sdf
```

### Neural Matcha v2

Official checkpoints (`stage1`, `stage2`, `stage3`, ~113 MB each) are downloaded to `~/.cache/zdock/matcha/stage{1,2,3}/model.safetensors` from `LigandPro/Matcha` on Hugging Face (never committed to git).

```bash
# 3-stage Euler ODE docking on Apple Metal GPU with optional Vina local refinement
./zig-out/bin/zdock matcha -r receptor.pdb -l ligand.sdf --esm-emb esm_t12.npy \
  --chains D --weights-dir ~/.cache/zdock/matcha --num-steps 10 --gpu --refine-vina -o matcha.sdf
```

## Oracle Verification (`1HVY_D16`, Apple M5 Ultra)

Test complex: `1HVY_D16` from `LigandPro/Matcha` (`9,276` receptor heavy atoms across chains A–D; chain D = `287` residues within `4.5 Å` of ligand; `32` ligand heavy atoms; `9` Vina torsions / `10` Matcha rotatable bonds including amide bond). Real `facebook/esm2_t12_35M_UR50D` (`480`-d) residue embeddings were used.

### Matcha Forward-Pass Parity (`t = 0.0`)

| Stage | `use_qk_bias` | Backend | `v_tr` max \|diff\| (cos) | `v_rot` max \|diff\| (cos) | `v_tor` (10/10) max \|diff\| (cos) | Zig ms | PyTorch CPU ms |
|-------|---------------|---------|--------------------------|---------------------------|-----------------------------------|--------|----------------|
| stage1 | `true` | CPU | `2.50e-06` (`1.000000`) | `5.84e-07` (`1.000000`) | `5.14e-06` (`1.000000`) | 529.3 | 43.9 |
| stage1 | `true` | Metal | `1.07e-06` (`1.000000`) | `7.67e-07` (`1.000000`) | `5.29e-06` (`1.000000`) | 153.0 | 43.9 |
| stage2 | `false` | CPU | `2.88e-06` (`1.000000`) | `6.41e-07` (`1.000000`) | `4.11e-06` (`1.000000`) | 527.6 | 40.5 |
| stage2 | `false` | Metal | `9.24e-07` (`1.000000`) | `5.22e-07` (`1.000000`) | `4.37e-06` (`1.000000`) | 150.1 | 40.5 |
| stage3 | `true` | CPU | `1.12e-06` (`1.000000`) | `5.92e-07` (`1.000000`) | `1.18e-06` (`1.000000`) | 534.9 | 44.4 |
| stage3 | `true` | Metal | `1.19e-06` (`1.000000`) | `8.20e-08` (`1.000000`) | `6.33e-07` (`1.000000`) | 147.8 | 44.4 |

### Matcha Full 3-Stage Deterministic Euler ODE Parity (10 steps/stage, 30 passes)

| Backend | Elapsed (ms) | RMSD vs PyTorch (Å) | Max coord diff (Å) | RMSD vs input ref (Å) | Vina affinity (kcal/mol) | PoseBusters |
|---------|--------------|---------------------|--------------------|-----------------------|--------------------------|-------------|
| PyTorch CPU (Accelerate) | 1304.4 | — | — | 0.6355 | — | — |
| Zig CPU (single-thread SIMD) | 15912.7 | `0.00001` | `0.00001` | 0.6355 | -6.683 | 7/7 |
| Zig Metal GPU | 4129.1 | `0.00001` | `0.00001` | 0.6355 | -6.683 | 7/7 |
| Zig Metal + `--refine-vina` | 4019.3 | — | — | 1.2060 | -8.287 | 7/7 |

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
uv run --with numpy --with rdkit python3 scripts/verify_vina_oracle.py

uv run --python 3.12 --with "torch>=2.9.1,<2.11" --with "transformers==4.57.2" \
  --with timm --with safetensors --with numpy --with rdkit --with scipy \
  --with networkx --with omegaconf --with prody --with biopython --with loguru \
  --with rich --with pyyaml --with posebusters --with pandas --with deli \
  --with spyrmsd python3 scripts/verify_matcha_oracle.py
```

## Limitations & Caveats

- **Actual Matcha v2 checkpoint input dimension**: All three released `LigandPro/Matcha` v2 checkpoints (`stage1/2/3`) take **480-d** `facebook/esm2_t12_35M_UR50D` embeddings (`protein_embedder.fc1` is `[480, 480]`), not 1280-d ESM2-t33 embeddings.
- **Per-stage `use_qk_bias` difference**: Per upstream `matcha/utils/inference_utils.py`, `stage1` and `stage3` use `use_qk_bias = true` whereas `stage2` uses `use_qk_bias = false`.
- **Precomputed ESM2 embeddings**: `zdock matcha` currently loads residue embeddings via `--esm-emb <path.npy>` (float32 `[N_res, 480]`); integrated Zig ESM2-t12 inference via `zfold` is not yet wired.
- **Performance headroom**: Metal GPU (`4.13 s` for 30 passes) is `3.9×` faster than Zig's single-threaded SIMD CPU path (`15.91 s`), but still `~3.2×` slower than PyTorch CPU (Accelerate BLAS, `1.30 s`) because `metal_matcha.zig` allocates/copies buffers and calls `waitUntilCompleted` per kernel rather than caching weight buffers and encoding full transformer blocks into a single command buffer.
- **`1HVY_D16` global Vina redocking**: `1HVY_D16_protein.pdb` omits the co-crystallized dUMP cofactor of human thymidylate synthase, so global Vina search places the top-scoring mode (`-10.196 kcal/mol`) in the adjacent empty cofactor subpocket (`~10.3 Å` from the reference ligand), while mode 4 lands near the raltitrexed site (`3.359 Å`).
- **Deterministic Matcha ODE metric**: The `0.6355 Å` RMSD vs reference in the Matcha parity test starts from the unrandomized `1HVY_D16_ligand_start_conf.sdf` pose solely to verify deterministic ODE parity against PyTorch (`0.00001 Å` RMSD between Zig and PyTorch); it is not a blind-docking benchmark score.
- **Pose clustering & PoseBusters**: Vina clustering uses symmetry-unaware heavy-atom RMSD (no graph automorphism), and PoseBusters checks cover 7 core geometric/steric criteria (no RDKit `ShapeTversky` volume overlap or 3D chirality inversion check yet).
