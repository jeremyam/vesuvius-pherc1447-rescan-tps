# PHerc1447 8.139 µm Rescan Registration (Schema 1.3.0)

Reproducible CPU-only affine + thin-plate-spline (TPS) registration mapping the December 23, 2026 **8.139 µm (99 keV, 1.6 m)** rescan of **PHerc. 1447** (`20261223111419`) onto the original May 2025 **8.640 µm (116 keV, 1.2 m)** volume (`20250521151220`), by Jeremy Menicucci, emitted in official Vesuvius Challenge **schema 1.3.0** format (including the inverse TPS deformation and round-trip error check).

- **Moving volume:** `PHerc1447/volumes/20261223111419-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr`
- **Fixed volume:** `PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr`
- **Transform output:** `outputs/transforms/PHerc1447/20261223111419-to-20250521151220-r1/fit/transform.json`
- **Direction:** `p_fixed = M @ [p_moving, 1] + TPS(p_moving)` (XYZ order, level-0 voxels). The `deformation.inverse` block maps `p_fixed -> p_moving`.

---

## Scope & Credit to Prior Work

### Ten main Dec 23 PAG scrolls — use HARMOS
For the ten main December 23, 2026 PAG-reconstructed volumes discussed in [ScrollPrize/villa#3139](https://github.com/ScrollPrize/villa/issues/3139), **[HARMOS](https://github.com/AndreasHad04/vctomo-align)** by `@AndreasHad04` (MIT license, covering 19 scrolls including `PHerc1447/20261223155235-to-20250521151220`) is more accurate than our earlier affine fits (pooled held-out median **0.260** vs **0.449** level-0 voxels across 475 held-out points on all ten scrolls, winning on every scroll), and `@campbelltron1` explicitly recommended HARMOS in `#3139` (Dec 29, 2026 UTC). Those ten scrolls are excluded from this package.

### Separate 8.139 µm PHerc1447 scan (`20261223111419`) — prior-art status (checked Dec 30, 2026)
- **Vesuvius public S3 bucket (`vesuvius-challenge-open-data`):** No `PHerc1447/transforms/` prefix exists as of Dec 30, 2026 (`KeyCount=0`).
- **HARMOS (`AndreasHad04/vctomo-align`, HEAD `b9b835f6`):** Does not include a transform for `20261223111419`.
- **ScrollPrize/villa#3139:** No transform for `20261223111419` has been posted in the issue thread.
- **Earlier public community repositories covering `20261223111419`:**
  - **[ckchmod/pherc1447-rescan](https://github.com/ckchmod/pherc1447-rescan)** (GitHub, MIT, published Dec 25, 2026 UTC): publishes a schema 1.3.0 transform in the reverse direction (`20250521151220 -> 20261223111419`, with inverse), reporting 0.861 median / 1.566 p90 / 3.054 max in target (8.139 µm) voxels across 48 held-out sites, plus a transferred `w058` tifxyz mesh and offline HTML viewer.
  - **[NicholasWierenga/vesuvius-remount-1447](https://github.com/NicholasWierenga/vesuvius-remount-1447)** (GitHub, created Dec 26, 2026 00:52 UTC, i.e. Dec 25, 2026 ET): "Map points, surfaces and CT crops from both 116 keV reconstructions of PHerc. 1447 into the separate 99 keV scan." Fits 4,429 direct local correspondences between the sharper 116 keV reconstruction (`20261223155235`) and the 99 keV scan, with an extra stage for coordinates on the original `20250521151220` reconstruction, plus transferred tifxyz meshes.
  - **[RDS777/pherc1447-two-scans](https://huggingface.co/RDS777/pherc1447-two-scans)** (Hugging Face, created Dec 28, 2026 UTC, updated Dec 28, 2026 UTC): publishes a rigid + z-axis cubic spline transform (339 matched 256³ blocks, ~1 voxel median error) and tifxyz transfer utility.

**Comparison on shared points.** The README of [RDS777/pherc1447-two-scans](https://huggingface.co/RDS777/pherc1447-two-scans) reports a 100-point three-way comparison in which all three tools returned positions for the same 100 points in its `check_results.json`. Errors there are 3D distances in old-scan voxels, as median / 95th percentile / maximum:

| Transform | Median | p95 | Max |
|---|---:|---:|---:|
| [NicholasWierenga/vesuvius-remount-1447](https://github.com/NicholasWierenga/vesuvius-remount-1447) (via the intermediate reconstruction) | **0.403** | 1.474 | 1.926 |
| [ckchmod/pherc1447-rescan](https://github.com/ckchmod/pherc1447-rescan) (supplied model) | 0.972 | 2.227 | 2.676 |
| [RDS777/pherc1447-two-scans](https://huggingface.co/RDS777/pherc1447-two-scans) | 1.067 | 2.176 | 2.702 |
| This package (schema 1.3.0 inverse, old → new), scored here the same way | 1.407 | 2.746 | 3.601 |

We scored this transform on those same 100 points with `eval_rds777_check.py` (`outputs/rds777_check_eval.json`), following the comparison as RDS777's README describes it: for each old point `c` and measured shift `d`, the prediction at `c` is compared with `align.old_to_new(c + d)`, and the distance is scaled by 8.139/8.640. The script first recomputes RDS777's own row and reproduces **1.067 / 2.176 / 2.702** exactly. The 100 points span old `z = 1680..22416`, and none coincides with our 86 landmarks (nearest landmark 109.5 voxels away, median 1,013).

**This package is an independent cross-check, not the most accurate transform for this scan.** On RDS777's shared points it has the largest error of the four. Its contribution is a reproducible, single-command, schema 1.3.0 fit in the `<new>-to-<old>` layout used by existing bucket transforms (e.g., `PHerc0125/transforms/20261202110721-to-20250821151825-r1/fit/transform.json`).

---

## Method

1. **Coarse alignment (level 5):** Rescales the moving level-5 volume by the nominal voxel ratio (`8.139 / 8.640 = 0.942014`), applies the 180° XY rotation, and runs 3D FFT phase correlation (peak = `0.9156`, shift = `[33, 13, 6]` L5 voxels).
2. **Tissue-guided level-0 block matching:** Uses the level-5 occupancy mask (`fill >= 0.80` over 5×5×3 L5 neighborhoods) and deterministic farthest-point sampling to place **125** tissue-verified candidates across **25 heights** (`z = 1400..22600`, 5 spatially spread points per height). Matches 112³ bandpass-filtered level-0 blocks directly from S3 (search radius ±80 voxels, parabolic subpixel peak). Never downloads a full level-0 volume.
3. **Filtering & height-parity split:** Of 125 candidates, **101** produced raw matches (24 skipped for >25% zero or low std in level-0 blocks) and **86** were kept after requiring `NCC >= 0.55`, a non-edge correlation peak (15 dropped), and a global-affine residual `< 40` voxels (applied before the train/test split; 0 additional points dropped on this run). Kept landmarks are split deterministically by height parity: even heights (`0, 2, ..., 24`, **44 points**) for training, odd heights (`1, 3, ..., 23`, **42 points**) held out for interior interpolation testing.
4. **Regularisation selection & TPS fit:** Selects TPS regularisation `lam` from `[0.0, 1e-5, 1e-4, 1e-3, 1e-2]` using leave-one-interior-height-out cross-validation (LOHO-CV) on the **training split only** (selected `lam = 0.0`). Fits the final forward + inverse thin-plate spline (`-r` kernel, matching `villa` `deformable.py`) on all **86 kept landmarks** and validates against `schema/transform_schema.json` (schema 1.3.0).

---

## Quantitative Results

All errors below are 3D Euclidean distances in **fixed-volume level-0 voxels (8.640 µm/voxel)**, directly matching `outputs/metrics.json` and `outputs/cross_eval.json`.

### Primary height-stratified held-out validation (`outputs/metrics.json`, `n = 42` interleaved held-out points)

*Note: These metrics evaluate the **44-point train-only fit** on interleaved odd heights (~883-voxel z-spacing), measuring interior z-interpolation. The emitted `transform.json` is refit on all 86 kept landmarks.*

| Model | n (held-out) | Median (vox) | p95 (vox) | Max (vox) | RMS (vox) | Median (µm) |
|---|---:|---:|---:|---:|---:|---:|
| Identity (no transform) | 42 | 4521.54 | 6781.44 | 7204.45 | 4691.76 | 39,066 |
| Global affine only (44 train) | 42 | 5.528 | 11.364 | 18.920 | 7.348 | 47.76 |
| **Affine + TPS, schema 1.3.0 (44 train)** | **42** | **0.843** | **2.376** | **2.924** | **1.227** | **7.28** |

### Secondary cross-evaluation on the baseline 39-point coordinate set (`outputs/cross_eval.json`, `reference/baseline_points_39.json`)

*Note: Diagnosing the 5.13–6.47 voxel extrapolation tail on these 18 baseline held-out points informed our redesign of the sampling (extending tissue-guided coverage to `z = 1400..22600`). Treat this table as a reproducible regression/comparison check on a different coordinate grid (min 3D distance 384.3 vox / median 935.0 vox from the 18 points to our 86 landmarks; 300.9 vox min / 944.4 vox median for all 39), not an uninfluenced test set.*

| Model | Eval set | n | Median (vox) | p95 (vox) | Max (vox) | RMS (vox) |
|---|---|---:|---:|---:|---:|---:|
| Original baseline affine (21 train, blind spiral) | Baseline held-out | 18 | 5.596 | 19.918 | 23.704 | 8.816 |
| Original baseline TPS (21 train, blind spiral) | Baseline held-out | 18 | 0.989 | 5.332 | 6.472 | 2.382 |
| **Revised train-only TPS (44 train)** | **Baseline held-out** | **18** | **0.769** | **1.707** | **1.965** | **0.996** |
| **Revised final TPS (86 landmarks)** | **Baseline held-out** | **18** | **0.709** | **1.544** | **2.069** | **0.936** |
| **Revised final TPS (86 landmarks)** | **All baseline points** | **39** | **0.739** | **1.723** | **2.628** | **1.025** |

### Head-to-head on RDS777's 100 shared check points (`outputs/rds777_check_eval.json`)

See the comparison table under *Scope & Credit to Prior Work*: on those points this transform scores **1.407 median / 2.746 p95 / 3.601 max** old-scan voxels, behind remount (0.403), rescan (0.972) and RDS777 (1.067).

### Sanity & Schema 1.3.0 Validation Checks

- **JSON Schema validation (`schema/transform_schema.json`, schema 1.3.0):** `PASS`
- **Inverse round-trip max error** (9×9×9 probe grid over 1.5× extended landmark bounding box): **0.0590 voxels**
- **Local forward Jacobian determinant** (5×5×5 = 125 probes across landmark bounding box): min **0.8331**, median **0.8349**, max **0.8364**, all positive (nominal volume ratio `(8.139 / 8.640)^3 = 0.8360`).
- **Central `xz` crop (`y = 4171`, `figures/figure_metrics.json`) gradient correlation:** `0.028` (raw identity, same index) → `0.063` (global affine) → **`0.564`** (affine + TPS).

---

## Visual Verification

### Before / Affine / Affine + TPS checkerboard (`y = 4171`)
![Checkerboard comparison](figures/PHerc1447_20261223111419_checkerboard_comparison.png)

### Fixed vs Moving after TPS vs Checkerboard (`y = 4171`)
![TPS triptych](figures/PHerc1447_20261223111419_tps_triptych.png)

### Held-out 3D error across scroll height and CDF (`n = 42`)
![Held-out error by height](figures/PHerc1447_20261223111419_error_by_height.png)

---

## Limitations

1. **Interleaved split measures interior interpolation only:** Because held-out heights (`1, 3, ..., 23`) lie midway between training heights (`0, 2, ..., 24`, ~883 voxels apart), the 42-point held-out split only measures interior z-interpolation. When evaluating at double spacing (~1,767-voxel z-gap) via train-only LOHO-CV (`outputs/metrics.json`, `lam = 0.0`), error rises to **median 1.481, p95 4.724, max 6.226, RMS 2.493 voxels**.
2. **Pre-split filtering & 44-vs-86 landmark fit:** Candidates were filtered from 125 → 101 raw matches → 86 kept landmarks (`NCC >= 0.55`, non-edge peak, and a `< 40`-voxel global-affine residual filter applied before the train/test split; 0 points were removed by the 40-voxel filter on this run). The 42-point held-out metrics score the 44-point train-only fit, whereas the emitted `transform.json` uses all 86 landmarks.
3. **Baseline 18-point cross-check is not uninfluenced:** Diagnosing the baseline's 5.13–6.47 voxel extrapolation tail on those 18 points motivated the tissue-guided sampling redesign, so the cross-evaluation in `outputs/cross_eval.json` should be read as a regression check rather than an uninfluenced benchmark.
4. **Observed residual & boundary extrapolation:** Observed interior held-out residuals remain around 0.843 voxels median (up to 2.924 voxels max), and accuracy outside the sampled z-range (`z < 1400` or `z > 22600`) was not measured.
5. **Head-to-head result is less accurate, and there is no downstream mesh audit:** On RDS777's 100 shared check points this transform scores 1.407 / 2.746 / 3.601 (median / p95 / max, old-scan voxels), behind all three earlier projects. The reference positions are RDS777's own rounded local matches, and we did not check whether any project used nearby points for fitting. No `tifxyz` segment or ink-prediction transfer is included here.
6. **Network access required for S3-backed scripts:** `run_8139.py` (~5.5 min on 4 CPU threads) and `make_figures.py` stream small pyramid/crop blocks from public S3 `vesuvius-challenge-open-data`. `validate_transform.py` and `cross_eval.py` run completely offline.

---

## One-Command Reproduction

Requires Python ≥ 3.12 and [`uv`](https://docs.astral.sh/uv/) (CPU only, no GPU, no credentials).

```bash
uv sync
uv run python run_8139.py
```

This single command downloads only the needed level-5 pyramids and 125 small level-0 blocks from S3, runs tissue-guided matching + train-only LOHO-CV + schema 1.3.0 TPS fit, writes `outputs/transforms/PHerc1447/20261223111419-to-20250521151220-r1/fit/transform.json` and `outputs/metrics.json`, and validates the output against `schema/transform_schema.json`.

Additional verification commands:
```bash
# Offline: validate the emitted transform.json
uv run python validate_transform.py

# Offline: reproduce outputs/cross_eval.json against reference/baseline_points_39.json
uv run python cross_eval.py

# Streams central xz crop from S3: regenerate figures/ and figures/figure_metrics.json
uv run python make_figures.py

# Downloads RDS777's public check files from Hugging Face: reproduce outputs/rds777_check_eval.json
uv run python eval_rds777_check.py
```
