# Vesuvius Challenge — December 2026 Progress Prize Submission Draft

> **Status:** Public repository: https://github.com/jeremyam/vesuvius-pherc1447-rescan-tps. Nothing has been submitted through the prize form. The contact email is left for Jeremy to supply.

- **Submission deadline:** December 31, 2026, 11:59 PM Pacific
- **Submission form:** [December 2026 Progress Prizes (Google Form)](https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform), linked from https://scrollprize.org/prizes (Progress Prizes → Submission Form)
- **Author / Team:** Jeremy Menicucci (GitHub `jeremyam`), individual submission
- **Contact email:** ASK (Jeremy to supply)
- **Repository / Release URL:** https://github.com/jeremyam/vesuvius-pherc1447-rescan-tps
- **License:** MIT (permissive open-source license, compliant with Progress Prize terms)

---

## Submission Title
Schema 1.3.0 Affine + Thin-Plate-Spline Registration for PHerc. 1447 8.139 µm Rescan (`20261223111419` → `20250521151220`)

---

## Short Summary (for form abstract)
This submission provides a reproducible, CPU-only registration pipeline and validated **schema 1.3.0** transform (`20261223111419-to-20250521151220-r1/fit/transform.json`) aligning the December 23, 2026 8.139 µm (99 keV) rescan of PHerc. 1447 onto the original May 2025 8.640 µm (116 keV) volume. While [HARMOS](https://github.com/AndreasHad04/vctomo-align) covers the ten main December 23 PAG reconstructions (and 19 scrolls total), neither HARMOS nor the public S3 bucket (`PHerc1447/transforms/`) currently includes a transform for `20261223111419`. Three earlier public community projects already published transforms for this scan: [ckchmod/pherc1447-rescan](https://github.com/ckchmod/pherc1447-rescan) (Dec 25, 2026 UTC, MIT, schema 1.3.0 in the reverse direction + transferred `w058` mesh), [NicholasWierenga/vesuvius-remount-1447](https://github.com/NicholasWierenga/vesuvius-remount-1447) (Dec 26, 2026 00:52 UTC, i.e. Dec 25 ET; maps both 116 keV reconstructions into the 99 keV scan), and [RDS777/pherc1447-two-scans](https://huggingface.co/RDS777/pherc1447-two-scans) (Dec 28, 2026 UTC, rigid + z-axis cubic splines). RDS777's README reports a 100-point three-way comparison on shared check points (median / 95th percentile / max, old-scan voxels): remount 0.403 / 1.474 / 1.926, rescan 0.972 / 2.227 / 2.676, RDS777 1.067 / 2.176 / 2.702. Scored the same way on those same 100 points, this transform gives 1.407 / 2.746 / 3.601, so it is an independent, single-command cross-check in the `<new>-to-<old>` layout used by existing bucket transforms, not the most accurate transform for this scan.

Using level-5 tissue-guided farthest-point sampling (125 candidates across 25 heights → 101 raw matches → 86 kept landmarks) and 3D bandpass phase correlation directly over public OME-Zarr blocks—without downloading full level-0 volumes—followed by a thin-plate spline residual model (`-r` kernel, regularisation `lam = 0.0` selected via train-only LOHO-CV), the 44-point train-only fit reduces interior held-out 3D error (`n = 42` interleaved odd heights) from **4,521.54 voxels** (identity, p95 6,781.44, max 7,204.45) and **5.528 voxels** (global affine, p95 11.364, max 18.920) down to **0.843 voxels median** (~7.28 µm), **2.376 p95**, and **2.924 max** (RMS 1.227). At double z-spacing (train-only LOHO-CV), error is **1.481 median / 4.724 p95 / 6.226 max**.

---

## Detailed Description

### Problem Addressed
The December 23, 2026 release includes a separate higher-resolution, lower-energy rescan of PHerc. 1447 (`20261223111419`, 8.139 µm, 99 keV, 1.6 m) alongside the original May 2025 scan (`20250521151220`, 8.640 µm, 116 keV, 1.2 m). Because the two acquisitions differ in orientation (~180° XY rotation), voxel size, and nonlinear warp (up to 18.92 voxels held-out residual after a global affine), coordinates and segments require a deformable transform. As of December 30, 2026, `PHerc1447/transforms/` in the public bucket is empty and HARMOS does not cover `20261223111419`.

### Relation to Existing Community Work
- **Main Dec 23 PAG scrolls:** We credit [HARMOS](https://github.com/AndreasHad04/vctomo-align) (`@AndreasHad04`) for the ten main Dec 23 scrolls (pooled median 0.260 vox on 475 held-out points) and exclude those ten scrolls here.
- **Earlier `20261223111419` community transforms:** [ckchmod/pherc1447-rescan](https://github.com/ckchmod/pherc1447-rescan) (Dec 25, 2026 UTC, MIT, schema 1.3.0 in the reverse `20250521151220 -> 20261223111419` direction, reporting 0.861 median / 1.566 p90 / 3.054 max in target 8.139 µm voxels on 48 sites, plus transferred `w058` mesh and offline HTML viewer) [NicholasWierenga/vesuvius-remount-1447](https://github.com/NicholasWierenga/vesuvius-remount-1447) (created Dec 26, 2026 00:52 UTC, i.e. Dec 25 ET; "Map points, surfaces and CT crops from both 116 keV reconstructions of PHerc. 1447 into the separate 99 keV scan"), and [RDS777/pherc1447-two-scans](https://huggingface.co/RDS777/pherc1447-two-scans) (Dec 28, 2026 UTC, rigid + z-axis cubic splines, ~1 vox median on 339 matched cubes). RDS777's README reports a 100-point three-way comparison on the shared points in its `check_results.json`, in old-scan voxels (median / 95th percentile / max): remount **0.403 / 1.474 / 1.926**, rescan **0.972 / 2.227 / 2.676**, RDS777 **1.067 / 2.176 / 2.702**. Scored the same way on those same points (`eval_rds777_check.py`, `outputs/rds777_check_eval.json`; the script reproduces RDS777's own 1.067 / 2.176 / 2.702 exactly), this transform gives **1.407 / 2.746 / 3.601**. Our package is therefore an independent, single-command cross-check in the `<new>-to-<old>` layout used by existing bucket transforms (e.g., `PHerc0125/transforms/20261202110721-to-20250821151825-r1/fit/transform.json`), not the most accurate transform for this scan.

### Key Metrics, Validation & Limitations
- **Primary interior-interpolation held-out set (`n = 42` interleaved odd heights, scoring the 44-point train-only fit; fixed 8.640 µm voxels):**
  - Identity: median 4,521.54, p95 6,781.44, max 7,204.45, RMS 4,691.76 vox
  - Global affine: median 5.528, p95 11.364, max 18.920, RMS 7.348 vox
  - Affine + TPS (schema 1.3.0): **median 0.843, p95 2.376, max 2.924, RMS 1.227 vox**
- **Wider-spacing sensitivity (train-only LOHO-CV at double z-spacing, `lam = 0.0`):** median 1.481, p95 4.724, max 6.226, RMS 2.493 vox.
- **Secondary regression check on the baseline 39-point grid (`cross_eval.py`):** On the 18 baseline held-out points (whose 5.13–6.47 vox tail informed the tissue-guided sampling redesign), the baseline 21-point TPS gave 0.989 median / 5.332 p95 / 6.472 max; the revised 44-point train-only TPS gives **0.769 / 1.707 / 1.965** and the final 86-landmark TPS gives **0.709 / 1.544 / 2.069** (all 39 baseline points: **0.739 / 1.723 / 2.628**).
- **Head-to-head on RDS777's 100 shared check points (old-scan voxels):** remount 0.403 / 1.474 / 1.926; rescan 0.972 / 2.227 / 2.676; RDS777 1.067 / 2.176 / 2.702; this transform 1.407 / 2.746 / 3.601.
- **Schema 1.3.0 compliance:** Passes `jsonschema` validation against `schema/transform_schema.json`; inverse TPS `round_trip_max = 0.0590` voxels; 125/125 Jacobian determinant probes positive (0.8331–0.8364 vs nominal volume ratio 0.8360).
- **Visual verification:** Central `y = 4171` `xz` crop gradient correlation improves from 0.028 (raw identity, same index) and 0.063 (affine) to **0.564** (affine + TPS); before/after checkerboards and error-by-height plots are included in `figures/`.

### Reproduction
One command on CPU (~5.5 minutes, no GPU, streams only level-5 pyramids and 125 small level-0 blocks from S3):
```bash
uv sync && uv run python run_8139.py
```
