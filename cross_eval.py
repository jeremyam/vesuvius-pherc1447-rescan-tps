#!/usr/bin/env python3
"""Reproducible cross-evaluation on the baseline 39-point (21 train / 18 held-out) coordinate set."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

import run_8139 as R
import spline as S
from validate_transform import load_corr_from_json

ROOT = Path(__file__).resolve().parent
REF_PATH = ROOT / "reference" / "baseline_points_39.json"
MATCHES_PATH = ROOT / "outputs" / "matches" / "PHerc1447_20261223111419.json"
TRANSFORM_PATH = ROOT / "outputs" / "transforms" / "PHerc1447" / "20261223111419-to-20250521151220-r1" / "fit" / "transform.json"
OUT_PATH = ROOT / "outputs" / "cross_eval.json"


def fit_affine_orig(moving_xyz: np.ndarray, fixed_xyz: np.ndarray, reject: float = 4.0):
    X = np.c_[moving_xyz, np.ones(len(moving_xyz))]
    keep = np.ones(len(moving_xyz), dtype=bool)
    M = None
    for _ in range(4):
        if keep.sum() < 6:
            break
        coef, *_ = np.linalg.lstsq(X[keep], fixed_xyz[keep], rcond=None)
        M = coef.T
        err = np.linalg.norm(X @ coef - fixed_xyz, axis=1)
        keep = err < reject
    return M, keep


def main():
    ref = json.loads(REF_PATH.read_text())
    pts = ref["points"]
    orig_mov = np.array([p["new_zyx"][::-1] for p in pts], dtype=float)
    orig_fix = np.array([p["old_zyx"][::-1] for p in pts], dtype=float)
    orig_tr = np.array([p["split"] == "train" for p in pts], dtype=bool)
    orig_te = ~orig_tr

    # 1. Recompute original baseline affine & TPS (21 train -> 18 held-out)
    M_base, _ = fit_affine_orig(orig_mov[orig_tr], orig_fix[orig_tr], reject=4.0)
    corr_base = S.fit_correction(orig_fix[orig_tr], orig_mov[orig_tr], M_base, lam=0.0)
    base_aff_err = np.linalg.norm(S.apply_affine(M_base, orig_mov[orig_te]) - orig_fix[orig_te], axis=1)
    base_tps_err = np.linalg.norm(S.apply_forward(corr_base, orig_mov[orig_te]) - orig_fix[orig_te], axis=1)

    # 2. Load revised matches & transform
    rev_m = json.loads(MATCHES_PATH.read_text())
    rev_good = rev_m["good"]
    rev_mov = np.array([r["new_zyx"][::-1] for r in rev_good], dtype=float)
    rev_fix = np.array([r["old_zyx"][::-1] for r in rev_good], dtype=float)
    rev_h = np.array([r["height_index"] for r in rev_good], dtype=int)
    rev_tr = (rev_h % 2) == 0

    tf = json.loads(TRANSFORM_PATH.read_text())
    lam = float(tf["deformation"]["regularisation"])
    corr_rev_all = load_corr_from_json(tf)

    M_rev_tr, _ = R.fit_affine(rev_mov[rev_tr], rev_fix[rev_tr], reject=40.0)
    corr_rev_tr = S.fit_correction(rev_fix[rev_tr], rev_mov[rev_tr], M_rev_tr, lam=lam)

    rev_tr_on_18 = np.linalg.norm(S.apply_forward(corr_rev_tr, orig_mov[orig_te]) - orig_fix[orig_te], axis=1)
    rev_all_on_18 = np.linalg.norm(S.apply_forward(corr_rev_all, orig_mov[orig_te]) - orig_fix[orig_te], axis=1)
    rev_all_on_39 = np.linalg.norm(S.apply_forward(corr_rev_all, orig_mov) - orig_fix, axis=1)

    dmat_18 = cdist(orig_fix[orig_te], rev_fix)
    dmat_39 = cdist(orig_fix, rev_fix)

    result = {
        "note": "Secondary cross-evaluation on the baseline 39-point coordinate set (21 train / 18 held-out). Diagnosing the 5.13-6.47 vox tail on these 18 points informed the tissue-guided sampling redesign, so treat this as a regression/comparison check rather than an uninfluenced test set.",
        "reference_file": str(REF_PATH.relative_to(ROOT)),
        "transform_file": str(TRANSFORM_PATH.relative_to(ROOT)),
        "grid_separation_fixed_vox": {
            "orig_18_to_rev_86_min": float(dmat_18.min()),
            "orig_18_to_rev_86_median": float(np.median(dmat_18.min(axis=1))),
            "orig_39_to_rev_86_min": float(dmat_39.min()),
            "orig_39_to_rev_86_median": float(np.median(dmat_39.min(axis=1))),
        },
        "baseline_affine_21train_on_18": R.summarize(base_aff_err),
        "baseline_tps_21train_on_18": R.summarize(base_tps_err),
        "revised_tps_44train_on_18": R.summarize(rev_tr_on_18),
        "revised_tps_86all_on_18": R.summarize(rev_all_on_18),
        "revised_tps_86all_on_39": R.summarize(rev_all_on_39),
    }
    OUT_PATH.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
