"""Head-to-head check of this package's transform on RDS777's 100 shared check points.

Downloads (public, no credentials):
  https://huggingface.co/RDS777/pherc1447-two-scans/resolve/main/check_results.json
  https://huggingface.co/RDS777/pherc1447-two-scans/resolve/main/align.py
  https://huggingface.co/RDS777/pherc1447-two-scans/resolve/main/transform.json

RDS777's README defines the comparison as follows: for each old-scan point c and
measured shift d (columns of check_results.json), each tool's prediction at c is
compared with align.old_to_new(c + d), and the distance is scaled by 8.139/8.640
to old-scan voxels. This script reproduces RDS777's own 1.067 / 2.176 / 2.702
before scoring our transform, whose stored schema 1.3.0 inverse maps old -> new.

Usage: uv run python eval_rds777_check.py
Writes outputs/rds777_check_eval.json.
"""
from __future__ import annotations

import importlib.util
import json
import urllib.request
from pathlib import Path

import numpy as np

import spline

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache" / "rds777"
BASE = "https://huggingface.co/RDS777/pherc1447-two-scans/resolve/main/"
OURS = HERE / "outputs/transforms/PHerc1447/20261223111419-to-20250521151220-r1/fit/transform.json"
RATIO = 8.139 / 8.640


def fetch(name: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name
    if not path.exists():
        urllib.request.urlretrieve(BASE + name, path)
    return path


def tps(block: dict, p: np.ndarray) -> np.ndarray:
    centre = np.asarray(block["centre"], float)
    scale = float(block["scale"])
    u = (p - centre) / scale
    cu = (np.asarray(block["control_points"], float) - centre) / scale
    k = -np.linalg.norm(u[:, None, :] - cu[None, :, :], axis=2)
    design = np.hstack([np.ones((len(p), 1)), u])
    return k @ np.asarray(block["weights"], float) + design @ np.asarray(block["affine"], float)


def summary(pred: np.ndarray, ref: np.ndarray) -> dict:
    e = np.linalg.norm(pred - ref, axis=1) * RATIO
    return {
        "n": int(len(e)),
        "median": round(float(np.median(e)), 3),
        "p95": round(float(np.percentile(e, 95)), 3),
        "max": round(float(e.max()), 3),
    }


def main() -> None:
    spec = importlib.util.spec_from_file_location("rds_align", fetch("align.py"))
    align = importlib.util.module_from_spec(spec)
    # align.py reads transform.json from its own directory
    fetch("transform.json")
    spec.loader.exec_module(align)

    places = np.asarray(json.load(open(fetch("check_results.json")))["places"], float)
    c, d = places[:, :3], places[:, 3:6]
    ref = align.old_to_new(c + d)

    ours = json.load(open(OURS))
    matrix = np.asarray(ours["transformation_matrix"], float)
    inverse = ours["deformation"]["inverse"]

    def ours_old_to_new(p: np.ndarray) -> np.ndarray:
        return spline.apply_affine(spline.invert_matrix(matrix), p) + tps(inverse, p)

    landmarks = np.asarray(ours["fixed_landmarks"], float)
    nearest = np.linalg.norm(c[:, None, :] - landmarks[None, :, :], axis=2).min(1)

    result = {
        "source": "https://huggingface.co/RDS777/pherc1447-two-scans (check_results.json, 100 points)",
        "units": "old-scan (8.640 um) level-0 voxels; median / p95 / max",
        "rds777_reported_three_way": {
            "NicholasWierenga/vesuvius-remount-1447": [0.403, 1.474, 1.926],
            "ckchmod/pherc1447-rescan": [0.972, 2.227, 2.676],
            "RDS777/pherc1447-two-scans": [1.067, 2.176, 2.702],
        },
        "rds777_recomputed_here": summary(align.old_to_new(c), ref),
        "ours_inverse_old_to_new": summary(ours_old_to_new(c), ref),
        "check_point_old_z_range": [float(c[:, 2].min()), float(c[:, 2].max())],
        "nearest_our_landmark_voxels": {
            "min": round(float(nearest.min()), 1),
            "median": round(float(np.median(nearest)), 1),
        },
    }
    out = HERE / "outputs" / "rds777_check_eval.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
