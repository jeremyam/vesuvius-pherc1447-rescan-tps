#!/usr/bin/env python3
"""Validate an emitted schema 1.3.0 transform.json file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jsonschema
import numpy as np

import spline as S

ROOT = Path(__file__).resolve().parent
DEFAULT_TRANSFORM = ROOT / "outputs" / "transforms" / "PHerc1447" / "20261223111419-to-20250521151220-r1" / "fit" / "transform.json"
DEFAULT_SCHEMA = ROOT / "schema" / "transform_schema.json"


def load_corr_from_json(data: dict) -> dict:
    M = np.asarray(data["transformation_matrix"], dtype=float)
    d = data["deformation"]
    inv = d["inverse"]
    sp = {
        "centre": np.asarray(d["centre"], dtype=float),
        "scale": float(d["scale"]),
        "points": np.asarray(d["control_points"], dtype=float),
        "control": (np.asarray(d["control_points"], dtype=float) - np.asarray(d["centre"], dtype=float)) / float(d["scale"]),
        "weights": np.asarray(d["weights"], dtype=float),
        "affine": np.asarray(d["affine"], dtype=float),
        "lam": float(d["regularisation"]),
    }
    sp_inv = {
        "centre": np.asarray(inv["centre"], dtype=float),
        "scale": float(inv["scale"]),
        "points": np.asarray(inv["control_points"], dtype=float),
        "control": (np.asarray(inv["control_points"], dtype=float) - np.asarray(inv["centre"], dtype=float)) / float(inv["scale"]),
        "weights": np.asarray(inv["weights"], dtype=float),
        "affine": np.asarray(inv["affine"], dtype=float),
        "lam": float(d["regularisation"]),
    }
    return {"matrix": M, "spline": sp, "inverse": sp_inv, "lam": float(d["regularisation"])}


def main():
    parser = argparse.ArgumentParser(description="Validate a Vesuvius schema 1.3.0 transform.json file.")
    parser.add_argument("transform", nargs="?", default=str(DEFAULT_TRANSFORM))
    parser.add_argument("--schema", default=str(DEFAULT_SCHEMA))
    args = parser.parse_args()

    tpath = Path(args.transform)
    spath = Path(args.schema)
    data = json.loads(tpath.read_text())
    schema = json.loads(spath.read_text())

    jsonschema.validate(data, schema)
    corr = load_corr_from_json(data)
    rt = S.round_trip_error(corr)
    mov = np.asarray(data["moving_landmarks"], dtype=float)
    fix = np.asarray(data["fixed_landmarks"], dtype=float)
    fwd_err = np.linalg.norm(S.apply_forward(corr, mov) - fix, axis=1)
    inv_err = np.linalg.norm(S.apply_inverse(corr, fix) - mov, axis=1)

    report = {
        "status": "PASS",
        "transform": str(tpath.relative_to(ROOT)) if tpath.resolve().is_relative_to(ROOT) else str(tpath),
        "schema_version": data["schema_version"],
        "fixed_volume": data["fixed_volume"],
        "n_landmarks": len(fix),
        "n_control_points": len(data["deformation"]["control_points"]),
        "regularisation": data["deformation"]["regularisation"],
        "round_trip_max_recomputed": rt,
        "round_trip_max_recorded": data["deformation"]["inverse"]["round_trip_max"],
        "in_sample_fwd_rms": float(np.sqrt(np.mean(fwd_err ** 2))),
        "in_sample_inv_rms": float(np.sqrt(np.mean(inv_err ** 2))),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
