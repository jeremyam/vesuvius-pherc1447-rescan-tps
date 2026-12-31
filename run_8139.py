#!/usr/bin/env python3
"""End-to-end schema 1.3.0 registration for PHerc1447 8.139 um scan 20261223111419.

Maps moving volume:
  PHerc1447/volumes/20261223111419-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr
to fixed volume:
  PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr

Direction of emitted transform: p_fixed = M @ [p_moving, 1] + TPS(p_moving),
XYZ order, level-0 voxels, schema 1.3.0 (includes inverse TPS).

Reads only small OME-Zarr level-5 pyramids and 112^3-scale level-0 blocks from
s3://vesuvius-challenge-open-data/. Never downloads a full level-0 volume.

Usage:
  uv run python run_8139.py
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jsonschema
import numpy as np
import zarr
from scipy import ndimage as ndi
from scipy.ndimage import map_coordinates, zoom

import spline as S

ROOT = Path(__file__).resolve().parent
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
CACHE = ROOT / "cache"
OUT = ROOT / "outputs"
SCHEMA_PATH = ROOT / "schema" / "transform_schema.json"

SCROLL = "PHerc1447"
NEW_ID = "20261223111419"
OLD_ID = "20250521151220"
NEW_PATH = "PHerc1447/volumes/20261223111419-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr"
OLD_PATH = "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr"

LEVEL = 5
LEVEL_FACTOR = 2 ** LEVEL
LAM_GRID = [0.0, 1e-5, 1e-4, 1e-3, 1e-2]


def open_level(path: str, level: int = 0):
    return zarr.open(BASE + path.rstrip("/") + f"/{level}", mode="r")


def load_level5(path: str, tag: str) -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    dest = CACHE / f"{tag}_L5.npy"
    if dest.exists():
        return np.load(dest)
    arr = np.asarray(open_level(path, LEVEL))
    np.save(dest, arr)
    return arr


def read_box(arr, z0: int, y0: int, x0: int, dz: int, dy: int, dx: int) -> np.ndarray:
    z0, y0, x0 = int(z0), int(y0), int(x0)
    Z, Y, X = arr.shape
    out = np.zeros((dz, dy, dx), np.uint8)
    sz0, sy0, sx0 = max(z0, 0), max(y0, 0), max(x0, 0)
    sz1, sy1, sx1 = min(z0 + dz, Z), min(y0 + dy, Y), min(x0 + dx, X)
    if sz0 >= sz1 or sy0 >= sy1 or sx0 >= sx1:
        return out
    out[sz0 - z0:sz1 - z0, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = np.asarray(
        arr[sz0:sz1, sy0:sy1, sx0:sx1]
    )
    return out


def bandpass(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    return ndi.gaussian_filter(a, 1.0) - ndi.gaussian_filter(a, 6.0)


def phase_shift(fixed: np.ndarray, moving: np.ndarray):
    a = fixed.astype(np.float32)
    b = moving.astype(np.float32)
    sz = tuple(max(a.shape[i], b.shape[i]) + 4 for i in range(3))
    A = np.zeros(sz, np.float32)
    B = np.zeros(sz, np.float32)
    A[tuple(slice(0, s) for s in a.shape)] = a - a.mean()
    B[tuple(slice(0, s) for s in b.shape)] = b - b.mean()
    c = np.fft.irfftn(
        np.fft.rfftn(A, axes=(0, 1, 2)) * np.conj(np.fft.rfftn(B, axes=(0, 1, 2))),
        s=sz,
        axes=(0, 1, 2),
    )
    p = np.unravel_index(int(np.argmax(c)), c.shape)
    shift = np.array([v if v < sz[i] / 2 else v - sz[i] for i, v in enumerate(p)], dtype=float)
    peak = float(c[p] / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-6))
    return shift, peak


def subpixel_peak(c: np.ndarray, p: tuple[int, int, int]) -> np.ndarray:
    sub = []
    for ax in range(3):
        i = int(p[ax])
        if 0 < i < c.shape[ax] - 1:
            vals = []
            for t in (-1, 0, 1):
                q = list(p)
                q[ax] = i + t
                vals.append(float(c[tuple(q)]))
            l, m, h = vals
            denom = 2 * (l - 2 * m + h)
            if denom != 0:
                i = i + (l - h) / denom
        sub.append(float(i))
    return np.array(sub, dtype=float)


def correlate(template: np.ndarray, search: np.ndarray):
    of = bandpass(template)
    wf = bandpass(search)
    s = wf.shape
    T = of.shape
    c = np.fft.irfftn(
        np.conj(np.fft.rfftn(of, s=s, axes=(0, 1, 2))) * np.fft.rfftn(wf, axes=(0, 1, 2)),
        s=s,
        axes=(0, 1, 2),
    )
    c = c[tuple(slice(0, s[i] - T[i] + 1) for i in range(3))]
    if min(c.shape) < 1:
        return None
    p = np.unravel_index(int(np.argmax(c)), c.shape)
    patch = wf[p[0]:p[0] + T[0], p[1]:p[1] + T[1], p[2]:p[2] + T[2]]
    ncc = float(c[p] / np.sqrt((of ** 2).sum() * (patch ** 2).sum() + 1e-6))
    edge = any(int(p[a]) in (0, c.shape[a] - 1) for a in range(3))
    return subpixel_peak(c, p), ncc, edge


def coarse_8139(old_path: str, new_path: str):
    old5 = load_level5(old_path, "PHerc1447_original_8139ref")
    new5 = load_level5(new_path, "PHerc1447_20261223111419")
    ratio = 8.139 / 8.640
    scaled = zoom(new5.astype(np.float32), (ratio, ratio, ratio), order=1)
    rot = np.rot90(scaled, 2, axes=(1, 2))
    shift, peak = phase_shift(old5.astype(np.float32), rot)
    return {
        "ratio": ratio,
        "rot90_xy": 2,
        "scaled_shape": list(scaled.shape),
        "shift_L5_zyx": shift.tolist(),
        "peak": peak,
        "old5_shape": list(old5.shape),
        "new5_shape": list(new5.shape),
    }, old5


def predict_new_from_old_8139(old_l0_zyx, coarse) -> np.ndarray:
    ratio = coarse["ratio"]
    Hs, Ws = coarse["scaled_shape"][1], coarse["scaled_shape"][2]
    shift = np.asarray(coarse["shift_L5_zyx"], dtype=float)
    p5 = np.asarray(old_l0_zyx, dtype=float) / LEVEL_FACTOR
    r = p5 - shift
    u = np.array([r[0], (Hs - 1) - r[1], (Ws - 1) - r[2]])
    q5 = u / ratio
    return q5 * LEVEL_FACTOR


def sample_tissue_centers(old5: np.ndarray, old_shape, n_heights: int = 25, n_xy: int = 5, z_min: int = 1400, z_max: int = 22600):
    """Deterministic tissue-guided sampling using level-5 occupancy + farthest-point spread."""
    nz, ny, nx = old_shape
    z_levels = np.linspace(z_min, z_max, n_heights)
    centers = []
    for i, zf in enumerate(z_levels):
        z0 = int(round(zf))
        zi = min(max(int(round(z0 / LEVEL_FACTOR)), 2), old5.shape[0] - 3)
        # Local 3-slice tissue fill at L5 with 5x5 spatial averaging (matches ~160-voxel L0 block)
        slab = (old5[zi - 1:zi + 2] > 15).astype(np.float32).mean(axis=0)
        fill = ndi.uniform_filter(slab, size=5, mode="constant")
        # Keep margin from volume borders
        fill[:4, :] = 0
        fill[-4:, :] = 0
        fill[:, :4] = 0
        fill[:, -4:] = 0
        ys, xs = np.where(fill >= 0.80)
        if len(ys) < n_xy:
            ys, xs = np.where(fill >= 0.65)
        if len(ys) == 0:
            continue
        pts = np.stack([ys, xs], axis=1).astype(float)
        # Farthest-point sampling starting from the point closest to centroid
        centroid = pts.mean(axis=0)
        first = int(np.argmin(np.linalg.norm(pts - centroid, axis=1)))
        chosen = [first]
        min_dist = np.linalg.norm(pts - pts[first], axis=1)
        for _ in range(min(n_xy, len(pts)) - 1):
            nxt = int(np.argmax(min_dist))
            if min_dist[nxt] < 8.0:  # >= 256 L0 voxels apart
                break
            chosen.append(nxt)
            d = np.linalg.norm(pts - pts[nxt], axis=1)
            min_dist = np.minimum(min_dist, d)
        for idx in chosen:
            cy = int(round(pts[idx, 0] * LEVEL_FACTOR))
            cx = int(round(pts[idx, 1] * LEVEL_FACTOR))
            cy = min(max(cy, 128), ny - 129)
            cx = min(max(cx, 128), nx - 129)
            centers.append((i, z0, cy, cx))
    return centers


def match_8139_block(old, new, center, coarse, bs: int = 112, search: int = 80):
    i, cz, cy, cx = center
    o = read_box(old, cz - bs // 2, cy - bs // 2, cx - bs // 2, bs, bs, bs)
    zero = float((o == 0).mean())
    if zero > 0.25 or float(o.std()) < 4:
        return None
    ratio = coarse["ratio"]
    q0 = predict_new_from_old_8139([cz, cy, cx], coarse)
    span = int(bs / ratio + 2 * search / ratio + 48)
    nz, ny, nx = [int(round(v)) for v in q0]
    nbox = read_box(new, nz - span // 2, ny - span // 2, nx - span // 2, span, span, span)
    out_n = bs + 2 * search
    axis = np.arange(out_n) - (out_n - 1) / 2.0
    ZZ, YY, XX = np.meshgrid(axis, axis, axis, indexing="ij")
    src_z = q0[0] + ZZ / ratio
    src_y = q0[1] - YY / ratio
    src_x = q0[2] - XX / ratio
    origin = np.array([nz - span // 2, ny - span // 2, nx - span // 2], dtype=float)
    coords = np.stack([src_z - origin[0], src_y - origin[1], src_x - origin[2]])
    resamp = map_coordinates(nbox.astype(np.float32), coords, order=1, mode="constant", cval=0.0)
    got = correlate(o, resamp)
    if got is None:
        return None
    sub, ncc, edge = got
    delta = sub - search
    old_c = np.array([cz, cy, cx], dtype=float)
    shifted = old_c + delta
    new_c = predict_new_from_old_8139(shifted, coarse)
    return {
        "height_index": int(i),
        "old_zyx": old_c.tolist(),
        "new_zyx": new_c.tolist(),
        "ncc": float(ncc),
        "edge": bool(edge),
        "zero": float(zero),
    }


def fit_affine(moving_xyz: np.ndarray, fixed_xyz: np.ndarray, reject: float = 40.0):
    X = np.c_[moving_xyz, np.ones(len(moving_xyz))]
    keep = np.ones(len(moving_xyz), dtype=bool)
    M = None
    for _ in range(4):
        if keep.sum() < 6:
            break
        coef, *_ = np.linalg.lstsq(X[keep], fixed_xyz[keep], rcond=None)
        M = coef.T
        pred = X @ coef
        err = np.linalg.norm(pred - fixed_xyz, axis=1)
        keep = err < reject
    return M, keep


def summarize(err: np.ndarray) -> dict:
    if len(err) == 0:
        return {"n": 0, "median": None, "p95": None, "max": None, "rms": None}
    return {
        "n": int(len(err)),
        "median": float(np.median(err)),
        "p95": float(np.quantile(err, 0.95)),
        "max": float(np.max(err)),
        "rms": float(np.sqrt(np.mean(err ** 2))),
    }


def select_lam_by_train_loho_cv(moving_tr: np.ndarray, fixed_tr: np.ndarray, heights_tr: np.ndarray):
    """Select TPS regularisation using leave-one-interior-height-out CV on training split only."""
    uniq = sorted(set(heights_tr.tolist()))
    # Use interior training heights so CV measures interpolation, matching interior held-out heights
    interior = uniq[1:-1] if len(uniq) > 2 else uniq
    cv_scores = []
    for lam in LAM_GRID:
        errs = []
        for h in interior:
            va = heights_tr == h
            tr = ~va
            M_cv, keep_cv = fit_affine(moving_tr[tr], fixed_tr[tr], reject=40.0)
            corr = S.fit_correction(fixed_tr[tr][keep_cv], moving_tr[tr][keep_cv], M_cv, lam=lam)
            pred = S.apply_forward(corr, moving_tr[va])
            errs.append(np.linalg.norm(pred - fixed_tr[va], axis=1))
        all_err = np.concatenate(errs)
        cv_scores.append({
            "lam": float(lam),
            "median": float(np.median(all_err)),
            "p95": float(np.quantile(all_err, 0.95)),
            "max": float(np.max(all_err)),
            "rms": float(np.sqrt(np.mean(all_err ** 2))),
        })
    best = min(cv_scores, key=lambda r: r["rms"])
    return float(best["lam"]), cv_scores


def local_jacobian_stats(corr, moving_xyz: np.ndarray) -> dict:
    """Estimate local forward Jacobian determinants across the landmark bounding box."""
    lo = moving_xyz.min(axis=0)
    hi = moving_xyz.max(axis=0)
    g = [np.linspace(lo[k], hi[k], 5) for k in range(3)]
    probes = np.stack(np.meshgrid(*g, indexing="ij"), axis=-1).reshape(-1, 3)
    eps = 10.0
    dets = []
    for p in probes:
        J = np.zeros((3, 3))
        for k in range(3):
            dp = np.zeros(3)
            dp[k] = eps
            f_plus = S.apply_forward(corr, (p + dp)[None, :])[0]
            f_minus = S.apply_forward(corr, (p - dp)[None, :])[0]
            J[:, k] = (f_plus - f_minus) / (2 * eps)
        dets.append(float(np.linalg.det(J)))
    dets = np.asarray(dets)
    return {
        "n_probes": int(len(dets)),
        "min_det": float(dets.min()),
        "max_det": float(dets.max()),
        "median_det": float(np.median(dets)),
        "all_positive": bool((dets > 0).all()),
    }


def validate_transform_file(transform_path: Path, schema_path: Path = SCHEMA_PATH) -> dict:
    data = json.loads(transform_path.read_text())
    schema = json.loads(schema_path.read_text())
    jsonschema.validate(data, schema)
    assert data["schema_version"] == "1.3.0"
    assert "deformation" in data and "inverse" in data["deformation"]
    rt = float(data["deformation"]["inverse"]["round_trip_max"])
    return {
        "schema_valid": True,
        "schema_version": data["schema_version"],
        "n_landmarks": len(data["fixed_landmarks"]),
        "n_control_points": len(data["deformation"]["control_points"]),
        "round_trip_max": rt,
    }


def main():
    parser = argparse.ArgumentParser(description="Build and validate schema 1.3.0 transform for PHerc1447 20261223111419.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel S3 block-match worker threads")
    parser.add_argument("--n-heights", type=int, default=25, help="Number of sampled heights (odd keeps endpoints in train)")
    parser.add_argument("--n-xy", type=int, default=5, help="Tissue points per height")
    parser.add_argument("--ncc-min", type=float, default=0.55, help="Minimum NCC threshold")
    args = parser.parse_args()

    t0 = time.time()
    print(f"start {SCROLL} {NEW_ID} -> {OLD_ID}", flush=True)
    coarse, old5 = coarse_8139(OLD_PATH, NEW_PATH)
    print(f"coarse peak={coarse['peak']:.4f} shift_L5={coarse['shift_L5_zyx']}", flush=True)

    old = open_level(OLD_PATH, 0)
    new = open_level(NEW_PATH, 0)
    centers = sample_tissue_centers(old5, old.shape, n_heights=args.n_heights, n_xy=args.n_xy)
    print(f"sampled {len(centers)} tissue-verified candidates across {args.n_heights} heights", flush=True)

    rows = []
    def job(c):
        return match_8139_block(old, new, c, coarse, bs=112, search=80)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for idx, res in enumerate(ex.map(job, centers), 1):
            if res is not None:
                rows.append(res)
            if idx % 20 == 0 or idx == len(centers):
                print(f"  {idx}/{len(centers)} matched {len(rows)} ({time.time() - t0:.1f}s)", flush=True)

    good = [r for r in rows if r["ncc"] >= args.ncc_min and not r["edge"]]
    print(f"candidates={len(centers)} matched={len(rows)} kept={len(good)}", flush=True)

    moving_xyz = np.array([r["new_zyx"][::-1] for r in good], dtype=float)
    fixed_xyz = np.array([r["old_zyx"][::-1] for r in good], dtype=float)
    heights = np.array([r["height_index"] for r in good], dtype=int)

    # Outlier filter on global affine residual (>40 voxels rejects gross false matches, keeps true ~20-voxel warp)
    M_all, keep_all = fit_affine(moving_xyz, fixed_xyz, reject=40.0)
    if not keep_all.all():
        print(f"filtered {(~keep_all).sum()} gross outliers (>40 vox from global affine)", flush=True)
        good = [r for r, k in zip(good, keep_all) if k]
        moving_xyz = moving_xyz[keep_all]
        fixed_xyz = fixed_xyz[keep_all]
        heights = heights[keep_all]
        M_all, keep_all = fit_affine(moving_xyz, fixed_xyz, reject=40.0)

    # Height-stratified held-out split: even heights train, odd heights test
    train = (heights % 2) == 0
    test = (heights % 2) == 1

    M_train, _ = fit_affine(moving_xyz[train], fixed_xyz[train], reject=40.0)
    lam_cv, cv_scores = select_lam_by_train_loho_cv(moving_xyz[train], fixed_xyz[train], heights[train])
    print(f"train LOHO-CV selected lam={lam_cv}", flush=True)

    corr_train = S.fit_correction(fixed_xyz[train], moving_xyz[train], M_train, lam=lam_cv)
    held_identity = np.linalg.norm(moving_xyz[test] - fixed_xyz[test], axis=1)
    held_affine = np.linalg.norm(S.apply_affine(M_train, moving_xyz[test]) - fixed_xyz[test], axis=1)
    held_spline = np.linalg.norm(S.apply_forward(corr_train, moving_xyz[test]) - fixed_xyz[test], axis=1)

    # Final model fitted on all kept landmarks
    corr_all = S.fit_correction(fixed_xyz, moving_xyz, M_all, lam=lam_cv)
    in_sample_affine = np.linalg.norm(S.apply_affine(M_all, moving_xyz) - fixed_xyz, axis=1)
    in_sample_spline = np.linalg.norm(S.apply_forward(corr_all, moving_xyz) - fixed_xyz, axis=1)
    jac_stats = local_jacobian_stats(corr_all, moving_xyz)

    deform = S.deformation_json(corr_all)
    fit_record = {
        "method": "landmark-fit",
        "model": "affine+thin-plate-spline",
        "parameters": 12 + 3 * (len(fixed_xyz) + 4),
        "selection": "train-loho-cv",
        "landmark_pairs": int(len(fixed_xyz)),
        "in_sample_rms": float(np.sqrt(np.mean(in_sample_spline ** 2))),
        "held_out_rms": float(np.sqrt(np.mean(held_spline ** 2))),
        "source": (
            f"Tissue-guided 3D bandpass phase correlation of 112^3 level-0 blocks "
            f"({args.n_heights} heights x {args.n_xy} points). "
            f"Held-out split: odd height indices (n={int(test.sum())}). "
            f"Moving volume {Path(NEW_PATH).name}."
        ),
    }

    out_dir = OUT / "transforms" / SCROLL / f"{NEW_ID}-to-{OLD_ID}-r1" / "fit"
    out_dir.mkdir(parents=True, exist_ok=True)
    transform_path = out_dir / "transform.json"
    transform_data = {
        "schema_version": "1.3.0",
        "fixed_volume": Path(OLD_PATH).name,
        "transformation_matrix": np.asarray(M_all, dtype=float).tolist(),
        "fixed_landmarks": fixed_xyz.tolist(),
        "moving_landmarks": moving_xyz.tolist(),
        "fit": fit_record,
        "deformation": deform,
    }
    transform_path.write_text(json.dumps(transform_data, indent=2) + "\n")

    matches_dir = OUT / "matches"
    matches_dir.mkdir(parents=True, exist_ok=True)
    (matches_dir / f"{SCROLL}_{NEW_ID}.json").write_text(
        json.dumps({"good": good, "all": rows}, indent=2) + "\n"
    )

    validation = validate_transform_file(transform_path, SCHEMA_PATH)

    metrics = {
        "scroll": SCROLL,
        "new_id": NEW_ID,
        "old_id": OLD_ID,
        "new_path": NEW_PATH,
        "old_path": OLD_PATH,
        "old_shape": list(map(int, old.shape)),
        "new_shape": list(map(int, new.shape)),
        "elapsed_sec": round(time.time() - t0, 2),
        "sampling": {
            "n_heights": args.n_heights,
            "n_xy": args.n_xy,
            "n_candidates": len(centers),
            "n_matched": len(rows),
            "n_kept": len(good),
            "n_train": int(train.sum()),
            "n_test": int(test.sum()),
            "train_heights": sorted(set(heights[train].tolist())),
            "test_heights": sorted(set(heights[test].tolist())),
        },
        "coarse": coarse,
        "selected_lam": lam_cv,
        "train_loho_cv": cv_scores,
        "held_out_identity": summarize(held_identity),
        "held_out_affine": summarize(held_affine),
        "held_out_spline": summarize(held_spline),
        "in_sample_affine": summarize(in_sample_affine),
        "in_sample_spline": summarize(in_sample_spline),
        "jacobian_checks": jac_stats,
        "validation": validation,
        "transform_path": str(transform_path.relative_to(ROOT)),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    print("\n=== SUMMARY ===", flush=True)
    print(f"Held-out (n={metrics['held_out_spline']['n']}):", flush=True)
    print(f"  Identity : median={metrics['held_out_identity']['median']:.2f}", flush=True)
    print(f"  Affine   : median={metrics['held_out_affine']['median']:.3f} p95={metrics['held_out_affine']['p95']:.3f} max={metrics['held_out_affine']['max']:.3f} rms={metrics['held_out_affine']['rms']:.3f}", flush=True)
    print(f"  TPS (1.3): median={metrics['held_out_spline']['median']:.3f} p95={metrics['held_out_spline']['p95']:.3f} max={metrics['held_out_spline']['max']:.3f} rms={metrics['held_out_spline']['rms']:.3f}", flush=True)
    print(f"Validation : {validation}", flush=True)
    print(f"Jacobian   : {jac_stats}", flush=True)
    print(f"Elapsed    : {metrics['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
