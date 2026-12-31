#!/usr/bin/env python3
"""Generate before-and-after verification figures for PHerc1447 20261223111419."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates

import run_8139 as R
import spline as S
from validate_transform import load_corr_from_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
FIG = ROOT / "figures"


def norm(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, [2, 99.5])
    if hi <= lo:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


def checker(a: np.ndarray, b: np.ndarray, tile: int = 48) -> np.ndarray:
    an, bn = norm(a), norm(b)
    h, w = an.shape
    yy, xx = np.indices((h, w))
    mask = ((yy // tile) + (xx // tile)) % 2 == 0
    return np.where(mask, an, bn)


def grad_corr(a: np.ndarray, b: np.ndarray) -> float:
    an, bn = norm(a), norm(b)
    gya, gxa = np.gradient(an)
    gyb, gxb = np.gradient(bn)
    ga = np.hypot(gya, gxa).ravel()
    gb = np.hypot(gyb, gxb).ravel()
    ga = ga - ga.mean()
    gb = gb - gb.mean()
    return float((ga * gb).sum() / np.sqrt((ga * ga).sum() * (gb * gb).sum() + 1e-9))


def resample_points(vol, new_xyz: np.ndarray, shape_2d: tuple[int, int]) -> np.ndarray:
    mins = np.floor(new_xyz.min(axis=0)).astype(int) - 2
    maxs = np.ceil(new_xyz.max(axis=0)).astype(int) + 3
    dz = int(maxs[2] - mins[2])
    dy = int(maxs[1] - mins[1])
    dx = int(maxs[0] - mins[0])
    box = R.read_box(vol, int(mins[2]), int(mins[1]), int(mins[0]), dz, dy, dx).astype(np.float32)
    coords = np.stack([new_xyz[:, 2] - mins[2], new_xyz[:, 1] - mins[1], new_xyz[:, 0] - mins[0]])
    return map_coordinates(box, coords, order=1, mode="constant", cval=0.0).reshape(shape_2d)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    tf_path = OUT / "transforms" / R.SCROLL / f"{R.NEW_ID}-to-{R.OLD_ID}-r1" / "fit" / "transform.json"
    tf_data = json.loads(tf_path.read_text())
    corr = load_corr_from_json(tf_data)
    M = corr["matrix"]
    M_inv = S.invert_matrix(M)

    old = R.open_level(R.OLD_PATH, 0)
    new = R.open_level(R.NEW_PATH, 0)

    # Exact same central xz crop as the baseline comparison (y = 4171)
    y = old.shape[1] // 2
    zc = old.shape[0] // 2
    xc = old.shape[2] // 2
    z0, z1 = zc - 280, zc + 280
    x0, x1 = xc - 360, xc + 360

    old_img = np.asarray(old[z0:z1, y, x0:x1], dtype=np.float32)
    before_img = R.read_box(new, z0, y, x0, z1 - z0, 1, x1 - x0)[:, 0, :].astype(np.float32)

    zz = np.arange(z0, z1)
    xx = np.arange(x0, x1)
    ZZ, XX = np.meshgrid(zz, xx, indexing="ij")
    old_xyz = np.stack([XX, np.full_like(ZZ, y), ZZ], axis=-1).reshape(-1, 3).astype(float)

    # Affine-only resampling
    new_xyz_aff = S.apply_affine(M_inv, old_xyz)
    aff_img = resample_points(new, new_xyz_aff, ZZ.shape)

    # Affine + TPS resampling (directly via schema 1.3.0 inverse)
    new_xyz_tps = S.apply_inverse(corr, old_xyz)
    tps_img = resample_points(new, new_xyz_tps, ZZ.shape)

    gc_before = grad_corr(old_img, before_img)
    gc_aff = grad_corr(old_img, aff_img)
    gc_tps = grad_corr(old_img, tps_img)
    print(f"Gradient correlation on y={y} xz crop: before={gc_before:.3f}, affine={gc_aff:.3f}, affine+TPS={gc_tps:.3f}", flush=True)

    # Figure 1: 3-panel checkerboard comparison
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)
    axs[0].imshow(checker(old_img, before_img), cmap="gray", aspect="auto")
    axs[0].set_title(f"Before (raw identity, same index)\ngradient corr = {gc_before:.3f}")
    axs[1].imshow(checker(old_img, aff_img), cmap="gray", aspect="auto")
    axs[1].set_title(f"Global affine only\ngradient corr = {gc_aff:.3f}")
    axs[2].imshow(checker(old_img, tps_img), cmap="gray", aspect="auto")
    axs[2].set_title(f"Affine + TPS (schema 1.3.0)\ngradient corr = {gc_tps:.3f}")
    for ax in axs:
        ax.set_xlabel("x (crop px)")
        ax.set_ylabel("z (crop px)")
    fig.suptitle(f"PHerc1447 {R.NEW_ID} (8.139 um) -> {R.OLD_ID} (8.640 um), xz crop at y={y}")
    f1 = FIG / f"{R.SCROLL}_{R.NEW_ID}_checkerboard_comparison.png"
    fig.savefig(f1, dpi=140)
    plt.close(fig)

    # Figure 2: 3-panel TPS triptych
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)
    axs[0].imshow(norm(old_img), cmap="gray", aspect="auto")
    axs[0].set_title(f"Fixed: {R.OLD_ID} (8.640 um)")
    axs[1].imshow(norm(tps_img), cmap="gray", aspect="auto")
    axs[1].set_title(f"Moving: {R.NEW_ID} after TPS")
    axs[2].imshow(checker(old_img, tps_img), cmap="gray", aspect="auto")
    axs[2].set_title(f"Checkerboard (48 px tiles)\ngradient corr = {gc_tps:.3f}")
    for ax in axs:
        ax.set_xlabel("x (crop px)")
        ax.set_ylabel("z (crop px)")
    fig.suptitle(f"PHerc1447 {R.NEW_ID} -> {R.OLD_ID} after schema 1.3.0 TPS, xz crop at y={y}")
    f2 = FIG / f"{R.SCROLL}_{R.NEW_ID}_tps_triptych.png"
    fig.savefig(f2, dpi=140)
    plt.close(fig)

    # Figure 3: Held-out error vs scroll height z
    mt = json.loads((OUT / "matches" / f"{R.SCROLL}_{R.NEW_ID}.json").read_text())
    good = mt["good"]
    mov = np.array([r["new_zyx"][::-1] for r in good], float)
    fix = np.array([r["old_zyx"][::-1] for r in good], float)
    heights = np.array([r["height_index"] for r in good], int)
    tr = (heights % 2) == 0
    te = ~tr
    M_tr, _ = R.fit_affine(mov[tr], fix[tr], reject=40.0)
    corr_tr = S.fit_correction(fix[tr], mov[tr], M_tr, lam=float(tf_data["deformation"]["regularisation"]))
    err_aff = np.linalg.norm(S.apply_affine(M_tr, mov[te]) - fix[te], axis=1)
    err_tps = np.linalg.norm(S.apply_forward(corr_tr, mov[te]) - fix[te], axis=1)
    z_te = fix[te, 2]

    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)
    axs[0].scatter(z_te, err_aff, color="#d95f02", alpha=0.8, s=36, label=f"Global affine (med {np.median(err_aff):.2f}, max {err_aff.max():.2f})")
    axs[0].scatter(z_te, err_tps, color="#1b9e77", alpha=0.9, s=40, marker="^", label=f"Affine + TPS (med {np.median(err_tps):.2f}, max {err_tps.max():.2f})")
    axs[0].axhline(1.0, color="#666666", linestyle="--", linewidth=1.0, label="1.0 voxel reference")
    axs[0].set_xlabel("Fixed-volume height z (level-0 voxels)")
    axs[0].set_ylabel("Held-out 3D error (fixed 8.640 um voxels)")
    axs[0].set_title(f"Held-out error across scroll height (n={int(te.sum())})")
    axs[0].legend(loc="upper right", fontsize=8.5)
    axs[0].grid(True, alpha=0.25)

    # Sorted CDF / quantile plot of held-out error
    s_aff = np.sort(err_aff)
    s_tps = np.sort(err_tps)
    cdf = (np.arange(len(s_tps)) + 1) / len(s_tps)
    axs[1].plot(s_aff, cdf, color="#d95f02", linewidth=2.0, label="Global affine")
    axs[1].plot(s_tps, cdf, color="#1b9e77", linewidth=2.2, label="Affine + TPS (revised)")
    axs[1].axvline(np.median(err_tps), color="#1b9e77", linestyle=":", linewidth=1.2, label=f"TPS median = {np.median(err_tps):.3f} vox")
    axs[1].axvline(np.quantile(err_tps, 0.95), color="#1b9e77", linestyle="--", linewidth=1.2, label=f"TPS p95 = {np.quantile(err_tps, 0.95):.3f} vox")
    axs[1].set_xlabel("Held-out 3D error (fixed 8.640 um voxels)")
    axs[1].set_ylabel("Cumulative fraction of held-out points")
    axs[1].set_title("Held-out error CDF (n=42)")
    axs[1].legend(loc="lower right", fontsize=8.5)
    axs[1].grid(True, alpha=0.25)

    fig.suptitle(f"PHerc1447 {R.NEW_ID} -> {R.OLD_ID}: Height-stratified held-out validation")
    f3 = FIG / f"{R.SCROLL}_{R.NEW_ID}_error_by_height.png"
    fig.savefig(f3, dpi=140)
    plt.close(fig)

    fig_metrics = {
        "crop": {"y": int(y), "z0": int(z0), "z1": int(z1), "x0": int(x0), "x1": int(x1)},
        "grad_corr_before": gc_before,
        "grad_corr_affine": gc_aff,
        "grad_corr_tps": gc_tps,
        "figures": [str(f1.relative_to(ROOT)), str(f2.relative_to(ROOT)), str(f3.relative_to(ROOT))],
    }
    (FIG / "figure_metrics.json").write_text(json.dumps(fig_metrics, indent=2) + "\n")
    print("saved figures:", fig_metrics["figures"], flush=True)


if __name__ == "__main__":
    main()
