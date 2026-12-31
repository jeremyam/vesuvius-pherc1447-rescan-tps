"""Schema 1.3 thin-plate residual correction, matching villa deformable.py."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

INTERPOLATION_LAM = 1e-12


def normalisation(points):
    points = np.asarray(points, float)
    centre = points.mean(0)
    scale = float(np.linalg.norm(points - centre, axis=1).max())
    return centre, (scale or 1.0)


def kernel(left, right):
    return -cdist(np.asarray(left, float), np.asarray(right, float))


def fit_spline(targets, points, lam):
    points = np.asarray(points, float)
    targets = np.asarray(targets, float)
    centre, scale = normalisation(points)
    control = (points - centre) / scale
    n = len(control)
    design = np.hstack([np.ones((n, 1)), control])
    matrix = np.zeros((n + 4, n + 4))
    matrix[:n, :n] = kernel(control, control)
    if lam > INTERPOLATION_LAM:
        matrix[:n, :n] += lam * np.eye(n)
    matrix[:n, n:] = design
    matrix[n:, :n] = design.T
    rhs = np.zeros((n + 4, 3))
    rhs[:n] = targets
    solution = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
    return {
        "centre": centre,
        "scale": scale,
        "points": points,
        "control": control,
        "weights": solution[:n],
        "affine": solution[n:],
        "lam": float(lam),
    }


def apply_spline(model, points):
    points = np.asarray(points, float)
    chunk = (points - model["centre"]) / model["scale"]
    design = np.hstack([np.ones((len(points), 1)), chunk])
    return kernel(chunk, model["control"]) @ model["weights"] + design @ model["affine"]


def invert_matrix(matrix):
    matrix = np.asarray(matrix, float)
    linear = np.linalg.inv(matrix[:, :3])
    return np.hstack([linear, (-linear @ matrix[:, 3])[:, None]])


def apply_affine(matrix, points):
    points = np.asarray(points, float)
    return points @ matrix[:, :3].T + matrix[:, 3]


def fit_correction(fixed, moving, matrix, lam):
    fixed = np.asarray(fixed, float)
    moving = np.asarray(moving, float)
    matrix = np.asarray(matrix, float)
    residual = fixed - apply_affine(matrix, moving)
    spline = fit_spline(residual, moving, lam)
    backward = invert_matrix(matrix)
    inverse_residual = moving - apply_affine(backward, fixed)
    inverse = fit_spline(inverse_residual, fixed, lam)
    return {"matrix": matrix, "spline": spline, "inverse": inverse, "lam": float(lam)}


def apply_forward(corr, moving):
    return apply_affine(corr["matrix"], moving) + apply_spline(corr["spline"], moving)


def apply_inverse(corr, fixed):
    backward = invert_matrix(corr["matrix"])
    return apply_affine(backward, fixed) + apply_spline(corr["inverse"], fixed)


def round_trip_error(corr):
    forward = apply_forward(corr, corr["spline"]["points"])
    low, high = forward.min(0), forward.max(0)
    middle, half = (low + high) / 2.0, (high - low) / 2.0
    axis = np.linspace(-1.5, 1.5, 9)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    probe = middle + grid * half
    back = apply_inverse(corr, probe)
    return float(np.abs(apply_forward(corr, back) - probe).max())


def deformation_json(corr):
    spline = corr["spline"]
    inverse = corr["inverse"]
    return {
        "model": "thin-plate-spline",
        "kernel": "-r",
        "centre": spline["centre"].tolist(),
        "scale": float(spline["scale"]),
        "regularisation": float(corr["lam"]),
        "control_points": spline["points"].tolist(),
        "weights": spline["weights"].tolist(),
        "affine": spline["affine"].tolist(),
        "inverse": {
            "centre": inverse["centre"].tolist(),
            "scale": float(inverse["scale"]),
            "control_points": inverse["points"].tolist(),
            "weights": inverse["weights"].tolist(),
            "affine": inverse["affine"].tolist(),
            "round_trip_max": round_trip_error(corr),
        },
    }
