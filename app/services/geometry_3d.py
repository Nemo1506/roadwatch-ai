"""Original 3D depression-surface geometry utilities (RANSAC plane fitting + gating).

Design notes:
- Pure NumPy implementation (zero PyTorch required).
- When fed metric depth (e.g. from Depth Anything V2 on Linux/Colab), residuals reflect
  physical depression depth in meters.
- When fed RoadWatch's local OpenCV relative contrast/depression proxy map, residuals are
  strictly dimensionless relative relief in [0, 1] — never presented as metric cm/liters.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class PlaneFitResult:
    coefficients: tuple[float, float, float]  # z = ax + by + c (normalized coords)
    inlier_ratio: float
    residual_map: np.ndarray  # positive values = depression below fitted plane
    peak_depression: float
    is_valid_cavity: bool
    rejection_reason: str | None


def fit_ground_plane_ransac(
    height_map: np.ndarray,
    *,
    border_ratio: float = 0.14,
    inlier_threshold: float = 0.08,
    max_trials: int = 80,
    seed: int = 42,
) -> tuple[tuple[float, float, float], float]:
    """Fit z = a*x + b*y + c to outer border pixels using deterministic RANSAC."""
    h, w = height_map.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w]
    xn = xs.astype(np.float64) / max(1, w - 1)
    yn = ys.astype(np.float64) / max(1, h - 1)
    zn = height_map.astype(np.float64)

    bh = max(2, int(round(h * border_ratio)))
    bw = max(2, int(round(w * border_ratio)))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bh, :] = True
    border_mask[-bh:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True

    bx = xn[border_mask]
    by = yn[border_mask]
    bz = zn[border_mask]
    n = bx.size
    if n < 6:
        return (0.0, 0.0, float(np.median(zn))), 1.0

    rng = np.random.default_rng(seed)
    best_coef = (0.0, 0.0, float(np.median(bz)))
    best_inliers = -1
    design_all = np.column_stack([bx, by, np.ones(n)])

    for _ in range(max_trials):
        idx = rng.choice(n, size=3, replace=False)
        A = design_all[idx]
        if abs(np.linalg.det(A)) < 1e-9:
            continue
        coef = np.linalg.solve(A, bz[idx])
        preds = design_all @ coef
        inliers = int(np.count_nonzero(np.abs(bz - preds) <= inlier_threshold))
        if inliers > best_inliers:
            best_inliers = inliers
            best_coef = (float(coef[0]), float(coef[1]), float(coef[2]))

    # Refine least-squares fit on best inliers
    a, b, c = best_coef
    inlier_mask = np.abs(bz - (a * bx + b * by + c)) <= inlier_threshold
    if np.count_nonzero(inlier_mask) >= 6:
        refined, *_ = np.linalg.lstsq(design_all[inlier_mask], bz[inlier_mask], rcond=None)
        best_coef = (float(refined[0]), float(refined[1]), float(refined[2]))
        inlier_ratio = float(np.count_nonzero(inlier_mask) / float(n))
    else:
        inlier_ratio = max(0.0, best_inliers / float(n))

    return best_coef, round(inlier_ratio, 4)


def gate_cavity_depression(
    height_map: np.ndarray,
    *,
    min_peak: float = 0.18,
    min_area_fraction: float = 0.008,
    inlier_threshold: float = 0.08,
) -> PlaneFitResult:
    """Fit a ground plane to border pixels and check whether a significant pit exists."""
    h, w = height_map.shape[:2]
    coef, inlier_ratio = fit_ground_plane_ransac(height_map, inlier_threshold=inlier_threshold)
    a, b, c = coef
    ys, xs = np.mgrid[0:h, 0:w]
    xn = xs.astype(np.float64) / max(1, w - 1)
    yn = ys.astype(np.float64) / max(1, h - 1)
    plane = a * xn + b * yn + c

    # Depression below plane (positive = deeper cavity)
    residual = np.clip(plane - height_map.astype(np.float64), 0.0, None)
    peak = float(np.max(residual)) if residual.size else 0.0
    cavity_pixels = int(np.count_nonzero(residual >= min_peak * 0.6))
    area_frac = cavity_pixels / float(max(1, h * w))

    if peak < min_peak:
        return PlaneFitResult(
            coefficients=coef,
            inlier_ratio=inlier_ratio,
            residual_map=residual,
            peak_depression=round(peak, 4),
            is_valid_cavity=False,
            rejection_reason=f"Peak depression {peak:.3f} below threshold {min_peak:.3f}.",
        )
    if area_frac < min_area_fraction:
        return PlaneFitResult(
            coefficients=coef,
            inlier_ratio=inlier_ratio,
            residual_map=residual,
            peak_depression=round(peak, 4),
            is_valid_cavity=False,
            rejection_reason=f"Cavity area {area_frac:.4f} below minimum {min_area_fraction:.4f}.",
        )
    return PlaneFitResult(
        coefficients=coef,
        inlier_ratio=inlier_ratio,
        residual_map=residual,
        peak_depression=round(peak, 4),
        is_valid_cavity=True,
        rejection_reason=None,
    )


def export_surface_grid(
    proxy_u8: np.ndarray,
    output_path: Path,
    *,
    grid_size: int = 44,
) -> dict:
    """Downsample a 0..255 depression-proxy map into a compact JSON heightfield for 3D Canvas."""
    small = cv2.resize(proxy_u8, (grid_size, grid_size), interpolation=cv2.INTER_AREA)
    # Invert so higher proxy (darker depression) dips BELOW the road plane (negative z)
    norm_relief = small.astype(np.float32) / 255.0
    height_map = 1.0 - norm_relief  # flat road ≈ high, pothole pit ≈ low
    fit = gate_cavity_depression(height_map, min_peak=0.20, min_area_fraction=0.01)

    grid_vals = np.round(norm_relief, 3).tolist()
    payload = {
        "kind": "relative_depression_proxy",
        "note": "Relative contrast relief in [0, 1] (not metric cm/liters).",
        "grid_size": grid_size,
        "inlier_ratio": fit.inlier_ratio,
        "peak_depression_rel": fit.peak_depression,
        "is_valid_cavity_rel": fit.is_valid_cavity,
        "plane_coef": [round(x, 4) for x in fit.coefficients],
        "heights": grid_vals,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload
