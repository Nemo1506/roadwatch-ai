"""Unit tests for RANSAC border ground-plane fitting, cavity gating, and 3D grid export."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from app.services.geometry_3d import (
    export_surface_grid,
    fit_ground_plane_ransac,
    gate_cavity_depression,
)


class TestGeometry3D(unittest.TestCase):
    def test_ransac_recovers_tilted_plane_ignoring_pit(self) -> None:
        h, w = 48, 48
        ys, xs = np.mgrid[0:h, 0:w]
        xn = xs.astype(np.float64) / (w - 1)
        yn = ys.astype(np.float64) / (h - 1)
        # Tilted flat road plane: z = 0.2*x - 0.1*y + 0.8
        surface = 0.2 * xn - 0.1 * yn + 0.8
        # Carve a centered pothole cavity
        dist2 = (xn - 0.5) ** 2 + (yn - 0.5) ** 2
        surface[dist2 < 0.04] -= 0.45

        coef, inlier_ratio = fit_ground_plane_ransac(surface)
        self.assertAlmostEqual(coef[0], 0.2, places=2)
        self.assertAlmostEqual(coef[1], -0.1, places=2)
        self.assertAlmostEqual(coef[2], 0.8, places=2)
        self.assertGreater(inlier_ratio, 0.95)

        fit = gate_cavity_depression(surface, min_peak=0.20, min_area_fraction=0.02)
        self.assertTrue(fit.is_valid_cavity)
        self.assertGreater(fit.peak_depression, 0.35)

    def test_flat_surface_rejected(self) -> None:
        rng = np.random.default_rng(0)
        flat = np.full((40, 40), 0.8, dtype=np.float64) + rng.normal(0.0, 0.01, size=(40, 40))
        fit = gate_cavity_depression(flat, min_peak=0.20, min_area_fraction=0.01)
        self.assertFalse(fit.is_valid_cavity)
        self.assertIsNotNone(fit.rejection_reason)

    def test_export_surface_grid(self) -> None:
        proxy = np.full((120, 160), 25, dtype=np.uint8)
        proxy[40:80, 60:100] = 220  # strong central depression proxy
        with TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "surf.json"
            payload = export_surface_grid(proxy, out_path, grid_size=32)
            self.assertTrue(out_path.exists())
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["grid_size"], 32)
            self.assertEqual(len(loaded["heights"]), 32)
            self.assertEqual(len(loaded["heights"][0]), 32)
            self.assertTrue(payload["is_valid_cavity_rel"])


if __name__ == "__main__":
    unittest.main()
