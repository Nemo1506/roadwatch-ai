"""Unit tests for SegFormer road-mask filtering, Supabase env parsing, and edge ping."""

from __future__ import annotations

import unittest
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services.neural_pipeline import (
    DetectionCandidate,
    compute_road_overlap_ratio,
    filter_detections_by_road_mask,
)
from app.services.supabase_store import SupabaseSettings


class TestNeuralMaskAndEdge(unittest.TestCase):
    def test_road_mask_rejects_offroad_false_positives(self) -> None:
        # 100x100 scene where only bottom half (y >= 50) is drivable road
        road_mask = np.zeros((100, 100), dtype=bool)
        road_mask[50:, :] = True

        on_road = DetectionCandidate(x1=20, y1=60, x2=60, y2=90, confidence=0.9)
        borderline = DetectionCandidate(x1=20, y1=40, x2=60, y2=60, confidence=0.8)  # 50% road
        sky_tree = DetectionCandidate(x1=10, y1=5, x2=40, y2=35, confidence=0.7)

        self.assertAlmostEqual(compute_road_overlap_ratio((20, 60, 60, 90), road_mask), 1.0)
        self.assertAlmostEqual(compute_road_overlap_ratio((20, 40, 60, 60), road_mask), 0.5)
        self.assertAlmostEqual(compute_road_overlap_ratio((10, 5, 40, 35), road_mask), 0.0)

        kept, rejected = filter_detections_by_road_mask(
            [on_road, borderline, sky_tree], road_mask, min_road_overlap=0.55
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].road_overlap_ratio, 1.0)
        self.assertEqual(len(rejected), 2)

    def test_supabase_env_optional(self) -> None:
        self.assertIsNone(SupabaseSettings.from_env())

    def test_edge_ping_endpoint(self) -> None:
        with TemporaryDirectory() as tmp:
            cfg = Settings(db_path=Path(tmp) / "t.db", upload_dir=Path(tmp) / "u")
            client = TestClient(create_app(cfg))
            resp = client.get("/api/edge/ping")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertTrue(body["ok"])
            self.assertEqual(body["dedup_radius_m"], cfg.dedup_radius_m)


if __name__ == "__main__":
    unittest.main()
