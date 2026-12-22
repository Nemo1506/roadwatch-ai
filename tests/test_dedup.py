"""Unit tests for atomic spatial + heading + visual deduplication."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from app.database import Database
from app.services.dedup import angular_diff_deg, haversine_m, upsert_detection_atomic


class TestDedup(unittest.TestCase):
    def test_angular_diff_wraparound(self) -> None:
        self.assertAlmostEqual(angular_diff_deg(355.0, 5.0), 10.0)
        self.assertAlmostEqual(angular_diff_deg(10.0, 350.0), 20.0)
        self.assertAlmostEqual(angular_diff_deg(0.0, 180.0), 180.0)
        self.assertAlmostEqual(angular_diff_deg(90.0, 135.0), 45.0)

    def test_haversine_distance(self) -> None:
        d_same = haversine_m(18.5204, 73.8567, 18.5204, 73.8567)
        self.assertAlmostEqual(d_same, 0.0, places=3)
        # ~0.00005 deg latitude is ~5.56 m
        d_near = haversine_m(18.5204, 73.8567, 18.52045, 73.8567)
        self.assertTrue(5.0 < d_near < 6.2)

    def test_decode_embedding_rejects_code_payload(self) -> None:
        self.assertIsNone(Database.decode_embedding("__import__('os').system('echo pwned')"))
        self.assertIsNone(Database.decode_embedding("[]"))
        self.assertEqual(Database.decode_embedding("[0.1, 0.2]"), [0.1, 0.2])

    def test_best_match_merge_and_heading_gate(self) -> None:
        with TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "test.db")
            vec_a = [1.0, 0.0, 0.0]
            vec_b = [0.92, 0.39, 0.0]   # ~0.92 cos sim with vec_a
            vec_c = [0.99, 0.14, 0.0]   # ~0.99 cos sim with vec_a (BETTER match)
            vec_query = [0.998, 0.06, 0.0]

            kwargs = dict(
                confidence_kind="heuristic",
                candidate_count=1,
                largest_area_pct=4.0,
                total_area_pct=4.0,
                edge_density_pct=5.0,
                depth_proxy_peak=0.7,
                reporter_label="node-1",
                note="",
                source_filename="a.jpg",
                resolution="100 x 100",
                engine="test",
                original_url="/uploads/o.jpg",
                overlay_url="/uploads/v.jpg",
                heatmap_url="/uploads/h.jpg",
            )

            r1 = upsert_detection_atomic(db, latitude=18.5204, longitude=73.8567, heading=10.0, severity="MODERATE", embedding=vec_b, **kwargs)
            self.assertFalse(r1.was_merged)

            # Seed a second distinct candidate with a higher-similarity vector via direct SQL
            # to prove best-match selection (NOT first-match) works deterministically.
            from datetime import datetime, timezone
            now_iso = datetime.now(timezone.utc).isoformat()
            db.execute_in_transaction(
                lambda conn: conn.execute(
                    """
                    INSERT INTO detections (
                        created_at, last_seen, latitude, longitude, heading,
                        severity, confidence_kind, candidate_count, largest_area_pct,
                        total_area_pct, edge_density_pct, depth_proxy_peak,
                        report_count, reporter_label, note, source_filename,
                        resolution, engine, original_url, overlay_url, heatmap_url,
                        embedding_json
                    ) VALUES (?, ?, 18.52041, 73.8567, 15.0, 'MODERATE', 'heuristic', 1, 4.0, 4.0, 5.0, 0.7, 1, 'node-2', '', 'c.jpg', '100 x 100', 'test', '/uploads/o.jpg', '/uploads/v.jpg', '/uploads/h.jpg', ?)
                    """,
                    (now_iso, now_iso, Database.encode_embedding(vec_c)),
                )
            )
            r2_id = db.fetch_one("SELECT id FROM detections WHERE source_filename = 'c.jpg'")["id"]

            # Opposite lane (180 deg) rejected by heading tolerance
            r3 = upsert_detection_atomic(
                db, latitude=18.5204, longitude=73.8567, heading=180.0, severity="HIGH", embedding=vec_a, **kwargs
            )
            self.assertFalse(r3.was_merged)

            # Query closer to vec_c (~0.996) than vec_b (~0.942) -> MUST merge into r2_id
            r4 = upsert_detection_atomic(
                db, latitude=18.52041, longitude=73.8567, heading=12.0, severity="CRITICAL", embedding=vec_query, **kwargs
            )
            self.assertTrue(r4.was_merged)
            self.assertEqual(r4.row["id"], r2_id)
            self.assertEqual(r4.row["severity"], "CRITICAL")
            self.assertEqual(r4.row["report_count"], 2)

            # Null embedding safely inserts new row without crashing
            r_null = upsert_detection_atomic(
                db, latitude=18.5204, longitude=73.8567, heading=10.0, severity="LOW", embedding=None, **kwargs
            )
            self.assertFalse(r_null.was_merged)


if __name__ == "__main__":
    unittest.main()
