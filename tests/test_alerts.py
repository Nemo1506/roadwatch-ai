"""Unit tests for civic alert cooldown gate."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from app.config import Settings
from app.database import Database
from app.services.alerts import maybe_dispatch_civic_alert
from app.services.dedup import upsert_detection_atomic


class TestAlerts(unittest.TestCase):
    def _seed_detection(self, db: Database, lat: float = 18.5204, lon: float = 73.8567, sev: str = "HIGH") -> int:
        res = upsert_detection_atomic(
            db,
            latitude=lat,
            longitude=lon,
            heading=0.0,
            severity=sev,
            confidence_kind="heuristic",
            candidate_count=3,
            largest_area_pct=4.5,
            total_area_pct=6.2,
            edge_density_pct=7.0,
            depth_proxy_peak=0.8,
            reporter_label="t",
            note="",
            source_filename="x.jpg",
            resolution="100 x 100",
            engine="test",
            original_url="/uploads/o.jpg",
            overlay_url="/uploads/v.jpg",
            heatmap_url="/uploads/h.jpg",
            embedding=None,
        )
        return int(res.row["id"])

    def test_alert_cooldown_and_severity_gate(self) -> None:
        with TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "alerts.db")
            cfg = Settings(
                db_path=Path(tmp) / "alerts.db",
                upload_dir=Path(tmp) / "uploads",
                enable_email_alerts=False,
                alert_cooldown_hours=48,
                alert_cooldown_radius_m=15.0,
            )
            det_low = self._seed_detection(db, sev="LOW")
            out_low = maybe_dispatch_civic_alert(
                db, cfg, detection_id=det_low, latitude=18.5204, longitude=73.8567,
                severity="LOW", was_merged=False, image_url="/uploads/v.jpg",
            )
            self.assertEqual(out_low.status, "SKIPPED")

            det_high_1 = self._seed_detection(db, lat=18.5204, lon=73.8567, sev="HIGH")
            out_1 = maybe_dispatch_civic_alert(
                db, cfg, detection_id=det_high_1, latitude=18.5204, longitude=73.8567,
                severity="HIGH", was_merged=False, image_url="/uploads/v.jpg",
            )
            self.assertEqual(out_1.status, "DRY_RUN")

            # Second HIGH detection 5 m away inside 48h cooldown -> SUPPRESSED
            det_high_2 = self._seed_detection(db, lat=18.52044, lon=73.8567, sev="HIGH")
            out_2 = maybe_dispatch_civic_alert(
                db, cfg, detection_id=det_high_2, latitude=18.52044, longitude=73.8567,
                severity="HIGH", was_merged=False, image_url="/uploads/v.jpg",
            )
            self.assertEqual(out_2.status, "SUPPRESSED")

            # Merged duplicate -> always SUPPRESSED
            out_merged = maybe_dispatch_civic_alert(
                db, cfg, detection_id=det_high_1, latitude=18.5204, longitude=73.8567,
                severity="CRITICAL", was_merged=True, image_url="/uploads/v.jpg",
            )
            self.assertEqual(out_merged.status, "SUPPRESSED")


if __name__ == "__main__":
    unittest.main()
