"""End-to-end FastAPI tests for RoadWatch AI."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _make_pothole_jpeg(shift_x: int = 0, brightness: int = 0) -> bytes:
    rng = np.random.default_rng(7)
    road = np.full((360, 640, 3), 130, dtype=np.int16)
    road += rng.integers(-12, 13, size=(360, 640, 1), dtype=np.int16)
    road = np.clip(road + brightness, 0, 255).astype(np.uint8)
    cv2.ellipse(road, (280 + shift_x, 200), (88, 52), -8, 0, 360, (36, 34, 32), -1)
    cv2.ellipse(road, (480 + shift_x, 150), (42, 28), 14, 0, 360, (42, 40, 38), -1)
    cv2.polylines(road, [np.array([[180, 180], [130, 155], [90, 170]])], False, (35, 35, 35), 3)
    ok, buf = cv2.imencode(".jpg", road, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    return buf.tobytes()


class TestAPI(unittest.TestCase):
    def test_full_lifecycle(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = Settings(
                db_path=tmp_path / "rw.db",
                upload_dir=tmp_path / "uploads",
                enable_email_alerts=False,
                max_upload_bytes=2 * 1024 * 1024,
            )
            client = TestClient(create_app(cfg))

            # Health & UI
            self.assertEqual(client.get("/healthz").status_code, 200)
            self.assertEqual(client.get("/").status_code, 200)

            # Invalid file rejected
            r_bad = client.post(
                "/api/analyze",
                files={"image": ("notes.txt", b"hello", "text/plain")},
            )
            self.assertEqual(r_bad.status_code, 400)

            # Corrupt jpeg rejected
            r_corrupt = client.post(
                "/api/analyze",
                files={"image": ("bad.jpg", b"not-a-jpeg", "image/jpeg")},
            )
            self.assertEqual(r_corrupt.status_code, 400)

            # Upload 1: new hazard
            img1 = _make_pothole_jpeg(shift_x=0, brightness=0)
            r1 = client.post(
                "/api/analyze",
                files={"image": ("pothole_a.jpg", img1, "image/jpeg")},
                data={"latitude": "18.5204", "longitude": "73.8567", "heading": "90", "note": "first report"},
            )
            self.assertEqual(r1.status_code, 201, r1.text)
            d1 = r1.json()
            self.assertFalse(d1["detection"]["was_merged"])
            self.assertEqual(d1["detection"]["report_count"], 1)

            # Verify generated artifacts are served
            for url_key in ("original_url", "overlay_url", "heatmap_url"):
                ar = client.get(d1["detection"][url_key])
                self.assertEqual(ar.status_code, 200)
                self.assertTrue(ar.headers["content-type"].startswith("image/"))

            # Upload 2: slightly shifted/brightened near same GPS + heading -> MERGED
            img2 = _make_pothole_jpeg(shift_x=5, brightness=4)
            r2 = client.post(
                "/api/analyze",
                files={"image": ("pothole_b.jpg", img2, "image/jpeg")},
                data={"latitude": "18.52042", "longitude": "73.85671", "heading": "95", "note": "duplicate"},
            )
            self.assertEqual(r2.status_code, 201, r2.text)
            d2 = r2.json()
            self.assertTrue(d2["detection"]["was_merged"])
            self.assertEqual(d2["detection"]["id"], d1["detection"]["id"])
            self.assertEqual(d2["detection"]["report_count"], 2)
            self.assertEqual(d2["alert_status"], "SUPPRESSED")

            # Telemetry ingest + simulate
            rt = client.post(
                "/api/telemetry",
                json={"latitude": 18.5205, "longitude": 73.8568, "z_samples": [0.2, -0.3, 1.8, -2.1, 0.5]},
            )
            self.assertEqual(rt.status_code, 201)
            self.assertEqual(rt.json()["sample_count"], 5)

            rs = client.post("/api/telemetry/simulate")
            self.assertEqual(rs.status_code, 200)
            self.assertEqual(rs.json()["points_inserted"], 18)

            # Overview reflects counts
            ov = client.get("/api/overview").json()
            self.assertEqual(ov["unique_reports"], 1)
            self.assertEqual(ov["merged_duplicates"], 1)
            self.assertEqual(ov["telemetry_points"], 19)

            # 3D surface JSON exported and served
            self.assertIsNotNone(d1["detection"]["surface_url"])
            surf_r = client.get(d1["detection"]["surface_url"])
            self.assertEqual(surf_r.status_code, 200)
            self.assertEqual(surf_r.json()["grid_size"], 44)

            # Complaint desk lifecycle: OPEN -> REPORTED -> RESOLVED -> DELETE
            c_create = client.post(
                "/api/complaints",
                json={
                    "title": "Deep pothole near bus stop",
                    "description": "Lane 2 needs patching before evening peak.",
                    "priority": "HIGH",
                    "detection_id": d1["detection"]["id"],
                },
            )
            self.assertEqual(c_create.status_code, 201)
            cid = c_create.json()["id"]
            self.assertEqual(c_create.json()["status"], "OPEN")

            c_patch = client.patch(
                f"/api/complaints/{cid}",
                json={"status": "RESOLVED", "resolution_note": "Patched by crew"},
            )
            self.assertEqual(c_patch.status_code, 200)
            self.assertEqual(c_patch.json()["status"], "RESOLVED")
            self.assertEqual(c_patch.json()["resolution_note"], "Patched by crew")

            self.assertEqual(client.delete(f"/api/complaints/{cid}").status_code, 200)

            # Video patrol upload: 6 identical/shifted frames -> 1 new + rest merged
            vid_path = tmp_path / "patrol.avi"
            vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (640, 360))
            base_frame = cv2.imdecode(np.frombuffer(img1, dtype=np.uint8), cv2.IMREAD_COLOR)
            for _ in range(6):
                vw.write(base_frame)
            vw.release()
            rv = client.post(
                "/api/analyze/video",
                files={"video": ("patrol.avi", vid_path.read_bytes(), "video/x-msvideo")},
                data={
                    "start_lat": "18.52500",
                    "start_lon": "73.85900",
                    "end_lat": "18.52503",
                    "end_lon": "73.85901",
                    "heading": "90",
                    "max_frames": "4",
                },
            )
            self.assertEqual(rv.status_code, 201, rv.text)
            vb = rv.json()
            self.assertEqual(vb["keyframes_analyzed"], 4)
            self.assertEqual(vb["new_hazards"], 1)
            self.assertEqual(vb["merged_duplicates"], 3)

            # Invalid video extension rejected
            rv_bad = client.post(
                "/api/analyze/video",
                files={"video": ("bad.txt", b"nope", "text/plain")},
            )
            self.assertEqual(rv_bad.status_code, 400)

            # Delete cleans up record
            del_r = client.delete(f"/api/detections/{d1['detection']['id']}")
            self.assertEqual(del_r.status_code, 200)
            self.assertEqual(client.get(f"/api/detections/{d1['detection']['id']}").status_code, 404)


if __name__ == "__main__":
    unittest.main()
