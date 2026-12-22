"""Reproducible evaluation harness for RoadWatch AI.

Measures real, calculated metrics (no hardcoded or claimed numbers):
  1. Visual + spatial + heading deduplication Precision / Recall / F1
  2. Welford Z-axis std dev numerical accuracy vs NumPy (normal + large DC offset)
  3. End-to-end /api/analyze latency (P50 / P95 ms)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from app.config import Settings
from app.database import Database
from app.main import create_app
from app.services.dedup import upsert_detection_atomic
from app.services.embeddings import DescriptorEmbedder
from app.services.roughness import welford_std


def _synthetic_scene(seed: int, kind: str = "pothole") -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "pothole":
        img = np.full((320, 480, 3), 128, dtype=np.int16)
        img += rng.integers(-14, 15, size=(320, 480, 1), dtype=np.int16)
        img = np.clip(img, 0, 255).astype(np.uint8)
        cv2.ellipse(img, (220, 170), (74, 46), -10, 0, 360, (34, 32, 30), -1)
        cv2.polylines(img, [np.array([[140, 150], [90, 130], [50, 145]])], False, (30, 30, 30), 3)
        return img
    if kind == "crack_grid":
        img = np.full((320, 480, 3), 155, dtype=np.int16)
        img += rng.integers(-10, 11, size=(320, 480, 3), dtype=np.int16)
        img = np.clip(img, 0, 255).astype(np.uint8)
        for x in range(40, 460, 55):
            cv2.line(img, (x, 20), (x + 18, 300), (62, 58, 52), 4)
        return img
    # Distinct warm-tinted asphalt patch / crosswalk
    img = np.full((320, 480, 3), (95, 112, 130), dtype=np.uint8)
    for y in range(40, 300, 60):
        cv2.rectangle(img, (60, y), (420, y + 26), (225, 222, 208), -1)
    return img


def _perturb_same_scene(img: np.ndarray, shift_x: int = 4, shift_y: int = 2, brightness: int = 6) -> np.ndarray:
    m = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    shifted = cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    return np.clip(shifted.astype(np.int16) + brightness, 0, 255).astype(np.uint8)


def evaluate_dedup() -> dict:
    embedder = DescriptorEmbedder()
    base_pothole = _synthetic_scene(1, "pothole")
    base_crack = _synthetic_scene(2, "crack_grid")
    base_crosswalk = _synthetic_scene(3, "crosswalk")

    # (description, img, lat, lon, heading, expected_merge)
    cases = [
        ("seed pothole", base_pothole, 18.52000, 73.85600, 90.0, False),
        ("dup pothole shifted+bright", _perturb_same_scene(base_pothole, 6, 3, 7), 18.52003, 73.85601, 98.0, True),
        ("dup pothole dark", _perturb_same_scene(base_pothole, -4, 2, -6), 18.52002, 73.85598, 82.0, True),
        ("diff defect same spot (crack)", base_crack, 18.52001, 73.85601, 90.0, False),
        ("dup crack nearby", _perturb_same_scene(base_crack, 4, -2, 5), 18.52003, 73.85602, 102.0, True),
        ("same pothole opposite lane", _perturb_same_scene(base_pothole, 2, 1, 2), 18.52001, 73.85600, 270.0, False),
        ("same pothole 25m away", _perturb_same_scene(base_pothole, 2, 1, 2), 18.52025, 73.85600, 90.0, False),
        ("dup 25m-away pothole", _perturb_same_scene(base_pothole, -3, -2, 4), 18.52027, 73.85601, 95.0, True),
        ("crosswalk false-report near", base_crosswalk, 18.52001, 73.85600, 90.0, False),
        ("dup crosswalk", _perturb_same_scene(base_crosswalk, 3, 1, -5), 18.52002, 73.85601, 96.0, True),
    ]

    tp = fp = tn = fn = 0
    with TemporaryDirectory() as tmp:
        db = Database(Path(tmp) / "eval.db")
        for _, img, lat, lon, heading, expected in cases:
            emb = embedder.embed(img)
            res = upsert_detection_atomic(
                db,
                latitude=lat,
                longitude=lon,
                heading=heading,
                severity="MODERATE",
                confidence_kind="heuristic",
                candidate_count=1,
                largest_area_pct=3.0,
                total_area_pct=3.0,
                edge_density_pct=4.0,
                depth_proxy_peak=0.7,
                reporter_label="eval",
                note="",
                source_filename="eval.jpg",
                resolution="480 x 320",
                engine="eval",
                original_url="/uploads/o.jpg",
                overlay_url="/uploads/v.jpg",
                heatmap_url="/uploads/h.jpg",
                embedding=emb,
            )
            pred = res.was_merged
            if expected and pred:
                tp += 1
            elif not expected and pred:
                fp += 1
            elif not expected and not pred:
                tn += 1
            else:
                fn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "cases": len(cases),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def evaluate_welford() -> dict:
    rng = np.random.default_rng(123)
    normal = rng.normal(0.0, 1.45, size=2000).tolist()
    s_w, _ = welford_std(normal, ddof=1)
    s_np = float(np.std(normal, ddof=1))

    offset = [1e9 + x for x in [1.0, 2.0, 3.0, 4.0, 5.0]]
    o_w, _ = welford_std(offset, ddof=1)
    o_ref = float(np.std([1.0, 2.0, 3.0, 4.0, 5.0], ddof=1))
    return {
        "normal_abs_error": abs(s_w - s_np),
        "large_offset_abs_error": abs(o_w - o_ref),
    }


def evaluate_latency() -> dict:
    scene = _synthetic_scene(9, "pothole")
    ok, buf = cv2.imencode(".jpg", scene, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    payload = buf.tobytes()

    latencies: list[float] = []
    with TemporaryDirectory() as tmp:
        cfg = Settings(db_path=Path(tmp) / "lat.db", upload_dir=Path(tmp) / "uploads")
        client = TestClient(create_app(cfg))
        for i in range(10):
            t0 = time.perf_counter()
            resp = client.post(
                "/api/analyze",
                files={"image": (f"bench_{i}.jpg", payload, "image/jpeg")},
                data={"latitude": str(18.52 + i * 0.001), "longitude": "73.8567", "heading": "90"},
            )
            assert resp.status_code == 201
            latencies.append((time.perf_counter() - t0) * 1000.0)

    return {
        "runs": len(latencies),
        "p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "mean_ms": round(float(np.mean(latencies)), 2),
    }


def main() -> None:
    report = {
        "note": "Measured on synthetic benchmark scenes; replace with labeled field data for production claims.",
        "dedup": evaluate_dedup(),
        "welford": evaluate_welford(),
        "api_latency": evaluate_latency(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
