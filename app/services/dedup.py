"""Atomic three-stage spatial + heading + visual deduplication service.

Fixes every issue found in typical naive implementations:
- Zero eval(): strict JSON parsing (and native pgvector SQL in database/postgis_pgvector.sql).
- Best match (highest cosine similarity), not first match above threshold.
- Atomic SQL increment inside a serialized IMMEDIATE transaction (no lost updates).
- Null-safe embedding handling (never stores broken "[]" vectors).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from app.database import Database
from app.services.embeddings import cosine_similarity

EARTH_RADIUS_M = 6_371_000.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two WGS84 coordinates."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def angular_diff_deg(a: float, b: float) -> float:
    """Circular shortest angular distance in [0, 180] degrees."""
    diff = abs((a - b) % 360.0)
    return min(diff, 360.0 - diff)


@dataclass(frozen=True)
class DedupResult:
    row: dict[str, Any]
    was_merged: bool
    match_similarity: float | None
    match_distance_m: float | None


def upsert_detection_atomic(
    db: Database,
    *,
    latitude: float,
    longitude: float,
    heading: float,
    severity: str,
    confidence_kind: str,
    candidate_count: int,
    largest_area_pct: float,
    total_area_pct: float,
    edge_density_pct: float,
    depth_proxy_peak: float,
    reporter_label: str,
    note: str,
    source_filename: str,
    resolution: str,
    engine: str,
    original_url: str,
    overlay_url: str,
    heatmap_url: str,
    surface_url: str | None = None,
    embedding: list[float] | None,
    radius_m: float = 8.0,
    heading_tol_deg: float = 45.0,
    min_similarity: float = 0.85,
    max_age_days: int = 90,
) -> DedupResult:
    """Atomically merge into the BEST matching detection or insert a new record."""
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    cutoff_iso = (now - timedelta(days=max_age_days)).isoformat()

    # Fast lat/lon bounding box pre-filter (roughly radius * 1.5 margin)
    lat_delta = (radius_m * 1.5) / 111_320.0
    cos_lat = max(0.05, abs(math.cos(math.radians(latitude))))
    lon_delta = lat_delta / cos_lat

    encoded_emb = Database.encode_embedding(embedding)

    def _tx(conn) -> DedupResult:
        best_id: int | None = None
        best_sim: float = -1.0
        best_dist: float | None = None

        if embedding is not None and len(embedding) > 0:
            rows = conn.execute(
                """
                SELECT id, latitude, longitude, heading, embedding_json
                FROM detections
                WHERE last_seen >= ?
                  AND latitude BETWEEN ? AND ?
                  AND longitude BETWEEN ? AND ?
                  AND embedding_json IS NOT NULL
                """,
                (
                    cutoff_iso,
                    latitude - lat_delta,
                    latitude + lat_delta,
                    longitude - lon_delta,
                    longitude + lon_delta,
                ),
            ).fetchall()

            for cand in rows:
                dist = haversine_m(latitude, longitude, cand["latitude"], cand["longitude"])
                if dist > radius_m:
                    continue
                if angular_diff_deg(cand["heading"], heading) > heading_tol_deg:
                    continue
                cand_vec = Database.decode_embedding(cand["embedding_json"])
                if cand_vec is None or len(cand_vec) != len(embedding):
                    continue
                sim = cosine_similarity(embedding, cand_vec)
                if sim >= min_similarity and sim > best_sim:
                    best_sim = sim
                    best_id = int(cand["id"])
                    best_dist = round(dist, 2)

        if best_id is not None:
            conn.execute(
                """
                UPDATE detections
                SET report_count = report_count + 1,
                    last_seen = ?,
                    original_url = ?,
                    overlay_url = ?,
                    heatmap_url = ?,
                    surface_url = COALESCE(?, surface_url),
                    severity = CASE
                        WHEN ? = 'CRITICAL' THEN 'CRITICAL'
                        WHEN ? = 'HIGH' AND severity IN ('LOW', 'MODERATE') THEN 'HIGH'
                        WHEN ? = 'MODERATE' AND severity = 'LOW' THEN 'MODERATE'
                        ELSE severity
                    END
                WHERE id = ?
                """,
                (now_iso, original_url, overlay_url, heatmap_url, surface_url, severity, severity, severity, best_id),
            )
            merged = conn.execute("SELECT * FROM detections WHERE id = ?", (best_id,)).fetchone()
            return DedupResult(
                row=dict(merged),
                was_merged=True,
                match_similarity=round(best_sim, 4),
                match_distance_m=best_dist,
            )

        cur = conn.execute(
            """
            INSERT INTO detections (
                created_at, last_seen, latitude, longitude, heading,
                severity, confidence_kind, candidate_count, largest_area_pct,
                total_area_pct, edge_density_pct, depth_proxy_peak,
                report_count, reporter_label, note, source_filename,
                resolution, engine, original_url, overlay_url, heatmap_url,
                surface_url, embedding_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_iso,
                now_iso,
                latitude,
                longitude,
                heading % 360.0,
                severity,
                confidence_kind,
                candidate_count,
                largest_area_pct,
                total_area_pct,
                edge_density_pct,
                depth_proxy_peak,
                reporter_label,
                note,
                source_filename,
                resolution,
                engine,
                original_url,
                overlay_url,
                heatmap_url,
                surface_url,
                encoded_emb,
            ),
        )
        new_id = int(cur.lastrowid)
        inserted = conn.execute("SELECT * FROM detections WHERE id = ?", (new_id,)).fetchone()
        return DedupResult(
            row=dict(inserted),
            was_merged=False,
            match_similarity=None,
            match_distance_m=None,
        )

    return db.execute_in_transaction(_tx)
