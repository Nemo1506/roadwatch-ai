"""Optional Supabase (PostgreSQL + PostGIS + pgvector) adapter for cloud deployments.

Uses the atomic RPCs defined in database/postgis_pgvector.sql:
- upsert_detection_dedup(...)
- check_recent_complaint(...)

When SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY are absent, RoadWatch AI runs cleanly
on local SQLite (WAL mode) with zero errors.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SupabaseSettings:
    url: str
    service_role_key: str
    storage_bucket: str = "roadwatch-evidence"

    @classmethod
    def from_env(cls) -> "SupabaseSettings | None":
        url = os.getenv("SUPABASE_URL", "").strip()
        key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        bucket = os.getenv("SUPABASE_STORAGE_BUCKET", "roadwatch-evidence").strip()
        if not url or not key or "your-project" in url.lower():
            return None
        return cls(url=url, service_role_key=key, storage_bucket=bucket)


class SupabaseStore:
    """Thin, safe wrapper around Supabase PostGIS + pgvector RPCs (zero eval)."""

    def __init__(self, settings: SupabaseSettings) -> None:
        self.settings = settings
        from supabase import create_client

        self._client = create_client(settings.url, settings.service_role_key)

    def upload_evidence(self, filename: str, jpeg_bytes: bytes) -> str:
        self._client.storage.from_(self.settings.storage_bucket).upload(
            filename,
            jpeg_bytes,
            {"content-type": "image/jpeg"},
        )
        return self._client.storage.from_(self.settings.storage_bucket).get_public_url(filename)

    def upsert_detection(
        self,
        *,
        latitude: float,
        longitude: float,
        heading: float,
        image_url: str,
        severity: str,
        embedding: list[float] | None,
        reporter_label: str,
        radius_m: float = 8.0,
        heading_tol_deg: float = 45.0,
        min_sim: float = 0.85,
    ) -> dict[str, Any]:
        # Pass typed float list directly to pgvector (never stringified/eval'd)
        resp = self._client.rpc(
            "upsert_detection_dedup",
            {
                "p_lat": latitude,
                "p_lon": longitude,
                "p_heading": heading,
                "p_image_url": image_url,
                "p_severity": severity,
                "p_embedding": embedding,
                "p_reporter_label": reporter_label,
                "p_radius_m": radius_m,
                "p_heading_tol": heading_tol_deg,
                "p_min_sim": min_sim,
            },
        ).execute()
        rows = resp.data or []
        return rows[0] if rows else {}

    def has_recent_alert(
        self,
        latitude: float,
        longitude: float,
        cooldown_hours: int = 48,
        radius_m: float = 15.0,
    ) -> bool:
        resp = self._client.rpc(
            "check_recent_complaint",
            {
                "p_lat": latitude,
                "p_lon": longitude,
                "p_cooldown_hours": cooldown_hours,
                "p_radius_m": radius_m,
            },
        ).execute()
        return bool(resp.data)
