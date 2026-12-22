"""SQLite database layer (WAL mode, parameterized SQL, zero eval) for local runs.

Production PostgreSQL + PostGIS + pgvector equivalent lives in database/postgis_pgvector.sql.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

_DB_LOCK = threading.Lock()


class Database:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level="IMMEDIATE")
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with _DB_LOCK:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS detections (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TEXT NOT NULL,
                        last_seen TEXT NOT NULL,
                        latitude REAL NOT NULL,
                        longitude REAL NOT NULL,
                        heading REAL NOT NULL DEFAULT 0.0,
                        severity TEXT NOT NULL,
                        confidence_kind TEXT NOT NULL DEFAULT 'heuristic',
                        candidate_count INTEGER NOT NULL DEFAULT 0,
                        largest_area_pct REAL NOT NULL DEFAULT 0.0,
                        total_area_pct REAL NOT NULL DEFAULT 0.0,
                        edge_density_pct REAL NOT NULL DEFAULT 0.0,
                        depth_proxy_peak REAL NOT NULL DEFAULT 0.0,
                        report_count INTEGER NOT NULL DEFAULT 1,
                        reporter_label TEXT NOT NULL DEFAULT 'operator',
                        note TEXT NOT NULL DEFAULT '',
                        source_filename TEXT NOT NULL,
                        resolution TEXT NOT NULL,
                        engine TEXT NOT NULL,
                        original_url TEXT NOT NULL,
                        overlay_url TEXT NOT NULL,
                        heatmap_url TEXT NOT NULL,
                        surface_url TEXT,
                        embedding_json TEXT
                    );

                    CREATE INDEX IF NOT EXISTS idx_detections_last_seen
                        ON detections(last_seen DESC);
                    CREATE INDEX IF NOT EXISTS idx_detections_geo
                        ON detections(latitude, longitude);

                    CREATE TABLE IF NOT EXISTS road_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        latitude REAL NOT NULL,
                        longitude REAL NOT NULL,
                        roughness REAL NOT NULL,
                        sample_count INTEGER NOT NULL DEFAULT 0,
                        roughness_grade TEXT NOT NULL,
                        speed_kmh REAL NOT NULL DEFAULT 0.0,
                        device_label TEXT NOT NULL DEFAULT 'web-sensor'
                    );

                    CREATE INDEX IF NOT EXISTS idx_road_logs_created
                        ON road_logs(created_at DESC);

                    CREATE TABLE IF NOT EXISTS civic_alerts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TEXT NOT NULL,
                        detection_id INTEGER NOT NULL,
                        latitude REAL NOT NULL,
                        longitude REAL NOT NULL,
                        severity TEXT NOT NULL,
                        recipient TEXT NOT NULL,
                        status TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        image_url TEXT NOT NULL DEFAULT '',
                        FOREIGN KEY (detection_id) REFERENCES detections(id) ON DELETE CASCADE
                    );

                    CREATE INDEX IF NOT EXISTS idx_alerts_created
                        ON civic_alerts(created_at DESC);

                    CREATE TABLE IF NOT EXISTS complaints (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        detection_id INTEGER,
                        title TEXT NOT NULL,
                        description TEXT NOT NULL,
                        priority TEXT NOT NULL DEFAULT 'HIGH',
                        status TEXT NOT NULL DEFAULT 'OPEN'
                            CHECK (status IN ('OPEN', 'REPORTED', 'RESOLVED')),
                        assigned_to TEXT NOT NULL DEFAULT 'municipal-desk',
                        resolution_note TEXT NOT NULL DEFAULT '',
                        FOREIGN KEY (detection_id) REFERENCES detections(id) ON DELETE SET NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_complaints_status
                        ON complaints(status, created_at DESC);
                    """
                )
                # Idempotent migration for existing local roadwatch.db files
                cols = {r["name"] for r in conn.execute("PRAGMA table_info(detections)").fetchall()}
                if "surface_url" not in cols:
                    conn.execute("ALTER TABLE detections ADD COLUMN surface_url TEXT;")
                conn.commit()
            finally:
                conn.close()

    def execute_in_transaction(self, fn):
        """Run a callable receiving a live sqlite3.Connection inside a serialized transaction."""
        with _DB_LOCK:
            conn = self._connect()
            try:
                result = fn(conn)
                conn.commit()
                return result
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def fetch_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with _DB_LOCK:
            conn = self._connect()
            try:
                rows = conn.execute(sql, params).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def fetch_one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with _DB_LOCK:
            conn = self._connect()
            try:
                row = conn.execute(sql, params).fetchone()
                return dict(row) if row is not None else None
            finally:
                conn.close()

    @staticmethod
    def encode_embedding(vector: list[float] | None) -> str | None:
        if vector is None or len(vector) == 0:
            return None
        return json.dumps([round(float(v), 6) for v in vector])

    @staticmethod
    def decode_embedding(raw: str | None) -> list[float] | None:
        """Strictly parse JSON embedding list (never eval)."""
        if not raw:
            return None
        try:
            parsed = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            return None
        if not isinstance(parsed, list) or len(parsed) == 0:
            return None
        try:
            return [float(x) for x in parsed]
        except (TypeError, ValueError):
            return None
