"""FastAPI application entry point for RoadWatch AI."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.database import Database
from app.schemas import (
    AlertRecord,
    AnalyzeResponse,
    CandidateDefect,
    ComplaintIn,
    ComplaintPatch,
    ComplaintRecord,
    DetectionRecord,
    OverviewStats,
    TelemetryIn,
    TelemetryRecord,
    VideoAnalyzeResponse,
    VideoFrameSummary,
)
from app.services.alerts import maybe_dispatch_civic_alert
from app.services.dedup import upsert_detection_atomic
from app.services.embeddings import build_embedder
from app.services.roughness import classify_roughness, welford_std
from app.services.vision import VisionInputError, analyze_road_image

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _row_to_detection(
    row: dict[str, Any],
    *,
    was_merged: bool = False,
    match_similarity: float | None = None,
    match_distance_m: float | None = None,
) -> DetectionRecord:
    return DetectionRecord(
        id=int(row["id"]),
        created_at=str(row["created_at"]),
        last_seen=str(row["last_seen"]),
        latitude=float(row["latitude"]),
        longitude=float(row["longitude"]),
        heading=float(row["heading"]),
        severity=row["severity"],
        confidence_kind=str(row.get("confidence_kind", "heuristic")),
        candidate_count=int(row["candidate_count"]),
        largest_area_pct=float(row["largest_area_pct"]),
        total_area_pct=float(row["total_area_pct"]),
        edge_density_pct=float(row["edge_density_pct"]),
        depth_proxy_peak=float(row["depth_proxy_peak"]),
        report_count=int(row["report_count"]),
        reporter_label=str(row["reporter_label"]),
        note=str(row["note"]),
        source_filename=str(row["source_filename"]),
        resolution=str(row["resolution"]),
        engine=str(row["engine"]),
        original_url=str(row["original_url"]),
        overlay_url=str(row["overlay_url"]),
        heatmap_url=str(row["heatmap_url"]),
        surface_url=str(row["surface_url"]) if row.get("surface_url") else None,
        was_merged=was_merged,
        match_similarity=match_similarity,
        match_distance_m=match_distance_m,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    cfg.upload_dir.mkdir(parents=True, exist_ok=True)
    db = Database(cfg.db_path)
    embedder = build_embedder(cfg.vision_backend)

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Enterprise-structured autonomous road hazard detection, atomic spatial/visual "
            "deduplication, Welford Z-axis roughness indexing, and civic alert cooldown platform."
        ),
    )

    # Explicit CORS allowlist (never "*" with credentials)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    # Serve uploads from cfg.upload_dir (important for isolated test tmp dirs)
    app.mount("/uploads", StaticFiles(directory=str(cfg.upload_dir)), name="uploads")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_ui():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/healthz")
    def healthz():
        return {
            "ok": True,
            "app": cfg.app_name,
            "version": cfg.app_version,
            "vision_backend": cfg.vision_backend,
            "embedder": embedder.name,
            "embedding_dim": embedder.dim,
            "email_alerts_enabled": cfg.enable_email_alerts,
        }

    @app.get("/api/edge/ping")
    def edge_ping():
        """Lightweight connectivity probe for Flutter mobile nodes via Cloudflare Tunnel."""
        return {
            "ok": True,
            "service": cfg.app_name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "vision_backend": cfg.vision_backend,
            "dedup_radius_m": cfg.dedup_radius_m,
        }

    @app.get("/api/overview", response_model=OverviewStats)
    def overview():
        det_stats = db.fetch_one(
            """
            SELECT
                COUNT(*) AS unique_reports,
                COALESCE(SUM(report_count), 0) AS total_detections,
                COALESCE(SUM(CASE WHEN report_count > 1 THEN report_count - 1 ELSE 0 END), 0) AS merged_duplicates,
                COALESCE(SUM(CASE WHEN severity IN ('HIGH', 'CRITICAL') THEN 1 ELSE 0 END), 0) AS critical_or_high
            FROM detections
            """
        ) or {}
        tel_stats = db.fetch_one(
            """
            SELECT COUNT(*) AS telemetry_points, COALESCE(AVG(roughness), 0.0) AS avg_roughness
            FROM road_logs
            """
        ) or {}
        alert_stats = db.fetch_one(
            """
            SELECT
                COALESCE(SUM(CASE WHEN status IN ('SENT', 'DRY_RUN') THEN 1 ELSE 0 END), 0) AS alerts_sent,
                COALESCE(SUM(CASE WHEN status = 'SUPPRESSED' THEN 1 ELSE 0 END), 0) AS alerts_suppressed
            FROM civic_alerts
            """
        ) or {}
        comp_stats = db.fetch_one(
            "SELECT COUNT(*) AS open_complaints FROM complaints WHERE status != 'RESOLVED'"
        ) or {}

        engine_label = (
            f"OpenCV Heuristic + {embedder.name}"
            if cfg.vision_backend != "torch"
            else f"PyTorch Adapter ({embedder.name})"
        )

        return OverviewStats(
            total_detections=int(det_stats.get("total_detections") or 0),
            unique_reports=int(det_stats.get("unique_reports") or 0),
            merged_duplicates=int(det_stats.get("merged_duplicates") or 0),
            critical_or_high=int(det_stats.get("critical_or_high") or 0),
            telemetry_points=int(tel_stats.get("telemetry_points") or 0),
            avg_roughness=round(float(tel_stats.get("avg_roughness") or 0.0), 3),
            alerts_sent=int(alert_stats.get("alerts_sent") or 0),
            alerts_suppressed=int(alert_stats.get("alerts_suppressed") or 0),
            active_engine=engine_label,
            email_alerts_enabled=cfg.enable_email_alerts,
            dedup_radius_m=cfg.dedup_radius_m,
            dedup_heading_tol_deg=cfg.dedup_heading_tol_deg,
            dedup_similarity_threshold=cfg.dedup_similarity_threshold,
            open_complaints=int(comp_stats.get("open_complaints") or 0),
        )

    @app.post("/api/analyze", response_model=AnalyzeResponse, status_code=201)
    async def analyze_image(
        image: UploadFile = File(...),
        latitude: float = Form(18.5204, ge=-90.0, le=90.0),
        longitude: float = Form(73.8567, ge=-180.0, le=180.0),
        heading: float = Form(0.0, ge=-360.0, le=720.0),
        reporter_label: str = Form("operator", max_length=60),
        note: str = Form("", max_length=240),
    ):
        t0 = time.perf_counter()
        raw_bytes = await image.read(cfg.max_upload_bytes + 1)
        if len(raw_bytes) > cfg.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds {cfg.max_upload_bytes // (1024 * 1024)} MB upload limit.",
            )

        try:
            vision = analyze_road_image(
                raw_bytes=raw_bytes,
                filename=image.filename,
                upload_dir=cfg.upload_dir,
                backend=cfg.vision_backend,
            )
        except VisionInputError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        embedding = embedder.embed(vision.primary_crop_bgr)

        original_url = f"/uploads/{vision.original_filename}"
        overlay_url = f"/uploads/{vision.overlay_filename}"
        heatmap_url = f"/uploads/{vision.heatmap_filename}"
        surface_url = f"/uploads/{vision.surface_filename}"

        dedup = upsert_detection_atomic(
            db,
            latitude=latitude,
            longitude=longitude,
            heading=heading,
            severity=vision.severity,
            confidence_kind="heuristic" if vision.is_heuristic else "neural",
            candidate_count=vision.candidate_count,
            largest_area_pct=vision.largest_area_pct,
            total_area_pct=vision.total_area_pct,
            edge_density_pct=vision.edge_density_pct,
            depth_proxy_peak=vision.depth_proxy_peak,
            reporter_label=(reporter_label or "operator").strip()[:60],
            note=(note or "").strip()[:240],
            source_filename=vision.source_filename,
            resolution=vision.resolution,
            engine=vision.engine,
            original_url=original_url,
            overlay_url=overlay_url,
            heatmap_url=heatmap_url,
            surface_url=surface_url,
            embedding=embedding,
            radius_m=cfg.dedup_radius_m,
            heading_tol_deg=cfg.dedup_heading_tol_deg,
            min_similarity=cfg.dedup_similarity_threshold,
            max_age_days=cfg.dedup_max_age_days,
        )

        alert = maybe_dispatch_civic_alert(
            db,
            cfg,
            detection_id=int(dedup.row["id"]),
            latitude=latitude,
            longitude=longitude,
            severity=str(dedup.row["severity"]),
            was_merged=dedup.was_merged,
            image_url=overlay_url,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AnalyzeResponse(
            ok=True,
            engine=vision.engine,
            is_heuristic=vision.is_heuristic,
            latency_ms=elapsed_ms,
            detection=_row_to_detection(
                dedup.row,
                was_merged=dedup.was_merged,
                match_similarity=dedup.match_similarity,
                match_distance_m=dedup.match_distance_m,
            ),
            candidates=[CandidateDefect(**c) for c in vision.candidates],
            alert_status=alert.status,
            alert_reason=alert.reason,
        )

    @app.get("/api/detections", response_model=list[DetectionRecord])
    def list_detections(
        severity: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ):
        if severity:
            rows = db.fetch_all(
                "SELECT * FROM detections WHERE severity = ? ORDER BY last_seen DESC LIMIT ?",
                (severity.upper(), limit),
            )
        else:
            rows = db.fetch_all(
                "SELECT * FROM detections ORDER BY last_seen DESC LIMIT ?",
                (limit,),
            )
        return [_row_to_detection(r) for r in rows]

    @app.get("/api/detections/{detection_id}", response_model=DetectionRecord)
    def get_detection(detection_id: int):
        row = db.fetch_one("SELECT * FROM detections WHERE id = ?", (detection_id,))
        if row is None:
            raise HTTPException(status_code=404, detail="Detection not found.")
        return _row_to_detection(row)

    @app.delete("/api/detections/{detection_id}")
    def delete_detection(detection_id: int):
        row = db.fetch_one("SELECT * FROM detections WHERE id = ?", (detection_id,))
        if row is None:
            raise HTTPException(status_code=404, detail="Detection not found.")

        db.execute_in_transaction(
            lambda conn: conn.execute("DELETE FROM detections WHERE id = ?", (detection_id,))
        )

        # Clean up owned files safely (never traverse outside upload_dir)
        base_resolved = cfg.upload_dir.resolve()
        for url_key in ("original_url", "overlay_url", "heatmap_url", "surface_url"):
            rel = str(row.get(url_key) or "").removeprefix("/uploads/")
            if not rel:
                continue
            target = (base_resolved / rel).resolve()
            try:
                target.relative_to(base_resolved)
                if target.exists() and target.is_file():
                    target.unlink()
            except ValueError:
                pass

        return {"ok": True, "deleted_id": detection_id}

    @app.post("/api/telemetry", response_model=TelemetryRecord, status_code=201)
    def ingest_telemetry(payload: TelemetryIn):
        if payload.z_samples is not None and len(payload.z_samples) >= 2:
            roughness, sample_count = welford_std(payload.z_samples, ddof=1)
        elif payload.roughness_override is not None:
            roughness = float(payload.roughness_override)
            sample_count = len(payload.z_samples) if payload.z_samples else 0
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide either z_samples (>= 2 readings) or roughness_override.",
            )

        roughness = round(roughness, 4)
        grade = classify_roughness(roughness)
        now_iso = datetime.now(timezone.utc).isoformat()

        def _insert(conn):
            cur = conn.execute(
                """
                INSERT INTO road_logs (
                    created_at, session_id, latitude, longitude,
                    roughness, sample_count, roughness_grade, speed_kmh, device_label
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    payload.session_id.strip(),
                    payload.latitude,
                    payload.longitude,
                    roughness,
                    sample_count,
                    grade,
                    payload.speed_kmh,
                    payload.device_label.strip(),
                ),
            )
            return conn.execute(
                "SELECT * FROM road_logs WHERE id = ?", (int(cur.lastrowid),)
            ).fetchone()

        row = db.execute_in_transaction(_insert)
        return TelemetryRecord(**dict(row))

    @app.get("/api/telemetry", response_model=list[TelemetryRecord])
    def list_telemetry(
        session_id: str | None = Query(default=None),
        limit: int = Query(default=150, ge=1, le=1000),
    ):
        if session_id:
            rows = db.fetch_all(
                "SELECT * FROM road_logs WHERE session_id = ? ORDER BY created_at DESC LIMIT ?",
                (session_id, limit),
            )
        else:
            rows = db.fetch_all(
                "SELECT * FROM road_logs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
        return [TelemetryRecord(**r) for r in rows]

    @app.post("/api/telemetry/simulate")
    def simulate_patrol_telemetry():
        """Seed a synthetic Pune corridor IMU patrol for roughness heatmap preview."""
        import math
        import random

        rng = random.Random(42)
        session_id = f"demo-{datetime.now(timezone.utc).strftime('%H%M%S')}"
        start_lat, start_lon = 18.5204, 73.8567
        points = []
        for idx in range(18):
            lat = start_lat + idx * 0.00045
            lon = start_lon + math.sin(idx / 3.0) * 0.00035
            # Inject realistic smooth -> rough -> severe -> smooth segments
            if 5 <= idx <= 7:
                amp = 2.4
            elif 11 <= idx <= 13:
                amp = 1.5
            elif idx in (3, 9, 15):
                amp = 0.8
            else:
                amp = 0.25
            samples = [rng.gauss(0.0, amp) for _ in range(120)]
            sigma, count = welford_std(samples, ddof=1)
            sigma = round(sigma, 4)
            grade = classify_roughness(sigma)
            now_iso = datetime.now(timezone.utc).isoformat()
            points.append(
                (now_iso, session_id, lat, lon, sigma, count, grade, round(24.0 + rng.uniform(-5, 10), 1), "simulated-imu")
            )

        def _bulk(conn):
            conn.executemany(
                """
                INSERT INTO road_logs (
                    created_at, session_id, latitude, longitude,
                    roughness, sample_count, roughness_grade, speed_kmh, device_label
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                points,
            )

        db.execute_in_transaction(_bulk)
        return {"ok": True, "session_id": session_id, "points_inserted": len(points)}

    @app.post("/api/analyze/video", response_model=VideoAnalyzeResponse, status_code=201)
    async def analyze_video(
        video: UploadFile = File(...),
        start_lat: float = Form(18.5204, ge=-90.0, le=90.0),
        start_lon: float = Form(73.8567, ge=-180.0, le=180.0),
        end_lat: float = Form(18.52045, ge=-90.0, le=90.0),
        end_lon: float = Form(73.85672, ge=-180.0, le=180.0),
        heading: float = Form(90.0, ge=-360.0, le=720.0),
        max_frames: int = Form(6, ge=1, le=12),
        reporter_label: str = Form("patrol-video", max_length=60),
    ):
        """Sample keyframes from a patrol clip, analyze each, and deduplicate across frames."""
        import tempfile
        import cv2

        allowed_ext = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
        ext = Path(video.filename or "").suffix.lower()
        if ext not in allowed_ext:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported video type '{ext or 'unknown'}'. Use MP4, AVI, MOV, MKV, or WEBM.",
            )

        raw = await video.read(cfg.max_video_bytes + 1)
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
        if len(raw) > cfg.max_video_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Video exceeds {cfg.max_video_bytes // (1024 * 1024)} MB upload limit.",
            )

        t0 = time.perf_counter()
        tmp_path: Path | None = None
        frames_out: list[VideoFrameSummary] = []
        new_count = 0
        merged_count = 0
        total_frames = 0

        try:
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
                tf.write(raw)
                tmp_path = Path(tf.name)

            cap = cv2.VideoCapture(str(tmp_path))
            if not cap.isOpened():
                raise HTTPException(status_code=400, detail="Could not decode video stream.")

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total_frames <= 0:
                # Fallback sequential read for containers lacking frame metadata
                collected = []
                while len(collected) < max_frames:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    collected.append((len(collected), frame))
                total_frames = len(collected)
                sampled = collected
            else:
                sample_count = min(max_frames, total_frames)
                if sample_count == 1:
                    indices = [0]
                else:
                    indices = [
                        int(round(i * (total_frames - 1) / float(sample_count - 1)))
                        for i in range(sample_count)
                    ]
                sampled = []
                for idx in sorted(set(indices)):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        sampled.append((idx, frame))
            cap.release()

            if not sampled:
                raise HTTPException(status_code=400, detail="No readable frames found in video.")

            denom = max(1, len(sampled) - 1)
            for pos, (frame_idx, frame_bgr) in enumerate(sampled):
                frac = pos / float(denom) if len(sampled) > 1 else 0.0
                lat = round(start_lat + (end_lat - start_lat) * frac, 6)
                lon = round(start_lon + (end_lon - start_lon) * frac, 6)
                ok_enc, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if not ok_enc:
                    continue
                frame_name = f"{Path(video.filename or 'clip').stem}_f{frame_idx}.jpg"
                vision = analyze_road_image(
                    raw_bytes=buf.tobytes(),
                    filename=frame_name,
                    upload_dir=cfg.upload_dir,
                    backend=cfg.vision_backend,
                )
                emb = embedder.embed(vision.primary_crop_bgr)
                orig_url = f"/uploads/{vision.original_filename}"
                over_url = f"/uploads/{vision.overlay_filename}"
                heat_url = f"/uploads/{vision.heatmap_filename}"
                surf_url = f"/uploads/{vision.surface_filename}"
                dedup = upsert_detection_atomic(
                    db,
                    latitude=lat,
                    longitude=lon,
                    heading=heading,
                    severity=vision.severity,
                    confidence_kind="heuristic" if vision.is_heuristic else "neural",
                    candidate_count=vision.candidate_count,
                    largest_area_pct=vision.largest_area_pct,
                    total_area_pct=vision.total_area_pct,
                    edge_density_pct=vision.edge_density_pct,
                    depth_proxy_peak=vision.depth_proxy_peak,
                    reporter_label=reporter_label.strip()[:60] or "patrol-video",
                    note=f"Video keyframe #{frame_idx}",
                    source_filename=vision.source_filename,
                    resolution=vision.resolution,
                    engine=vision.engine,
                    original_url=orig_url,
                    overlay_url=over_url,
                    heatmap_url=heat_url,
                    surface_url=surf_url,
                    embedding=emb,
                    radius_m=cfg.dedup_radius_m,
                    heading_tol_deg=cfg.dedup_heading_tol_deg,
                    min_similarity=cfg.dedup_similarity_threshold,
                    max_age_days=cfg.dedup_max_age_days,
                )
                maybe_dispatch_civic_alert(
                    db,
                    cfg,
                    detection_id=int(dedup.row["id"]),
                    latitude=lat,
                    longitude=lon,
                    severity=str(dedup.row["severity"]),
                    was_merged=dedup.was_merged,
                    image_url=over_url,
                )
                if dedup.was_merged:
                    merged_count += 1
                else:
                    new_count += 1
                frames_out.append(
                    VideoFrameSummary(
                        frame_index=frame_idx,
                        detection_id=int(dedup.row["id"]),
                        severity=dedup.row["severity"],
                        candidate_count=vision.candidate_count,
                        was_merged=dedup.was_merged,
                        latitude=lat,
                        longitude=lon,
                        overlay_url=over_url,
                        surface_url=surf_url,
                    )
                )
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        return VideoAnalyzeResponse(
            ok=True,
            filename=Path(video.filename or "clip").name,
            total_frames=total_frames,
            keyframes_analyzed=len(frames_out),
            new_hazards=new_count,
            merged_duplicates=merged_count,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            frames=frames_out,
        )

    @app.get("/api/complaints", response_model=list[ComplaintRecord])
    def list_complaints(
        status: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ):
        if status:
            rows = db.fetch_all(
                "SELECT * FROM complaints WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                (status.upper(), limit),
            )
        else:
            rows = db.fetch_all(
                "SELECT * FROM complaints ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
        return [ComplaintRecord(**r) for r in rows]

    @app.post("/api/complaints", response_model=ComplaintRecord, status_code=201)
    def create_complaint(payload: ComplaintIn):
        if payload.detection_id is not None:
            exists = db.fetch_one("SELECT id FROM detections WHERE id = ?", (payload.detection_id,))
            if exists is None:
                raise HTTPException(status_code=404, detail="Linked detection_id not found.")
        now_iso = datetime.now(timezone.utc).isoformat()

        def _ins(conn):
            cur = conn.execute(
                """
                INSERT INTO complaints (
                    created_at, updated_at, detection_id, title, description,
                    priority, status, assigned_to, resolution_note
                ) VALUES (?, ?, ?, ?, ?, ?, 'OPEN', ?, '')
                """,
                (
                    now_iso,
                    now_iso,
                    payload.detection_id,
                    payload.title.strip(),
                    payload.description.strip(),
                    payload.priority,
                    payload.assigned_to.strip() or "municipal-desk",
                ),
            )
            return conn.execute("SELECT * FROM complaints WHERE id = ?", (int(cur.lastrowid),)).fetchone()

        return ComplaintRecord(**dict(db.execute_in_transaction(_ins)))

    @app.patch("/api/complaints/{complaint_id}", response_model=ComplaintRecord)
    def update_complaint(complaint_id: int, patch: ComplaintPatch):
        existing = db.fetch_one("SELECT * FROM complaints WHERE id = ?", (complaint_id,))
        if existing is None:
            raise HTTPException(status_code=404, detail="Complaint not found.")

        now_iso = datetime.now(timezone.utc).isoformat()
        new_status = patch.status or existing["status"]
        new_priority = patch.priority or existing["priority"]
        new_assigned = (patch.assigned_to.strip() if patch.assigned_to is not None else existing["assigned_to"]) or "municipal-desk"
        new_note = patch.resolution_note.strip() if patch.resolution_note is not None else existing["resolution_note"]

        def _upd(conn):
            conn.execute(
                """
                UPDATE complaints
                SET updated_at = ?, status = ?, priority = ?, assigned_to = ?, resolution_note = ?
                WHERE id = ?
                """,
                (now_iso, new_status, new_priority, new_assigned, new_note, complaint_id),
            )
            return conn.execute("SELECT * FROM complaints WHERE id = ?", (complaint_id,)).fetchone()

        return ComplaintRecord(**dict(db.execute_in_transaction(_upd)))

    @app.delete("/api/complaints/{complaint_id}")
    def delete_complaint(complaint_id: int):
        existing = db.fetch_one("SELECT id FROM complaints WHERE id = ?", (complaint_id,))
        if existing is None:
            raise HTTPException(status_code=404, detail="Complaint not found.")
        db.execute_in_transaction(
            lambda conn: conn.execute("DELETE FROM complaints WHERE id = ?", (complaint_id,))
        )
        return {"ok": True, "deleted_id": complaint_id}

    @app.get("/api/alerts", response_model=list[AlertRecord])
    def list_alerts(limit: int = Query(default=100, ge=1, le=500)):
        rows = db.fetch_all(
            "SELECT * FROM civic_alerts ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        return [AlertRecord(**r) for r in rows]

    @app.exception_handler(Exception)
    async def fallback_error(_request, exc: Exception):
        return JSONResponse(status_code=500, content={"ok": False, "detail": str(exc)})

    return app


app = create_app()
