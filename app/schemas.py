"""Strict Pydantic v2 schemas for RoadWatch AI."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

SeverityLevel = Literal["LOW", "MODERATE", "HIGH", "CRITICAL"]


class CandidateDefect(BaseModel):
    bbox: list[int] = Field(description="[x, y, w, h] in working image coordinates")
    area_pct: float
    solidity: float
    darkness_score: float
    depth_proxy_score: float


class DetectionRecord(BaseModel):
    id: int
    created_at: str
    last_seen: str
    latitude: float
    longitude: float
    heading: float
    severity: SeverityLevel
    confidence_kind: str = "heuristic"
    candidate_count: int
    largest_area_pct: float
    total_area_pct: float
    edge_density_pct: float
    depth_proxy_peak: float
    report_count: int
    reporter_label: str
    note: str
    source_filename: str
    resolution: str
    engine: str
    original_url: str
    overlay_url: str
    heatmap_url: str
    surface_url: str | None = None
    was_merged: bool = False
    match_similarity: float | None = None
    match_distance_m: float | None = None


class AnalyzeResponse(BaseModel):
    ok: bool = True
    engine: str
    is_heuristic: bool
    latency_ms: float
    detection: DetectionRecord
    candidates: list[CandidateDefect]
    alert_status: str
    alert_reason: str


class TelemetryIn(BaseModel):
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    session_id: str = Field(default="default-session", min_length=1, max_length=80)
    z_samples: list[float] | None = Field(
        default=None,
        description="Optional raw vertical linear acceleration samples (m/s^2) to compute via Welford.",
    )
    roughness_override: float | None = Field(
        default=None,
        ge=0.0,
        le=50.0,
        description="Optional precomputed Z-axis standard deviation from mobile edge node.",
    )
    speed_kmh: float = Field(default=0.0, ge=0.0, le=300.0)
    device_label: str = Field(default="web-sensor", max_length=60)

    @field_validator("z_samples")
    @classmethod
    def check_samples_limit(cls, val: list[float] | None) -> list[float] | None:
        if val is not None and len(val) > 5000:
            raise ValueError("z_samples supports at most 5000 values per request.")
        return val


class TelemetryRecord(BaseModel):
    id: int
    created_at: str
    session_id: str
    latitude: float
    longitude: float
    roughness: float
    sample_count: int
    roughness_grade: str
    speed_kmh: float
    device_label: str


class AlertRecord(BaseModel):
    id: int
    created_at: str
    detection_id: int
    latitude: float
    longitude: float
    severity: str
    recipient: str
    status: str
    reason: str
    image_url: str


class OverviewStats(BaseModel):
    total_detections: int
    unique_reports: int
    merged_duplicates: int
    critical_or_high: int
    telemetry_points: int
    avg_roughness: float
    alerts_sent: int
    alerts_suppressed: int
    active_engine: str
    email_alerts_enabled: bool
    dedup_radius_m: float
    dedup_heading_tol_deg: float
    dedup_similarity_threshold: float
    open_complaints: int = 0


ComplaintStatus = Literal["OPEN", "REPORTED", "RESOLVED"]
ComplaintPriority = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


class ComplaintIn(BaseModel):
    title: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=3, max_length=600)
    priority: ComplaintPriority = "HIGH"
    detection_id: int | None = None
    assigned_to: str = Field(default="municipal-desk", max_length=80)


class ComplaintPatch(BaseModel):
    status: ComplaintStatus | None = None
    priority: ComplaintPriority | None = None
    assigned_to: str | None = Field(default=None, max_length=80)
    resolution_note: str | None = Field(default=None, max_length=400)


class ComplaintRecord(BaseModel):
    id: int
    created_at: str
    updated_at: str
    detection_id: int | None
    title: str
    description: str
    priority: ComplaintPriority
    status: ComplaintStatus
    assigned_to: str
    resolution_note: str


class VideoFrameSummary(BaseModel):
    frame_index: int
    detection_id: int
    severity: SeverityLevel
    candidate_count: int
    was_merged: bool
    latitude: float
    longitude: float
    overlay_url: str
    surface_url: str | None = None


class VideoAnalyzeResponse(BaseModel):
    ok: bool = True
    filename: str
    total_frames: int
    keyframes_analyzed: int
    new_hazards: int
    merged_duplicates: int
    latency_ms: float
    frames: list[VideoFrameSummary]
