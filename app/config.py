"""Environment-driven configuration for RoadWatch AI (zero hardcoded secrets or paths)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv_if_present(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_dotenv_if_present(BASE_DIR / ".env")


def _csv_env(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    app_name: str = "RoadWatch AI"
    app_version: str = "1.0.0"
    host: str = field(default_factory=lambda: os.getenv("ROADWATCH_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("ROADWATCH_PORT", "8000")))

    # Storage paths
    db_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("ROADWATCH_DB_PATH", str(BASE_DIR / "data" / "roadwatch.db"))
        )
    )
    upload_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("ROADWATCH_UPLOAD_DIR", str(BASE_DIR / "app" / "static" / "uploads"))
        )
    )
    max_upload_bytes: int = field(
        default_factory=lambda: int(os.getenv("ROADWATCH_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    )
    max_video_bytes: int = field(
        default_factory=lambda: int(os.getenv("ROADWATCH_MAX_VIDEO_BYTES", str(25 * 1024 * 1024)))
    )

    # CORS allowlist (never "*" with credentials)
    allowed_origins: list[str] = field(
        default_factory=lambda: _csv_env(
            "ROADWATCH_ALLOWED_ORIGINS",
            [
                "http://127.0.0.1:8000",
                "http://localhost:8000",
            ],
        )
    )

    # Deduplication thresholds
    dedup_radius_m: float = field(
        default_factory=lambda: float(os.getenv("ROADWATCH_DEDUP_RADIUS_M", "8.0"))
    )
    dedup_heading_tol_deg: float = field(
        default_factory=lambda: float(os.getenv("ROADWATCH_HEADING_TOL_DEG", "45.0"))
    )
    dedup_similarity_threshold: float = field(
        default_factory=lambda: float(os.getenv("ROADWATCH_SIM_THRESHOLD", "0.85"))
    )
    dedup_max_age_days: int = field(
        default_factory=lambda: int(os.getenv("ROADWATCH_DEDUP_MAX_AGE_DAYS", "90"))
    )

    # Inference mode: "opencv" (local safe default) or "torch" (Linux/Colab GPU)
    vision_backend: str = field(
        default_factory=lambda: os.getenv("ROADWATCH_VISION_BACKEND", "opencv").lower()
    )

    # Civic alert & SMTP anti-spam cooldown
    enable_email_alerts: bool = field(
        default_factory=lambda: os.getenv("ENABLE_EMAIL_ALERTS", "false").lower() == "true"
    )
    alert_cooldown_hours: int = field(
        default_factory=lambda: int(os.getenv("ALERT_COOLDOWN_HOURS", "48"))
    )
    alert_cooldown_radius_m: float = field(
        default_factory=lambda: float(os.getenv("ALERT_COOLDOWN_RADIUS_M", "15.0"))
    )
    smtp_host: str = field(default_factory=lambda: os.getenv("SMTP_HOST", ""))
    smtp_port: int = field(default_factory=lambda: int(os.getenv("SMTP_PORT", "587")))
    smtp_user: str = field(default_factory=lambda: os.getenv("SMTP_USER", ""))
    smtp_pass: str = field(default_factory=lambda: os.getenv("SMTP_PASS", ""))
    civic_authority_email: str = field(
        default_factory=lambda: os.getenv("CIVIC_AUTHORITY_EMAIL", "")
    )
    civic_city: str = field(default_factory=lambda: os.getenv("CIVIC_CITY", "Pune"))


def get_settings() -> Settings:
    return Settings()
