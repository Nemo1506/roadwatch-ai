"""Civic redressal alert service with 48-hour geospatial anti-spam cooldown."""

from __future__ import annotations

import smtplib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage

from app.config import Settings
from app.database import Database
from app.services.dedup import haversine_m

ALERT_SEVERITIES = {"HIGH", "CRITICAL"}


@dataclass(frozen=True)
class AlertOutcome:
    status: str  # "SENT" | "DRY_RUN" | "SUPPRESSED" | "SKIPPED" | "FAILED"
    reason: str


def _has_recent_alert(
    db: Database,
    latitude: float,
    longitude: float,
    cooldown_hours: int,
    cooldown_radius_m: float,
) -> dict | None:
    cutoff_iso = (datetime.now(timezone.utc) - timedelta(hours=cooldown_hours)).isoformat()
    rows = db.fetch_all(
        """
        SELECT id, created_at, latitude, longitude, status
        FROM civic_alerts
        WHERE created_at >= ?
          AND status IN ('SENT', 'DRY_RUN')
        ORDER BY created_at DESC
        """,
        (cutoff_iso,),
    )
    for row in rows:
        dist = haversine_m(latitude, longitude, row["latitude"], row["longitude"])
        if dist <= cooldown_radius_m:
            return {**row, "distance_m": round(dist, 2)}
    return None


def _log_alert(
    db: Database,
    *,
    detection_id: int,
    latitude: float,
    longitude: float,
    severity: str,
    recipient: str,
    status: str,
    reason: str,
    image_url: str,
) -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    db.execute_in_transaction(
        lambda conn: conn.execute(
            """
            INSERT INTO civic_alerts (
                created_at, detection_id, latitude, longitude,
                severity, recipient, status, reason, image_url
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_iso,
                detection_id,
                latitude,
                longitude,
                severity,
                recipient,
                status,
                reason,
                image_url,
            ),
        )
    )


def maybe_dispatch_civic_alert(
    db: Database,
    settings: Settings,
    *,
    detection_id: int,
    latitude: float,
    longitude: float,
    severity: str,
    was_merged: bool,
    image_url: str,
) -> AlertOutcome:
    """Evaluate cooldown + severity gate and log/send civic alert."""
    recipient = settings.civic_authority_email or f"roads-desk@{settings.civic_city.lower()}.example"

    if was_merged:
        outcome = AlertOutcome(
            status="SUPPRESSED",
            reason="Merged into an existing hazard report (duplicate report).",
        )
    elif severity not in ALERT_SEVERITIES:
        outcome = AlertOutcome(
            status="SKIPPED",
            reason=f"Severity {severity} is below alert threshold (HIGH/CRITICAL).",
        )
    else:
        recent = _has_recent_alert(
            db,
            latitude=latitude,
            longitude=longitude,
            cooldown_hours=settings.alert_cooldown_hours,
            cooldown_radius_m=settings.alert_cooldown_radius_m,
        )
        if recent is not None:
            outcome = AlertOutcome(
                status="SUPPRESSED",
                reason=(
                    f"Cooldown active ({settings.alert_cooldown_hours}h): "
                    f"alert #{recent['id']} logged {recent['distance_m']} m away."
                ),
            )
        elif not settings.enable_email_alerts:
            outcome = AlertOutcome(
                status="DRY_RUN",
                reason="Logged alert (SMTP disabled; set ENABLE_EMAIL_ALERTS=true to send email).",
            )
        elif not all([settings.smtp_host, settings.smtp_user, settings.smtp_pass, settings.civic_authority_email]):
            outcome = AlertOutcome(
                status="FAILED",
                reason="ENABLE_EMAIL_ALERTS=true but SMTP credentials or CIVIC_AUTHORITY_EMAIL missing.",
            )
        else:
            try:
                msg = EmailMessage()
                msg["From"] = settings.smtp_user
                msg["To"] = settings.civic_authority_email
                msg["Subject"] = f"[RoadWatch AI] {severity} Road Hazard Reported ({settings.civic_city})"
                msg.set_content(
                    f"Automated RoadWatch AI Hazard Alert\n\n"
                    f"Detection ID: {detection_id}\n"
                    f"Severity: {severity}\n"
                    f"Coordinates: {latitude:.6f}, {longitude:.6f}\n"
                    f"Map: https://maps.google.com/?q={latitude},{longitude}\n"
                    f"Evidence: {image_url}\n"
                )
                with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=20) as server:
                    server.starttls()
                    server.login(settings.smtp_user, settings.smtp_pass)
                    server.send_message(msg)
                outcome = AlertOutcome(
                    status="SENT",
                    reason=f"Email dispatched to {settings.civic_authority_email}.",
                )
            except Exception as exc:
                outcome = AlertOutcome(status="FAILED", reason=f"SMTP error: {exc}")

    _log_alert(
        db,
        detection_id=detection_id,
        latitude=latitude,
        longitude=longitude,
        severity=severity,
        recipient=recipient,
        status=outcome.status,
        reason=outcome.reason,
        image_url=image_url,
    )
    return outcome
