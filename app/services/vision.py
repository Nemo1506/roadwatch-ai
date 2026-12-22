"""Road hazard image analysis service with pluggable detector backends.

- Default local backend ('opencv'): classical OpenCV + NumPy contour/edge/depression
  analysis producing bounding boxes, crack/edge density, annotated overlay, and an
  INFERNO relative contrast / depression-proxy heatmap (clearly labeled heuristic).
- Optional Linux/Colab backend ('torch'): lazy adapter slot for RF-DETR + SegFormer
  + Depth Anything V2 (see notebooks/colab_neural_pipeline.md).
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.services.geometry_3d import export_surface_grid

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_WORKING_EDGE = 1280
MAX_CANDIDATES = 15


class VisionInputError(ValueError):
    """Raised on unsupported, unreadable, or malformed image uploads."""


@dataclass
class VisionResult:
    engine: str
    is_heuristic: bool
    source_filename: str
    resolution: str
    candidate_count: int
    largest_area_pct: float
    total_area_pct: float
    edge_density_pct: float
    depth_proxy_peak: float
    severity: str
    candidates: list[dict[str, Any]]
    original_filename: str
    overlay_filename: str
    heatmap_filename: str
    surface_filename: str
    primary_crop_bgr: np.ndarray


def sanitize_filename(raw_name: str | None) -> str:
    base = Path(raw_name or "upload.jpg").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned[:80] if cleaned else "upload.jpg"


def _resize_max_edge(img_bgr: np.ndarray, max_edge: int = MAX_WORKING_EDGE) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_edge:
        return img_bgr
    scale = max_edge / float(longest)
    return cv2.resize(
        img_bgr,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def _classify_severity(
    candidate_count: int,
    largest_area_pct: float,
    total_area_pct: float,
    edge_density_pct: float,
) -> str:
    if (
        largest_area_pct >= 8.0
        or total_area_pct >= 14.0
        or (candidate_count >= 5 and edge_density_pct >= 12.0)
    ):
        return "CRITICAL"
    if largest_area_pct >= 3.0 or total_area_pct >= 6.0 or candidate_count >= 3:
        return "HIGH"
    if candidate_count >= 1 or edge_density_pct >= 9.0:
        return "MODERATE"
    return "LOW"


def _severity_bgr(severity: str) -> tuple[int, int, int]:
    return {
        "CRITICAL": (56, 56, 224),
        "HIGH": (24, 108, 240),
        "MODERATE": (0, 174, 245),
        "LOW": (88, 176, 48),
    }.get(severity, (180, 140, 0))


def _draw_banner(img_bgr: np.ndarray, text: str) -> np.ndarray:
    out = img_bgr.copy()
    h, w = out.shape[:2]
    bar_h = max(28, min(42, int(h * 0.055)))
    layer = out.copy()
    cv2.rectangle(layer, (0, 0), (w, bar_h), (18, 28, 38), thickness=-1)
    cv2.addWeighted(layer, 0.78, out, 0.22, 0, out)
    scale = max(0.42, min(0.66, w / 1500.0))
    cv2.putText(
        out,
        text,
        (12, int(bar_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (238, 246, 255),
        1,
        cv2.LINE_AA,
    )
    return out


def decode_image_bytes(raw_bytes: bytes, filename: str | None) -> tuple[np.ndarray, str]:
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise VisionInputError(
            f"Unsupported file type '{ext or 'unknown'}'. Use JPG, JPEG, PNG, or WEBP."
        )
    if not raw_bytes:
        raise VisionInputError("Uploaded file is empty.")

    import io

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            rgb = np.array(img.convert("RGB"))
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise VisionInputError("File is not a valid readable image.") from exc

    if rgb.ndim != 3 or rgb.shape[0] < 16 or rgb.shape[1] < 16:
        raise VisionInputError("Image must be at least 16x16 pixels.")

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr, sanitize_filename(filename)


def analyze_road_image(
    raw_bytes: bytes,
    filename: str | None,
    upload_dir: Path,
    backend: str = "opencv",
) -> VisionResult:
    """Analyze a road image, write artifacts to upload_dir, and return metrics + primary crop."""
    full_bgr, safe_name = decode_image_bytes(raw_bytes, filename)
    orig_h, orig_w = full_bgr.shape[:2]
    work_bgr = _resize_max_edge(full_bgr)
    work_h, work_w = work_bgr.shape[:2]
    total_px = float(work_h * work_w)

    # Contrast enhancement & denoise
    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

    # Edge / crack density (%)
    edges = cv2.Canny(blurred, threshold1=60, threshold2=160)
    edge_density_pct = round((float(np.count_nonzero(edges)) / total_px) * 100.0, 2)

    # Relative depression proxy map (0..1, higher = darker local cavity + edge density)
    inv_norm = cv2.normalize(255 - blurred, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    edge_boost = cv2.GaussianBlur(edges, (7, 7), 0)
    proxy_u8 = cv2.addWeighted(inv_norm, 0.78, edge_boost, 0.22, 0)
    proxy_f = proxy_u8.astype(np.float32) / 255.0

    # Adaptive thresholding + morphology for dark cavity candidates
    adaptive = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=51,
        C=14,
    )
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.morphologyEx(adaptive, cv2.MORPH_OPEN, open_k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = total_px * 0.0015
    max_area = total_px * 0.35
    candidates: list[dict[str, Any]] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w == 0 or h == 0:
            continue
        aspect = w / float(h)
        if aspect < 0.2 or aspect > 5.0:
            continue
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = (area / hull_area) if hull_area > 0 else 0.0
        if solidity < 0.35:
            continue

        area_pct = (area / total_px) * 100.0
        darkness = float(255.0 - np.mean(gray[y : y + h, x : x + w])) / 255.0
        depth_proxy = float(np.percentile(proxy_f[y : y + h, x : x + w], 90))
        candidates.append(
            {
                "bbox": [int(x), int(y), int(w), int(h)],
                "area_pct": round(area_pct, 2),
                "solidity": round(solidity, 2),
                "darkness_score": round(darkness, 3),
                "depth_proxy_score": round(depth_proxy, 3),
            }
        )

    candidates.sort(key=lambda c: c["area_pct"], reverse=True)
    candidates = candidates[:MAX_CANDIDATES]

    candidate_count = len(candidates)
    largest_area_pct = round(candidates[0]["area_pct"], 2) if candidates else 0.0
    total_area_pct = round(sum(c["area_pct"] for c in candidates), 2)
    depth_proxy_peak = (
        round(max(c["depth_proxy_score"] for c in candidates), 3) if candidates else 0.0
    )

    severity = _classify_severity(
        candidate_count=candidate_count,
        largest_area_pct=largest_area_pct,
        total_area_pct=total_area_pct,
        edge_density_pct=edge_density_pct,
    )

    # Primary crop for visual deduplication embedding (largest candidate, or full frame)
    if candidates:
        x, y, w, h = candidates[0]["bbox"]
        pad_x = max(6, int(w * 0.12))
        pad_y = max(6, int(h * 0.12))
        x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
        x2, y2 = min(work_w, x + w + pad_x), min(work_h, y + h + pad_y)
        primary_crop = work_bgr[y1:y2, x1:x2]
    else:
        primary_crop = work_bgr

    # Annotated overlay
    overlay = work_bgr.copy()
    box_color = _severity_bgr(severity)
    for idx, cand in enumerate(candidates, start=1):
        x, y, w, h = cand["bbox"]
        cv2.rectangle(overlay, (x, y), (x + w, y + h), box_color, 2)
        tag = f"#{idx} {cand['area_pct']:.1f}%"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        top = max(0, y - th - 8)
        cv2.rectangle(overlay, (x, top), (x + tw + 8, top + th + 8), box_color, -1)
        cv2.putText(
            overlay,
            tag,
            (x + 4, top + th + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    engine_label = (
        "OpenCV Heuristic Engine (RF-DETR adapter ready for Linux/Colab)"
        if backend != "torch"
        else "OpenCV Fallback (torch backend requested — see Colab guide)"
    )
    overlay = _draw_banner(
        overlay,
        f"RoadWatch Heuristic Preview | {candidate_count} candidate(s) | {severity}",
    )

    heatmap = cv2.applyColorMap(proxy_u8, cv2.COLORMAP_INFERNO)
    heatmap = _draw_banner(
        heatmap,
        "Relative Contrast / Depression Proxy (Not Metric Depth)",
    )

    upload_dir.mkdir(parents=True, exist_ok=True)
    record_uid = uuid.uuid4().hex[:12]
    orig_file = f"{record_uid}_original.jpg"
    over_file = f"{record_uid}_overlay.jpg"
    heat_file = f"{record_uid}_heatmap.jpg"
    surf_file = f"{record_uid}_surface.json"

    cv2.imwrite(str(upload_dir / orig_file), work_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(upload_dir / over_file), overlay, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(upload_dir / heat_file), heatmap, [cv2.IMWRITE_JPEG_QUALITY, 90])
    export_surface_grid(proxy_u8, upload_dir / surf_file, grid_size=44)

    return VisionResult(
        engine=engine_label,
        is_heuristic=True,
        source_filename=safe_name,
        resolution=f"{orig_w} x {orig_h}",
        candidate_count=candidate_count,
        largest_area_pct=largest_area_pct,
        total_area_pct=total_area_pct,
        edge_density_pct=edge_density_pct,
        depth_proxy_peak=depth_proxy_peak,
        severity=severity,
        candidates=candidates,
        original_filename=orig_file,
        overlay_filename=over_file,
        heatmap_filename=heat_file,
        surface_filename=surf_file,
        primary_crop_bgr=primary_crop,
    )
