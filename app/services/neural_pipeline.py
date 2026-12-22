"""Pluggable neural perception pipeline: RF-DETR + SegFormer semantic road masking + ResNet50.

Design notes:
- Pure-NumPy road-mask overlap gating (filter_detections_by_road_mask) runs and is unit-tested
  everywhere, including Windows PCs where Application Control blocks torch._C.
- PyTorch models (RF-DETR, SegFormer, ResNet50) are lazy-loaded only when
  ROADWATCH_VISION_BACKEND=torch on Linux / Google Colab / CUDA hosts.
- Never monkey-patches torch.load with weights_only=False.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

# Cityscapes semantic segmentation label ID for drivable road surface
CITYSCAPES_ROAD_CLASS_ID = 0
DEFAULT_SEGFORMER_MODEL = "nvidia/segformer-b0-finetuned-cityscapes-512-1024"


@dataclass(frozen=True)
class DetectionCandidate:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    label: str = "pothole"
    road_overlap_ratio: float = 1.0


def compute_road_overlap_ratio(bbox: tuple[int, int, int, int], road_mask: np.ndarray) -> float:
    """Return fraction [0.0, 1.0] of bbox pixels that fall inside the binary road_mask."""
    if road_mask.ndim != 2 or road_mask.size == 0:
        return 0.0
    h, w = road_mask.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    patch = road_mask[y1:y2, x1:x2]
    return float(np.count_nonzero(patch) / float(patch.size))


def filter_detections_by_road_mask(
    detections: list[DetectionCandidate],
    road_mask: np.ndarray,
    min_road_overlap: float = 0.55,
) -> tuple[list[DetectionCandidate], list[DetectionCandidate]]:
    """Keep detections overlapping drivable road surface; return (kept, rejected)."""
    kept: list[DetectionCandidate] = []
    rejected: list[DetectionCandidate] = []
    for det in detections:
        overlap = compute_road_overlap_ratio((det.x1, det.y1, det.x2, det.y2), road_mask)
        annotated = DetectionCandidate(
            x1=det.x1,
            y1=det.y1,
            x2=det.x2,
            y2=det.y2,
            confidence=det.confidence,
            label=det.label,
            road_overlap_ratio=round(overlap, 4),
        )
        if overlap >= min_road_overlap:
            kept.append(annotated)
        else:
            rejected.append(annotated)
    return kept, rejected


class SegFormerRoadMasker:
    """Lazy wrapper around HuggingFace SegFormer (Cityscapes road class=0)."""

    def __init__(self, model_name: str = DEFAULT_SEGFORMER_MODEL) -> None:
        self.model_name = model_name
        self._processor: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._device: str = "cpu"

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._processor = SegformerImageProcessor.from_pretrained(self.model_name)
        self._model = SegformerForSemanticSegmentation.from_pretrained(self.model_name).to(self._device)
        self._model.eval()

    def predict_road_mask(self, image_rgb: np.ndarray) -> np.ndarray:
        """Return boolean mask (H, W) where True = drivable road surface."""
        self.load()
        import cv2

        h, w = image_rgb.shape[:2]
        inputs = self._processor(images=image_rgb, return_tensors="pt").to(self._device)
        with self._torch.no_grad():
            logits = self._model(**inputs).logits
        pred = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        resized = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
        return resized == CITYSCAPES_ROAD_CLASS_ID


class RFDETRDetector:
    """Lazy wrapper around RF-DETR configured purely via env vars (no hardcoded paths)."""

    def __init__(self, weights_path: str | None = None, conf_threshold: float = 0.40) -> None:
        self.weights_path = weights_path or os.getenv("RFDETR_WEIGHTS_PATH", "")
        self.conf_threshold = conf_threshold
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        if not self.weights_path or not os.path.exists(self.weights_path):
            raise FileNotFoundError(
                "Set RFDETR_WEIGHTS_PATH to a valid RF-DETR checkpoint on a PyTorch-enabled host."
            )
        from rfdetr import RFDETRLarge

        self._model = RFDETRLarge(
            num_classes=1,
            pretrain_weights=self.weights_path,
            resolution=640,
        )

    def predict(self, image_rgb: np.ndarray) -> list[DetectionCandidate]:
        self.load()
        from PIL import Image

        hits = self._model.predict(Image.fromarray(image_rgb), threshold=self.conf_threshold)
        out: list[DetectionCandidate] = []
        for box, conf in zip(hits.xyxy, hits.confidence):
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            out.append(DetectionCandidate(x1=x1, y1=y1, x2=x2, y2=y2, confidence=float(conf)))
        return out
