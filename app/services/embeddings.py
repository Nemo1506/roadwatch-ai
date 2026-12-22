"""L2-normalized visual embeddings for deduplication (zero eval, pluggable ResNet50).

- Default local backend ('descriptor'): deterministic 96-D multi-scale color/texture/edge
  histogram + spatial grid vector computed purely in OpenCV + NumPy. Fast, safe, and runs
  even on machines where Windows Application Control blocks torch._C.
- Optional Linux/Colab backend ('resnet50'): lazy-loads torchvision ResNet50 (2048-D) when
  ROADWATCH_VISION_BACKEND=torch.
"""

from __future__ import annotations

import cv2
import numpy as np


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def cosine_similarity(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    if va.shape != vb.shape or va.size == 0:
        return 0.0
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))


class DescriptorEmbedder:
    """Deterministic 96-D visual descriptor (HSV histograms + gradient orientation + 4x4 grid)."""

    dim = 96
    name = "opencv-descriptor-96d"

    def embed(self, image_bgr: np.ndarray) -> list[float]:
        if image_bgr is None or image_bgr.size == 0:
            return [0.0] * self.dim

        resized = cv2.resize(image_bgr, (128, 128), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        # 1. Color distribution (H: 16, S: 12, V: 16 = 44 dims)
        h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [12], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()
        color_feat = np.concatenate([
            h_hist / (h_hist.sum() + 1e-6),
            s_hist / (s_hist.sum() + 1e-6),
            v_hist / (v_hist.sum() + 1e-6),
        ])

        # 2. Gradient orientation histogram (20 dims)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        ang_hist, _ = np.histogram(ang, bins=20, range=(0.0, 360.0), weights=mag)
        ang_feat = ang_hist / (ang_hist.sum() + 1e-6)

        # 3. Spatial 4x4 mean & std intensity grid (32 dims)
        grid_feats: list[float] = []
        cell = 32
        for r in range(4):
            for c in range(4):
                patch = gray[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
                grid_feats.append(float(np.mean(patch)) / 255.0)
                grid_feats.append(float(np.std(patch)) / 128.0)

        full = np.concatenate([
            color_feat.astype(np.float32) * 1.15,
            ang_feat.astype(np.float32) * 1.0,
            np.asarray(grid_feats, dtype=np.float32) * 0.85,
        ])
        return l2_normalize(full).tolist()


class ResNet50Embedder:
    """Optional PyTorch ResNet50 embedder (2048-D) for Linux / Google Colab GPU hosts."""

    dim = 2048
    name = "resnet50-2048d"

    def __init__(self) -> None:
        import torch
        import torch.nn as nn
        from torchvision import models, transforms

        self._torch = torch
        weights = models.ResNet50_Weights.DEFAULT
        backbone = models.resnet50(weights=weights)
        self._model = nn.Sequential(*list(backbone.children())[:-1]).eval()
        self._preprocess = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def embed(self, image_bgr: np.ndarray) -> list[float]:
        from PIL import Image

        rgb = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        tensor = self._preprocess(rgb).unsqueeze(0)
        with self._torch.no_grad():
            raw = self._model(tensor).squeeze().cpu().numpy().astype(np.float32)
        return l2_normalize(raw).tolist()


def build_embedder(backend: str = "opencv"):
    if backend == "torch":
        try:
            return ResNet50Embedder()
        except Exception:
            # Clean fallback when PyTorch/torchvision cannot load (e.g. Windows WDAC)
            return DescriptorEmbedder()
    return DescriptorEmbedder()
