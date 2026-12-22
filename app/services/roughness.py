"""Numerically stable Z-axis accelerometer roughness index using Welford's algorithm.

Improvements over naive sum-of-squares circular buffers:
- Uses sample variance (ddof=1) when requested (fixes sample-vs-population doc mismatch).
- Avoids catastrophic cancellation on long high-frequency streams via Welford's method.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable


def welford_std(samples: Iterable[float], ddof: int = 1) -> tuple[float, int]:
    """Return (std_dev, count) computed in a single numerically stable pass."""
    count = 0
    mean = 0.0
    m2 = 0.0
    for raw in samples:
        value = float(raw)
        if not math.isfinite(value):
            continue
        count += 1
        delta = value - mean
        mean += delta / count
        delta2 = value - mean
        m2 += delta * delta2

    if count <= ddof:
        return 0.0, count
    variance = max(0.0, m2 / (count - ddof))
    return math.sqrt(variance), count


def classify_roughness(std_z: float) -> str:
    """Classify vertical acceleration roughness (m/s^2 std dev) into road quality grades."""
    if std_z >= 2.0:
        return "SEVERE"
    if std_z >= 1.1:
        return "ROUGH"
    if std_z >= 0.5:
        return "FAIR"
    return "SMOOTH"


class WelfordRingBuffer:
    """Memory-bounded rolling window for high-frequency IMU Z-axis acceleration streams."""

    def __init__(self, capacity: int = 200) -> None:
        if capacity < 2:
            raise ValueError("Ring buffer capacity must be >= 2.")
        self.capacity = capacity
        self._window: deque[float] = deque(maxlen=capacity)

    def add(self, value: float) -> None:
        v = float(value)
        if math.isfinite(v):
            self._window.append(v)

    def extend(self, values: Iterable[float]) -> None:
        for v in values:
            self.add(v)

    def __len__(self) -> int:
        return len(self._window)

    def std(self, ddof: int = 1) -> float:
        sigma, _ = welford_std(self._window, ddof=ddof)
        return sigma

    def pop_std_and_clear(self, ddof: int = 1) -> tuple[float, int]:
        sigma, count = welford_std(self._window, ddof=ddof)
        self._window.clear()
        return sigma, count
