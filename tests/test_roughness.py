"""Unit tests for Welford's online Z-axis roughness index."""

from __future__ import annotations

import unittest
import numpy as np

from app.services.roughness import WelfordRingBuffer, classify_roughness, welford_std


class TestRoughness(unittest.TestCase):
    def test_welford_matches_numpy_sample_std(self) -> None:
        samples = [0.2, -0.4, 1.9, -2.5, 3.1, -1.2, 0.7, 0.0, -0.9, 1.4]
        sigma, count = welford_std(samples, ddof=1)
        expected = float(np.std(np.array(samples), ddof=1))
        self.assertEqual(count, len(samples))
        self.assertAlmostEqual(sigma, expected, places=10)

    def test_welford_numerical_stability_large_offset(self) -> None:
        # Naive E[x^2] - E[x]^2 loses precision here; Welford stays exact
        base = 1e9
        samples = [base + 1.0, base + 2.0, base + 3.0, base + 4.0]
        sigma, _ = welford_std(samples, ddof=1)
        expected = float(np.std([1.0, 2.0, 3.0, 4.0], ddof=1))
        self.assertAlmostEqual(sigma, expected, places=6)

    def test_ring_buffer_capacity_and_clear(self) -> None:
        rb = WelfordRingBuffer(capacity=4)
        rb.extend([100.0, 100.0, 0.0, 1.0, 2.0, 3.0])
        self.assertEqual(len(rb), 4)
        sigma, count = rb.pop_std_and_clear(ddof=1)
        self.assertEqual(count, 4)
        self.assertAlmostEqual(sigma, float(np.std([0.0, 1.0, 2.0, 3.0], ddof=1)), places=10)
        self.assertEqual(len(rb), 0)

    def test_roughness_grades(self) -> None:
        self.assertEqual(classify_roughness(0.2), "SMOOTH")
        self.assertEqual(classify_roughness(0.75), "FAIR")
        self.assertEqual(classify_roughness(1.5), "ROUGH")
        self.assertEqual(classify_roughness(2.3), "SEVERE")


if __name__ == "__main__":
    unittest.main()
