"""Unit tests for E2E image comparison metrics (SSIM, PSNR, CIELAB Delta-E 2000, health)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from tools.e2e.metrics import compare_frames, compute_ssim, delta_e_2000, frame_health


class TestE2EMetrics(unittest.TestCase):
    def test_identical_images_perfect_metrics(self) -> None:
        rng = np.random.default_rng(7)
        arr = rng.integers(20, 235, size=(64, 64, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.png"
            p2 = Path(tmp) / "b.png"
            diff = Path(tmp) / "diff.png"
            Image.fromarray(arr).save(p1)
            Image.fromarray(arr).save(p2)
            rep = compare_frames(p1, p2, diff_out_path=diff)
            self.assertTrue(rep["byte_identical"])
            self.assertGreaterEqual(rep["ssim"], 0.9999)
            self.assertEqual(rep["mae_255"], 0.0)
            self.assertEqual(rep["delta_e_mean"], 0.0)
            self.assertTrue(diff.is_file())

    def test_color_shift_detected_by_delta_e_and_bias(self) -> None:
        a = np.full((32, 32, 3), [120, 140, 160], dtype=np.uint8)
        b = np.full((32, 32, 3), [140, 140, 130], dtype=np.uint8)
        de = delta_e_2000(a / 255.0, b / 255.0)
        self.assertGreater(float(de.mean()), 5.0)
        self.assertLess(compute_ssim(a, b), 1.0)

    def test_frame_health_flags_flat_and_magenta(self) -> None:
        flat = np.zeros((32, 32, 3), dtype=np.uint8)
        h_flat = frame_health(flat)
        self.assertTrue(h_flat["is_flat"])
        self.assertEqual(h_flat["black_ratio"], 1.0)

        mag = np.full((32, 32, 3), [255, 0, 255], dtype=np.uint8)
        h_mag = frame_health(mag)
        self.assertEqual(h_mag["magenta_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()
