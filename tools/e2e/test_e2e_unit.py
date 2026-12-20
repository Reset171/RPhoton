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


class TestCustomRtManifest(unittest.TestCase):
    def test_custom_page_and_rt_options_are_wired(self) -> None:
        import json
        import tomllib
        from tools.build.package import PACK_DIR, ROOT

        manifest = tomllib.loads((PACK_DIR / "horizon-shaders.toml").read_text(encoding="utf-8"))
        pages = {p["id"]: p for p in manifest.get("pages", [])}
        self.assertIn("custom", pages)
        self.assertIn("page:custom", pages["main"]["items"])

        rt_ids = [
            "rt_enabled",
            "rt_reflections_mode",
            "rt_reflection_distance",
            "rt_shadows_mode",
            "rt_shadow_softness",
            "rt_gi_mode",
            "rt_gi_samples",
            "rt_gi_intensity",
            "rt_block_lights",
            "rt_refraction",
        ]
        options = manifest.get("options", [])
        self.assertLessEqual(len(options), 128)
        opt_map = {o["id"]: o for o in options}
        for oid in rt_ids:
            self.assertIn(oid, opt_map)
            self.assertIn(oid, pages["custom"]["items"])
        self.assertEqual(opt_map["rt_gi_mode"]["default"], "RT AO Only")

        en = json.loads((ROOT / "lang" / "en_us.json").read_text(encoding="utf-8"))
        ru = json.loads((ROOT / "lang" / "ru_ru.json").read_text(encoding="utf-8"))
        self.assertIn("page.custom", en)
        self.assertIn("page.custom", ru)
        for oid in rt_ids:
            self.assertIn(f"option.{oid}", en)
            self.assertIn(f"option.{oid}", ru)


class TestVisualDiff(unittest.TestCase):
    def test_identical_pair_passes_and_writes_visuals(self) -> None:
        from tools.e2e.visual_diff import analyze_pair

        rng = np.random.default_rng(42)
        arr = rng.integers(30, 220, size=(128, 160, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            p1, p2 = Path(tmp) / "ref.png", Path(tmp) / "cand.png"
            out = Path(tmp) / "out"
            Image.fromarray(arr).save(p1)
            Image.fromarray(arr).save(p2)
            rep = analyze_pair(p1, p2, out_dir=out)
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["max_cell_de"], 0.0)
            self.assertEqual(rep["seams"]["horizontal_max_step"], 0.0)
            self.assertTrue(Path(rep["visuals"]["contact_sheet"]).is_file())
            self.assertTrue(Path(rep["visuals"]["worst_cell_zoom"]).is_file())

    def test_localized_terrain_mismatch_caught_despite_good_global_avg(self) -> None:
        from tools.e2e.visual_diff import analyze_pair

        rng = np.random.default_rng(11)
        ref = rng.integers(50, 180, size=(128, 160, 3), dtype=np.uint8)
        cand = ref.copy()
        # Brighten only cell [2, 1] by +35 so global mean_dE stays small, while cell fails!
        cand[64:96, 40:80] = np.clip(cand[64:96, 40:80].astype(np.int16) + 35, 0, 255).astype(np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            p1, p2 = Path(tmp) / "ref.png", Path(tmp) / "cand.png"
            Image.fromarray(ref).save(p1)
            Image.fromarray(cand).save(p2)
            rep = analyze_pair(p1, p2)
            self.assertFalse(rep["passed"])
            self.assertEqual((rep["worst_cell"]["row"], rep["worst_cell"]["col"]), (2, 1))
            self.assertGreater(rep["max_cell_abs_dy"], 25.0)
            self.assertTrue(any("пересвечена" in h for h in rep["hints"]))

    def test_horizontal_seam_detector_catches_flat_plain_band(self) -> None:
        from tools.e2e.visual_diff import detect_seams

        dy = np.zeros((120, 160), dtype=np.float32)
        dy[72:, :] = -22.0
        seams = detect_seams(dy)
        self.assertGreaterEqual(seams["horizontal_max_step"], 20.0)
        self.assertEqual(seams["horizontal_row"], 71)

    def test_batch_cli_returns_nonzero_on_mismatch(self) -> None:
        from tools.e2e.visual_diff import main as vdiff_main

        rng = np.random.default_rng(3)
        ref = rng.integers(40, 200, size=(64, 64, 3), dtype=np.uint8)
        bad = np.clip(ref.astype(np.int16) + 40, 0, 255).astype(np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            rd, cd, od = Path(tmp) / "ref", Path(tmp) / "cand", Path(tmp) / "out"
            rd.mkdir()
            cd.mkdir()
            Image.fromarray(ref).save(rd / "scene1.png")
            Image.fromarray(bad).save(cd / "scene1.png")
            rc = vdiff_main(["batch", str(rd), str(cd), "--out-dir", str(od)])
            self.assertEqual(rc, 1)
            self.assertTrue((od / "report.md").is_file())
            self.assertTrue((od / "report.json").is_file())


if __name__ == "__main__":
    unittest.main()
