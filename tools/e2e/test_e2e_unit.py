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

    def test_benign_client_error_filter(self) -> None:
        from tools.e2e.visual_diff import is_benign_client_error

        self.assertTrue(
            is_benign_client_error("[Services keys/ERROR]: Failed to request Minecraft Services public key")
        )
        self.assertFalse(is_benign_client_error("[Shader/ERROR]: WGSL validation failed in p3_ao.wgsl"))


class TestJavaOracle(unittest.TestCase):
    def test_capture_mod_manifests_and_sources_present(self) -> None:
        import json

        from tools.e2e.java_oracle import MOD_SRC_DIR, _mod_source_digest

        fmod = json.loads((MOD_SRC_DIR / "fabric.mod.json").read_text(encoding="utf-8"))
        mixins = json.loads((MOD_SRC_DIR / "rphotoncap.mixins.json").read_text(encoding="utf-8"))
        self.assertEqual(fmod["id"], "rphoton_capture")
        self.assertIn("rphotoncap.mixins.json", fmod["mixins"])
        self.assertEqual(mixins["compatibilityLevel"], "JAVA_25")
        pkg_rel = Path(*mixins["package"].split("."))
        for cls in mixins["client"]:
            self.assertTrue((MOD_SRC_DIR / "src" / pkg_rel / f"{cls}.java").is_file())
        self.assertTrue((MOD_SRC_DIR / "src" / "rphotoncap" / "CaptureState.java").is_file())
        self.assertEqual(len(_mod_source_digest(MOD_SRC_DIR)), 16)

    def test_parse_java_major_and_infer_mc_dir(self) -> None:
        from tools.e2e.java_oracle import _parse_java_major, infer_mc_dir

        self.assertEqual(_parse_java_major('openjdk version "27.0.1" 2026-04-21'), 27)
        self.assertEqual(_parse_java_major("javac 25.0.2"), 25)
        self.assertEqual(_parse_java_major("invalid"), 0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mc"
            (root / "versions" / "26.3-fabric0.20.1").mkdir(parents=True)
            (root / "libraries" / "net").mkdir(parents=True)
            inst = root / "instances" / "test-inst"
            (inst / "versions").mkdir(parents=True)
            (inst / "libraries").mkdir(parents=True)
            self.assertEqual(infer_mc_dir(inst), root.resolve())


class TestParityScenesAndReport(unittest.TestCase):
    def test_builtin_50_scenes_valid_and_within_fill_limit(self) -> None:
        from tools.e2e.parity_scenes import CATEGORIES, build_parity_poses

        poses = build_parity_poses()
        self.assertEqual(len(poses), 50)
        names = [p["name"] for p in poses]
        self.assertEqual(len(names), len(set(names)))
        cats = {p["category"] for p in poses}
        self.assertEqual(cats, set(CATEGORIES))

        for p in poses:
            self.assertEqual(len(p["pos"]), 3)
            self.assertEqual(len(p["rot"]), 2)
            self.assertIn(p["dimension"], ("overworld", "the_nether", "the_end"))
            self.assertIn(p["weather"], ("clear", "rain", "thunder"))
            self.assertIn(p["gamemode"], ("spectator", "creative"))
            for cmd in list(p.get("setup", [])) + list(p.get("cleanup", [])):
                parts = cmd.split()
                if parts and parts[0] in ("fill", "fillbiome") and len(parts) >= 8:
                    x1, y1, z1, x2, y2, z2 = (int(v) for v in parts[1:7])
                    vol = (abs(x2 - x1) + 1) * (abs(y2 - y1) + 1) * (abs(z2 - z1) + 1)
                    self.assertLessEqual(vol, 32768, f"{p['name']} exceeds fill limit: {cmd} ({vol})")

    def test_filter_poses_by_category_and_regex(self) -> None:
        from tools.e2e.parity_scenes import build_parity_poses, filter_poses

        poses = build_parity_poses()
        dims = filter_poses(poses, categories=["dimensions"])
        self.assertEqual(len(dims), 4)
        self.assertTrue(all(p["category"] == "dimensions" for p in dims))

        nether = filter_poses(poses, categories=["dimensions"], name_regex="nether")
        self.assertEqual(len(nether), 2)
        with self.assertRaises(ValueError):
            filter_poses(poses, categories=["nonexistent"])

    def test_markdown_report_categories_and_worst_first(self) -> None:
        from tools.e2e.visual_diff_report import format_markdown_report

        def _entry(cat: str, passed: bool, ssim: float, de: float, max_de: float) -> dict:
            return {
                "category": cat,
                "description": f"desc {cat}",
                "passed": passed,
                "failures": [] if passed else ["mean_de high"],
                "hints": [],
                "global": {"ssim": ssim, "de_mean": de, "de_median": de * 0.9},
                "max_cell_de": max_de,
                "max_cell_abs_dy": max_de * 0.8,
                "worst_cell": {"row": 1, "col": 2, "dy_mean": 4.2},
                "seams": {"horizontal_max_step": 1.0, "vertical_max_step": 0.5},
                "visuals": {},
            }

        md = format_markdown_report(
            "Test Suite",
            {
                "good_scene": _entry("sky", True, 0.95, 1.5, 2.5),
                "bad_scene": _entry("water", False, 0.65, 8.0, 15.0),
            },
        )
        self.assertIn("## Сводка по категориям", md)
        self.assertIn("| `water` | 1 | 0 | 1 |", md)
        self.assertIn("| `sky` | 1 | 1 | 0 |", md)
        self.assertLess(md.index("`bad_scene`"), md.index("`good_scene`"))


class TestDeterminismAndFlip(unittest.TestCase):
    def test_flip_ldr_properties(self) -> None:
        from tools.e2e.metrics import compute_flip_ldr

        rng = np.random.default_rng(19)
        base = rng.uniform(0.2, 0.8, size=(96, 96, 3)).astype(np.float32)
        same = compute_flip_ldr(base, base)
        self.assertLess(float(same.max()), 1e-5)

        shifted = np.clip(base + np.array([0.25, -0.10, -0.15], dtype=np.float32), 0.0, 1.0)
        broad_err = float(compute_flip_ldr(base, shifted).mean())
        self.assertGreater(broad_err, 0.15)

        noisy = base.copy()
        noisy[48, 48] = [1.0, 0.0, 1.0]
        pixel_err = float(compute_flip_ldr(base, noisy).mean())
        self.assertLess(pixel_err, broad_err * 0.05)

    def test_deterministic_frame_mixin_registered(self) -> None:
        import json

        from tools.e2e.java_oracle import MOD_SRC_DIR

        mixins = json.loads((MOD_SRC_DIR / "rphotoncap.mixins.json").read_text(encoding="utf-8"))
        self.assertIn("DeterministicFrameMixin", mixins["client"])
        self.assertTrue(
            (MOD_SRC_DIR / "src" / "rphotoncap" / "mixin" / "DeterministicFrameMixin.java").is_file()
        )

    def test_swamp_scene_clears_air_before_water(self) -> None:
        from tools.e2e.parity_scenes import build_parity_poses

        swamp = next(p for p in build_parity_poses() if p["name"] == "43_fog_swamp_morning")
        setup = swamp["setup"]
        air_idx = max(i for i, cmd in enumerate(setup) if cmd.endswith(" minecraft:air"))
        water_idx = min(i for i, cmd in enumerate(setup) if cmd.endswith(" minecraft:water"))
        self.assertLess(air_idx, water_idx)

    def test_html_report_and_annotated_contact_sheet(self) -> None:
        from tools.e2e.visual_diff import analyze_pair
        from tools.e2e.visual_diff_html import write_html_report

        rng = np.random.default_rng(5)
        ref = rng.integers(40, 210, size=(96, 128, 3), dtype=np.uint8)
        cand = np.clip(ref.astype(np.int16) + 12, 0, 255).astype(np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            p1, p2 = Path(tmp) / "ref.png", Path(tmp) / "cand.png"
            out = Path(tmp) / "out"
            Image.fromarray(ref).save(p1)
            Image.fromarray(cand).save(p2)
            rep = analyze_pair(p1, p2, out_dir=out, name="demo_scene", category="sky")
            self.assertIn("flip_mean", rep["global"])
            self.assertIn("outlier_area_pct", rep["global"])
            with Image.open(rep["visuals"]["contact_sheet"]) as sheet:
                # Summary footer bar (+36px) makes height strictly larger than 2x panel height.
                self.assertEqual(sheet.height, 96 * 2 + 36)
            html_path = write_html_report("Demo", {"demo_scene": rep}, out / "report.html")
            txt = html_path.read_text(encoding="utf-8")
            self.assertIn("demo_scene", txt)
            self.assertIn("clip-path", txt)


if __name__ == "__main__":
    unittest.main()
