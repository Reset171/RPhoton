"""Unit tests for RPhoton build utilities, instance resolution, and bit-exact asset packing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.build.convert_assets import (
    decode_scattering_f16,
    encode_scattering_f16,
    pack_worley_3d,
)
from tools.build.package import PACK_DIR, load_lang_map, localize_manifest_text, resolve_target_instance
from tools.build.pr_ready import check_line_limits, check_privacy_and_hygiene


class TestResolveTargetInstance(unittest.TestCase):
    def test_matches_pack_id_ignoring_case_and_separators_even_when_other_selected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            other_home = root / "other"
            rphoton_home = root / "rphoton_inst"
            other_home.mkdir()
            rphoton_home.mkdir()
            fake_instances = [
                {"id": "other", "name": "Other", "home": str(other_home), "selected": True},
                {"id": "R-Photon", "name": "R Photon", "home": str(rphoton_home), "selected": False},
            ]
            inst_id, home = resolve_target_instance(
                pack_id="rphoton",
                instance=None,
                instances=fake_instances,
                data_home=root,
            )
            self.assertEqual(inst_id, "R-Photon")
            self.assertEqual(home, rphoton_home)

    def test_explicit_instance_wins_over_pack_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a_home = root / "a"
            b_home = root / "b"
            a_home.mkdir()
            b_home.mkdir()
            fake_instances = [
                {"id": "rphoton", "name": "RPhoton", "home": str(a_home), "selected": True},
                {"id": "custom-test", "name": "Custom Test", "home": str(b_home), "selected": False},
            ]
            inst_id, home = resolve_target_instance(
                pack_id="rphoton",
                instance="custom_test",
                instances=fake_instances,
                data_home=root,
            )
            self.assertEqual(inst_id, "custom-test")
            self.assertEqual(home, b_home)

    def test_falls_back_to_selected_then_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sel_home = root / "selected"
            sel_home.mkdir()
            fake_instances = [
                {"id": "alpha", "name": "Alpha", "home": str(sel_home), "selected": True},
            ]
            inst_id, home = resolve_target_instance(
                pack_id="rphoton",
                instances=fake_instances,
                data_home=root,
            )
            self.assertEqual(inst_id, "alpha")
            self.assertEqual(home, sel_home)

            inst_id2, home2 = resolve_target_instance(
                pack_id="rphoton",
                instances=[],
                data_home=root,
            )
            self.assertIsNone(inst_id2)
            self.assertEqual(home2, root / "horizon")


class TestAssetEncoding(unittest.TestCase):
    def test_scattering_f16_bit_exact_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        vals = rng.uniform(-0.01, 2.5, size=(4, 8, 4, 3)).astype(np.float16)
        raw = vals.tobytes()
        rgba = encode_scattering_f16(raw, dims=(4, 8, 4))
        self.assertEqual(rgba.shape, (32, 8, 4))
        decoded = decode_scattering_f16(rgba, dims=(4, 8, 4))
        self.assertTrue(np.array_equal(vals.view(np.uint16), decoded.view(np.uint16)))

    def test_worley_3d_packing(self) -> None:
        bubbly = bytes(range(64))
        swirley = bytes(reversed(range(64)))
        rgb = pack_worley_3d(bubbly, swirley, side=4)
        self.assertEqual(rgb.shape, (16, 4, 3))
        self.assertEqual(rgb[:, :, 0].tobytes(), bubbly)
        self.assertEqual(rgb[:, :, 1].tobytes(), swirley)
        self.assertTrue(np.all(rgb[:, :, 2] == 0))


class TestPrReadyHelpers(unittest.TestCase):
    def test_privacy_and_line_limits_clean_on_repo(self) -> None:
        self.assertEqual(check_privacy_and_hygiene([]), [])
        self.assertEqual(check_line_limits([]), [])


class TestManifestLocalization(unittest.TestCase):
    def test_localize_manifest_handles_name_before_id_and_preserves_values(self) -> None:
        import tomllib

        sample = (
            'id = "rphoton"\n'
            'name = "RPhoton"\n\n'
            '[[options]]\n'
            'name = "Quality"\n'
            'id = "profile"\n'
            'type = "enum"\n'
            'values = ["Low", "High"]\n'
            'default = "High"\n\n'
            '[[pages]]\n'
            'id = "world"\n'
            'name = "World"\n'
        )
        out = localize_manifest_text(
            sample,
            {"option.profile": "Профиль качества", "page.world": "Мир"},
            pack_name_suffix="RU",
        )
        parsed = tomllib.loads(out)
        self.assertEqual(parsed["name"], "RPhoton (RU)")
        self.assertEqual(parsed["options"][0]["name"], "Профиль качества")
        self.assertEqual(parsed["options"][0]["values"], ["Low", "High"])
        self.assertEqual(parsed["options"][0]["default"], "High")
        self.assertEqual(parsed["pages"][0]["name"], "Мир")

    def test_repo_manifest_localizes_fully_to_ru(self) -> None:
        import tomllib

        raw = (PACK_DIR / "horizon-shaders.toml").read_text(encoding="utf-8")
        orig = tomllib.loads(raw)
        ru = load_lang_map("ru")
        out = localize_manifest_text(raw, ru, pack_name_suffix="RU")
        parsed = tomllib.loads(out)
        self.assertEqual(parsed["name"], "RPhoton (RU)")
        self.assertEqual(parsed["description"], ru["desc.pack"])
        self.assertEqual(len(parsed["options"]), len(orig["options"]))
        self.assertEqual(len(parsed["options"]), 123)
        self.assertEqual(len(parsed["pages"]), 15)
        for opt_o, opt in zip(orig["options"], parsed["options"]):
            oid = opt["id"]
            self.assertEqual(opt["name"], ru[f"option.{oid}"])
            if opt_o.get("description"):
                self.assertEqual(opt["description"], ru[f"desc.option.{oid}"])
            orig_vals = opt_o.get("values")
            if isinstance(orig_vals, list):
                if all(v.isdigit() for v in orig_vals):
                    self.assertEqual(opt["values"], orig_vals)
                else:
                    exp_vals = [ru[f"value.{oid}.{i}"] for i in range(len(orig_vals))]
                    self.assertEqual(opt["values"], exp_vals)
                    self.assertEqual(opt["values"].index(opt["default"]), orig_vals.index(opt_o["default"]))
        for pg_o, pg in zip(orig["pages"], parsed["pages"]):
            pid = pg["id"]
            self.assertEqual(pg["name"], ru[f"page.{pid}"])
            if pg_o.get("description"):
                self.assertEqual(pg["description"], ru[f"desc.page.{pid}"])
        self.assertEqual(ru["page.custom"], "Свои")


if __name__ == "__main__":
    unittest.main()
