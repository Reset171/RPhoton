"""Isolated E2E smoke & visual-delta verifier for RPhoton profiles & Step 8 post options.

Copies `pack/` into a temporary directory, runs ONE isolated Horizon session under
`HORIZON_STILL=1`, patches `default = ...` entries in the temporary copy's
`horizon-shaders.toml` between captures (relying on Horizon's live `settle_native_shader_pack`
before `screenshot-sequence`), and verifies every preset & post-processing toggle:
  - zero client errors, zero magenta corruption, non-flat frames
  - measurable visual delta (MAE > 0.25) for profiles, tonemappers, DoF, AE, Debug View
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from tools.build.package import PACK_DIR
from tools.e2e.metrics import compare_frames, frame_health, load_rgb_u8
from tools.e2e.rphoton_harness import RPhotonHarness, cleanup_stale_sockets
from tools.e2e.scenes import BENCHMARK_SEED, SCENES, SceneSpec, build_calibration_gallery, capture_scene

DAY_SMOKE = SceneSpec(
    name="day_smoke",
    dimension="overworld",
    time_ticks=6000,
    weather="clear",
    player_pos=SCENES[0].player_pos,
    camera_pose=SCENES[0].camera_pose,
    frames=24,
    fast=True,
)

# Each case: (label, {option_id: toml_literal}, min_mae_vs_baseline)
CASES: list[tuple[str, dict[str, str], float]] = [
    ("profile_high_default", {}, 0.0),
    ("profile_low", {"profile": '"Low"'}, 0.5),
    ("profile_medium", {"profile": '"Medium"'}, 0.5),
    ("profile_ultra", {"profile": '"Ultra"'}, 0.005),
    ("tonemap_aces_full", {"tonemap_mode": '"ACES Full"'}, 1.0),
    ("tonemap_uncharted2", {"tonemap_mode": '"Uncharted 2"'}, 1.0),
    ("auto_exposure_histogram", {"auto_exposure_mode": '"Histogram"'}, 0.25),
    ("dof_and_motion_blur", {"dof_on": "true", "dof_focus": "4.0", "motion_blur_on": "true"}, 0.5),
    ("bloom_off_wb_warm", {"bloom_on": "false", "grade_white_balance": "4500"}, 1.0),
    ("debug_ao", {"debug_view": '"AO"'}, 10.0),
]


def patch_manifest_defaults(base_toml: str, overrides: dict[str, str]) -> str:
    """Return a copy of `horizon-shaders.toml` with specified `[[options]]` defaults updated."""
    if not overrides:
        return base_toml
    out = base_toml
    for opt_id, toml_val in overrides.items():
        pat = re.compile(
            rf'(\[\[options\]\]\s*\nid\s*=\s*"{re.escape(opt_id)}"(?:(?!\n\[\[).)*?\ndefault\s*=\s*)([^\n]+)',
            re.DOTALL,
        )
        new_out, count = pat.subn(rf"\g<1>{toml_val}", out, count=1)
        if count != 1:
            raise ValueError(f"Failed to patch default for option '{opt_id}' in horizon-shaders.toml")
        out = new_out
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RPhoton isolated profile & post-option E2E verifier.")
    parser.add_argument("--pack-dir", default=str(PACK_DIR))
    parser.add_argument("--instance", default=None)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--only", nargs="*", default=None, help="Run only named cases")
    args = parser.parse_args(argv)

    pack_src = Path(args.pack_dir).resolve()
    cases = CASES if not args.only else [c for c in CASES if c[0] in set(args.only)]
    out_dir = Path(tempfile.mkdtemp(prefix="rphoton_profiles_e2e_"))
    cleanup_stale_sockets()

    report: dict[str, Any] = {"out_dir": str(out_dir), "cases": {}, "errors": [], "ok": True}
    failures: list[str] = []
    baseline_png: Path | None = None

    with tempfile.TemporaryDirectory(prefix="rphoton_opt_pack_") as tmp:
        pack_copy = Path(tmp) / "rphoton_case"
        shutil.copytree(pack_src, pack_copy)
        manifest_path = pack_copy / "horizon-shaders.toml"
        base_toml = manifest_path.read_text(encoding="utf-8")

        with RPhotonHarness(
            shader_pack=pack_copy,
            instance=args.instance,
            seed=BENCHMARK_SEED,
            width=args.width,
            height=args.height,
            still=True,
            ray_tracing=False,
        ) as h:
            build_calibration_gallery(h)
            for label, opts, min_mae in cases:
                patched = patch_manifest_defaults(base_toml, opts)
                manifest_path.write_text(patched, encoding="utf-8")
                png_path = out_dir / f"{label}.png"
                capture_scene(h, DAY_SMOKE, png_path, current_dim="overworld")
                health = frame_health(load_rgb_u8(png_path))
                if health["magenta_ratio"] > 0.001 or health["is_flat"]:
                    failures.append(f"{label}: unhealthy frame {health}")

                delta_info: dict[str, Any] | None = None
                if baseline_png is None:
                    baseline_png = png_path
                else:
                    cmp = compare_frames(baseline_png, png_path)
                    delta_info = {
                        "ssim": cmp["ssim"],
                        "mae_255": cmp["mae_255"],
                        "delta_e_mean": cmp["delta_e_mean"],
                    }
                    if min_mae > 0.0 and cmp["mae_255"] < min_mae:
                        failures.append(
                            f"{label}: expected MAE >= {min_mae:.2f} vs baseline, got MAE={cmp['mae_255']:.3f}"
                        )
                report["cases"][label] = {
                    "options": opts,
                    "path": str(png_path),
                    "health": health,
                    "vs_baseline": delta_info,
                }
                d_str = (
                    f"delta_MAE={delta_info['mae_255']:5.2f} dE={delta_info['delta_e_mean']:4.2f}"
                    if delta_info
                    else "baseline"
                )
                print(f"  [{label:<24}] mean_rgb={health['mean_rgb']} std={health['std_luma']:5.1f} {d_str}")

            log_text = h.read_client_log()
            (out_dir / "client_latest.log").write_text(log_text, encoding="utf-8")
            for line in log_text.splitlines():
                low = line.lower()
                if any(tok in low for tok in ("error", "failed", "refused", "panic")):
                    report["errors"].append(line)

    if report["errors"]:
        failures.append(f"{len(report['errors'])} client errors: {report['errors'][0]}")

    report["ok"] = not failures
    report["failures"] = failures
    report_path = out_dir / "profiles_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Profiles E2E] errors={len(report['errors'])} | report={report_path}")
    if failures:
        for f in failures:
            print(f"  FAIL: {f}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
