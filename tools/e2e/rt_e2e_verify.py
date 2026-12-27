"""Isolated E2E verifier for Custom tab options & Horizon Hardware Ray Tracing."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from tools.build.package import PACK_DIR
from tools.e2e.metrics import compare_frames, frame_health, load_rgb_u8
from tools.e2e.rphoton_harness import RPhotonHarness, cleanup_stale_sockets
from tools.e2e.scenes import BENCHMARK_SEED, PLATFORM_Y, SCENES, SceneSpec, build_calibration_gallery, capture_scene
from tools.e2e.test_profiles import patch_manifest_defaults

WATER_ENTITY_SCENE = SceneSpec(
    name="water_entities",
    dimension="overworld",
    time_ticks=4500,
    weather="clear",
    player_pos=(0.5, PLATFORM_Y + 2.0, 7.5),
    camera_pose=(0.5, PLATFORM_Y + 3.2, 7.5, 18.0, 16.0),
    frames=48,
    fast=True,
)

UNDERWATER_SCENE = next(s for s in SCENES if s.name == "underwater")
DAY_SCENE = next(s for s in SCENES if s.name == "day")
LIGHTS_SCENE = next(s for s in SCENES if s.name == "light_gallery")


def _spawn_rt_entities(h: RPhotonHarness) -> None:
    y = PLATFORM_Y
    h.cmd("kill @e[type=!player]")
    # Entities near water & glass: one inside pool edge, one off-center/just outside direct frustum
    h.cmd(f"summon armor_stand -2.5 {y + 1.0} 13.5 {{NoGravity:1b,ShowArms:1b}}")
    h.cmd(f"summon iron_golem 4.5 {y + 1.0} 15.0 {{NoAI:1b,Silent:1b}}")
    h.cmd(f"summon pig -6.5 {y + 1.0} 6.5 {{NoAI:1b,Silent:1b}}")


def _capture_mode(
    h: RPhotonHarness,
    manifest_path: Path,
    base_toml: str,
    overrides: dict[str, str],
    tag: str,
    out_dir: Path,
    scenes: list[SceneSpec],
) -> dict[str, dict[str, Any]]:
    manifest_path.write_text(patch_manifest_defaults(base_toml, overrides), encoding="utf-8")
    out: dict[str, dict[str, Any]] = {}
    cur_dim = "overworld"
    for sc in scenes:
        png = out_dir / f"{tag}_{sc.name}.png"
        cur_dim, _ = capture_scene(h, sc, png, current_dim=cur_dim)
        health = frame_health(load_rgb_u8(png))
        out[sc.name] = {"path": str(png), "health": health}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify RPhoton Custom tab & Hardware Ray Tracing E2E.")
    parser.add_argument("--pack-dir", default=str(PACK_DIR))
    parser.add_argument("--instance", default=None)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(prefix="rphoton_rt_e2e_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cleanup_stale_sockets()

    pack_src = Path(args.pack_dir).resolve()
    failures: list[str] = []
    report: dict[str, Any] = {"out_dir": str(out_dir), "captures": {}, "deltas": {}, "ok": True}

    with tempfile.TemporaryDirectory(prefix="rphoton_rt_pack_") as tmp:
        pack_copy = Path(tmp) / "rphoton_rt"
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
            ray_tracing=True,
        ) as h:
            build_calibration_gallery(h)
            _spawn_rt_entities(h)

            all_scenes = [DAY_SCENE, WATER_ENTITY_SCENE, UNDERWATER_SCENE, LIGHTS_SCENE]
            report["captures"]["rt_full"] = _capture_mode(
                h, manifest_path, base_toml, {"rt_gi_mode": '"RT AO + Indirect GI"'}, "rt_full", out_dir, all_scenes
            )
            report["gpu_bench"] = h.gpu_passes_bench(seconds=2.0)

            report["captures"]["rt_off"] = _capture_mode(
                h, manifest_path, base_toml,
                {
                    "rt_reflections_mode": '"Off"',
                    "rt_shadows_mode": '"Off"',
                    "rt_gi_mode": '"Off"',
                    "rt_refraction": "false",
                    "rt_block_lights": '"Off"',
                },
                "rt_off", out_dir,
                [DAY_SCENE, WATER_ENTITY_SCENE, LIGHTS_SCENE],
            )
            report["captures"]["gi_off"] = _capture_mode(
                h, manifest_path, base_toml, {"rt_gi_mode": '"Off"'}, "gi_off", out_dir, [DAY_SCENE],
            )
            report["captures"]["shadow_off"] = _capture_mode(
                h, manifest_path, base_toml, {"rt_shadows_mode": '"Off"'}, "shadow_off", out_dir, [DAY_SCENE],
            )
            report["captures"]["refl_off"] = _capture_mode(
                h, manifest_path, base_toml, {"rt_reflections_mode": '"Off"'}, "refl_off", out_dir, [WATER_ENTITY_SCENE],
            )
            report["captures"]["refr_off"] = _capture_mode(
                h, manifest_path, base_toml, {"rt_refraction": "false"}, "refr_off", out_dir, [WATER_ENTITY_SCENE],
            )

            log_text = h.read_client_log()
            (out_dir / "client_rt.log").write_text(log_text, encoding="utf-8")
            rt_errors = [
                ln for ln in log_text.splitlines()
                if any(tok in ln.lower() for tok in ("error", "failed", "refused", "panic"))
            ]
            report["client_errors"] = rt_errors
            if rt_errors:
                failures.append(f"Client errors detected ({len(rt_errors)}): {rt_errors[:3]}")

    # Health checks
    for mode, scenes_map in report["captures"].items():
        for sc_name, info in scenes_map.items():
            hl = info["health"]
            if hl["is_flat"] or hl["magenta_ratio"] > 0.001:
                failures.append(f"{mode}/{sc_name} unhealthy frame: {hl}")

    # Visual delta assertions confirming each Custom RT subsystem visibly affects pixels
    delta_checks = [
        ("rt_full_vs_off_day", "rt_full", "day", "rt_off", "day", 0.30),
        ("rt_full_vs_off_water", "rt_full", "water_entities", "rt_off", "water_entities", 0.30),
        ("rt_full_vs_off_lights", "rt_full", "light_gallery", "rt_off", "light_gallery", 0.10),
        ("rt_gi_on_vs_off_day", "rt_full", "day", "gi_off", "day", 0.15),
        ("rt_shadows_on_vs_off_day", "rt_full", "day", "shadow_off", "day", 0.15),
        ("rt_refl_on_vs_off_water", "rt_full", "water_entities", "refl_off", "water_entities", 0.15),
        ("rt_refr_on_vs_off_water", "rt_full", "water_entities", "refr_off", "water_entities", 0.05),
    ]
    for label, m1, s1, m2, s2, min_mae in delta_checks:
        p1 = Path(report["captures"][m1][s1]["path"])
        p2 = Path(report["captures"][m2][s2]["path"])
        cmp = compare_frames(p1, p2, diff_out_path=out_dir / f"diff_{label}.png")
        report["deltas"][label] = {"ssim": cmp["ssim"], "mae_255": cmp["mae_255"], "delta_e": cmp["delta_e_mean"]}
        print(f"  [Delta] {label:<26} MAE={cmp['mae_255']:5.2f} SSIM={cmp['ssim']:.4f} dE={cmp['delta_e_mean']:.2f}")
        if cmp["mae_255"] < min_mae:
            failures.append(f"{label}: MAE {cmp['mae_255']:.3f} < {min_mae}")

    report["ok"] = not failures
    report["failures"] = failures
    (out_dir / "rt_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[RT E2E] Report saved to {out_dir / 'rt_report.json'}")
    if failures:
        print("FAILURES:", failures)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
