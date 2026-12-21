"""Automated visual parity & regression checker for RPhoton vs Java/original Photon.

Modes:
1. `compare REF CAND`  - Deep single-pair diff: CIEDE2000, 4x4 grid, seam detector,
   2x2 contact sheet, zoomed worst-cell crop, JSON + Markdown report.
2. `batch REF_DIR CAND_DIR` - Batch compare matching PNGs across two directories.
3. `suite` - Isolated Horizon capture on a copied save or seeded world using either
   `--poses builtin` (50-scene parity suite) or a custom poses JSON file, with optional
   headless Java Photon capture and categorized Markdown reporting.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from tools.build.package import PACK_DIR, resolve_target_instance
from tools.e2e.java_oracle import capture_java_poses
from tools.e2e.metrics import compute_flip_ldr, compute_ssim, delta_e_2000, frame_health, load_rgb_u8
from tools.e2e.parity_scenes import build_parity_poses, filter_poses
from tools.e2e.rphoton_harness import RPhotonHarness, cleanup_stale_sockets
from tools.e2e.test_profiles import patch_manifest_defaults
from tools.e2e.visual_diff_html import write_html_report
from tools.e2e.visual_diff_report import (
    Thresholds,
    build_hints,
    format_markdown_report,
    print_pair_summary,
    save_visuals,
)

__all__ = [
    "Thresholds",
    "analyze_pair",
    "detect_seams",
    "format_markdown_report",
    "is_benign_client_error",
    "main",
]

BENIGN_CLIENT_LOG_PATTERNS = (
    "failed to request minecraft services public key",
    "failed to fetch minecraft services",
    "could not reach the minecraft services",
    "mod-browser/v2/index-",
)


def is_benign_client_error(line: str) -> bool:
    low = line.lower()
    return any(pat in low for pat in BENIGN_CLIENT_LOG_PATTERNS)


def _luma(rgb_f: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb_f[..., 0] + 0.7152 * rgb_f[..., 1] + 0.0722 * rgb_f[..., 2]


def detect_seams(dy_map: np.ndarray) -> dict[str, Any]:
    """Detect unnatural sharp full-width horizontal or full-height vertical steps in signed luma diff."""
    h, w = dy_map.shape
    row_med = np.median(dy_map, axis=1)
    row_grad = np.abs(np.diff(row_med))
    margin_y = min(4, max(0, h // 20))
    if h - 2 * margin_y > 2:
        sub_h = row_grad[margin_y : h - 1 - margin_y]
        h_idx = int(np.argmax(sub_h)) + margin_y
        h_max = float(sub_h[h_idx - margin_y])
    else:
        h_idx, h_max = 0, 0.0

    col_med = np.median(dy_map, axis=0)
    col_grad = np.abs(np.diff(col_med))
    margin_x = min(4, max(0, w // 20))
    if w - 2 * margin_x > 2:
        sub_v = col_grad[margin_x : w - 1 - margin_x]
        v_idx = int(np.argmax(sub_v)) + margin_x
        v_max = float(sub_v[v_idx - margin_x])
    else:
        v_idx, v_max = 0, 0.0

    return {
        "horizontal_max_step": round(h_max, 2),
        "horizontal_row": h_idx,
        "horizontal_frac": round(h_idx / max(h, 1), 4),
        "vertical_max_step": round(v_max, 2),
        "vertical_col": v_idx,
        "vertical_frac": round(v_idx / max(w, 1), 4),
    }


def _grid_4x4(
    ref_f: np.ndarray,
    cand_f: np.ndarray,
    de_map: np.ndarray,
    y_ref: np.ndarray,
    y_cand: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    h, w, _ = ref_f.shape
    cells: list[dict[str, Any]] = []
    worst: dict[str, Any] | None = None
    for r in range(4):
        for c in range(4):
            y0, y1 = (r * h) // 4, ((r + 1) * h) // 4
            x0, x1 = (c * w) // 4, ((c + 1) * w) // 4
            de_cell = float(de_map[y0:y1, x0:x1].mean())
            dy_cell = float((y_cand[y0:y1, x0:x1] - y_ref[y0:y1, x0:x1]).mean())
            std_ref = float(y_ref[y0:y1, x0:x1].std())
            std_cand = float(y_cand[y0:y1, x0:x1].std())
            cell = {
                "row": r,
                "col": c,
                "box": [x0, y0, x1, y1],
                "de_mean": round(de_cell, 2),
                "dy_mean": round(dy_cell, 2),
                "dstd": round(std_cand - std_ref, 2),
                "ref_rgb": [round(float(ref_f[y0:y1, x0:x1, ch].mean()), 1) for ch in range(3)],
                "cand_rgb": [round(float(cand_f[y0:y1, x0:x1, ch].mean()), 1) for ch in range(3)],
            }
            cells.append(cell)
            if worst is None or de_cell > worst["de_mean"]:
                worst = cell
    assert worst is not None
    return cells, worst


def analyze_pair(
    ref_path: Path,
    cand_path: Path,
    *,
    out_dir: Path | None = None,
    prefix: str = "",
    thresholds: Thresholds = Thresholds(),
    name: str = "",
    category: str = "",
) -> dict[str, Any]:
    """Deeply compare candidate screenshot against reference screenshot with grid & seam checks."""
    ref_u8 = load_rgb_u8(ref_path)
    cand_u8 = load_rgb_u8(cand_path)
    resized = False
    if ref_u8.shape != cand_u8.shape:
        cand_u8 = cv2.resize(cand_u8, (ref_u8.shape[1], ref_u8.shape[0]), interpolation=cv2.INTER_AREA)
        resized = True

    ref_f = ref_u8.astype(np.float32)
    cand_f = cand_u8.astype(np.float32)
    abs_diff = np.abs(cand_f - ref_f)
    mse = float(np.mean(np.square(abs_diff)))
    rmse = float(np.sqrt(mse))
    psnr = 99.0 if mse < 1e-12 else float(20.0 * np.log10(255.0 / rmse))
    ssim = compute_ssim(ref_u8, cand_u8)
    de_map = delta_e_2000(ref_f / 255.0, cand_f / 255.0)
    flip_map = compute_flip_ldr(ref_f / 255.0, cand_f / 255.0)

    y_ref = _luma(ref_f)
    y_cand = _luma(cand_f)
    dy_map = y_cand - y_ref

    cells, worst_cell = _grid_4x4(ref_f, cand_f, de_map, y_ref, y_cand)
    seams = detect_seams(dy_map)
    ref_health = frame_health(ref_u8)
    cand_health = frame_health(cand_u8)

    max_cell_de = max(c["de_mean"] for c in cells)
    max_cell_dy = max(abs(c["dy_mean"]) for c in cells)
    mean_de = float(de_map.mean())
    flip_mean = float(flip_map.mean())
    outlier_area_pct = float((de_map > 10.0).mean() * 100.0)
    chroma_bias_ratio = round(abs(mean_de) / max(abs(float(dy_map.mean())) * 0.5 + 1.0, 1.0), 3)
    global_metrics = {
        "ssim": round(ssim, 5),
        "flip_mean": round(flip_mean, 5),
        "flip_p95": round(float(np.percentile(flip_map, 95)), 5),
        "psnr_db": round(psnr, 2),
        "mae_255": round(float(abs_diff.mean()), 2),
        "de_mean": round(mean_de, 2),
        "de_median": round(float(np.median(de_map)), 2),
        "de_p90": round(float(np.percentile(de_map, 90)), 2),
        "de_p95": round(float(np.percentile(de_map, 95)), 2),
        "de_p99": round(float(np.percentile(de_map, 99)), 2),
        "outlier_area_pct": round(outlier_area_pct, 2),
        "chroma_bias_ratio": chroma_bias_ratio,
        "dy_mean": round(float(dy_map.mean()), 2),
        "channel_bias_rgb": [round(float((cand_f[..., i] - ref_f[..., i]).mean()), 2) for i in range(3)],
        "ref_rgb": [round(float(ref_f[..., i].mean()), 1) for i in range(3)],
        "cand_rgb": [round(float(cand_f[..., i].mean()), 1) for i in range(3)],
    }
    failures: list[str] = []
    if cand_health["is_flat"]:
        failures.append("candidate frame is flat")
    if cand_health["magenta_ratio"] > thresholds.max_magenta:
        failures.append(f"magenta_ratio={cand_health['magenta_ratio']:.4f} > {thresholds.max_magenta}")
    if mean_de > thresholds.max_mean_de:
        failures.append(f"mean_de={mean_de:.2f} > {thresholds.max_mean_de}")
    if max_cell_de > thresholds.max_cell_de:
        failures.append(
            f"worst_cell[{worst_cell['row']},{worst_cell['col']}] de={max_cell_de:.2f} > {thresholds.max_cell_de}"
        )
    if max_cell_dy > thresholds.max_cell_dy:
        failures.append(f"max_cell_|dY|={max_cell_dy:.2f} > {thresholds.max_cell_dy}")
    if ssim < thresholds.min_ssim:
        failures.append(f"ssim={ssim:.4f} < {thresholds.min_ssim}")
    if seams["horizontal_max_step"] >= thresholds.max_seam_step:
        failures.append(f"horizontal seam step={seams['horizontal_max_step']:.1f} >= {thresholds.max_seam_step}")
    if seams["vertical_max_step"] >= thresholds.max_seam_step:
        failures.append(f"vertical seam step={seams['vertical_max_step']:.1f} >= {thresholds.max_seam_step}")

    hints = build_hints(cells, seams, cand_health, thresholds, category=category, global_metrics=global_metrics)
    visuals: dict[str, str] = {}
    if out_dir is not None:
        tag = "PASS" if not failures else "FAIL"
        disp_name = name or cand_path.stem
        summary_line = (
            f"{disp_name} [{tag}] | FLIP={flip_mean:.3f} | SSIM={ssim:.3f} | "
            f"mean/med dE={mean_de:.2f}/{global_metrics['de_median']:.2f} | "
            f"area>10dE={outlier_area_pct:.1f}% | max|dY|={max_cell_dy:.1f}"
        )
        visuals = save_visuals(
            ref_u8,
            cand_u8,
            de_map,
            dy_map,
            worst_cell,
            out_dir,
            prefix,
            flip_map=flip_map,
            label=disp_name,
            summary_line=summary_line,
        )

    return {
        "reference": str(ref_path),
        "candidate": str(cand_path),
        "resized_candidate": resized,
        "passed": len(failures) == 0,
        "failures": failures,
        "hints": hints,
        "global": global_metrics,
        "max_cell_de": round(max_cell_de, 2),
        "max_cell_abs_dy": round(max_cell_dy, 2),
        "worst_cell": worst_cell,
        "grid_4x4": cells,
        "seams": seams,
        "ref_health": ref_health,
        "cand_health": cand_health,
        "visuals": visuals,
    }


def _resolve_poses(args: argparse.Namespace) -> list[dict[str, Any]]:
    if str(args.poses).lower() == "builtin":
        fp = tuple(args.forest_pose) if args.forest_pose else None
        poses = build_parity_poses(origin=tuple(args.origin), cave_y=args.cave_y, forest_pose=fp)
    else:
        poses_spec = json.loads(Path(args.poses).read_text(encoding="utf-8"))
        poses = poses_spec if isinstance(poses_spec, list) else poses_spec["poses"]
    cats = [c for c in args.categories.split(",")] if args.categories else None
    if cats or args.filter:
        poses = filter_poses(poses, categories=cats, name_regex=args.filter)
    if not poses:
        raise SystemExit("Pose list is empty after applying filters.")
    return poses


def _run_suite(args: argparse.Namespace, thresholds: Thresholds) -> int:
    """Capture poses in an isolated Horizon session (temp copy of world) and verify parity."""
    poses = _resolve_poses(args)
    pose_meta = {str(p["name"]): p for p in poses}

    out_dir = Path(args.out_dir).resolve() if args.out_dir else Path(tempfile.mkdtemp(prefix="rphoton_vdiff_suite_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_poses_path = out_dir / "poses_resolved.json"
    resolved_poses_path.write_text(json.dumps(poses, indent=2, ensure_ascii=False), encoding="utf-8")
    cleanup_stale_sockets()

    _, inst_home = resolve_target_instance(pack_id="rphoton", instance=args.instance)
    src_world = Path(args.world).expanduser().resolve() if args.world else None
    tmp_world_name = f"rphoton_vdiff_{os.getpid()}_{int(time.time())}"
    tmp_world_dir = inst_home / "saves" / tmp_world_name

    captured: dict[str, Path] = {}
    client_errors: list[str] = []
    try:
        if src_world is not None:
            if not src_world.is_dir():
                raise SystemExit(f"World save directory not found: {src_world}")
            shutil.copytree(src_world, tmp_world_dir)

        with tempfile.TemporaryDirectory(prefix="rphoton_vdiff_pack_") as tmp:
            pack_copy = Path(tmp) / "rphoton_pack"
            shutil.copytree(Path(args.pack_dir).resolve(), pack_copy)
            manifest_path = pack_copy / "horizon-shaders.toml"
            base_toml = manifest_path.read_text(encoding="utf-8")
            overrides = {
                "profile": f'"{args.profile}"',
                "rt_enabled": "true" if args.rt else "false",
            }
            manifest_path.write_text(patch_manifest_defaults(base_toml, overrides), encoding="utf-8")

            with RPhotonHarness(
                shader_pack=pack_copy,
                instance=args.instance,
                world=tmp_world_name,
                render_distance=args.render_distance,
                width=args.width,
                height=args.height,
                still=True,
                ray_tracing=args.rt,
                keep_world=False,
            ) as h:
                h.hide_hud()
                h.cmd("gamemode spectator @s")
                h.cmd("gamerule advance_time false")
                h.cmd("gamerule advance_weather false")
                h.cmd("gamerule spawn_mobs false")
                h.cmd("gamerule block_drops false")
                h.cmd("gamerule mob_drops false")
                h.cmd("gamerule entity_drops false")
                h.cmd("gamerule random_tick_speed 0")
                h.cmd("gamerule fire_spread_radius_around_player 0")
                h.cmd("weather clear 999999")
                last_weather = "clear"
                last_dim = "overworld"
                last_gamemode = "spectator"
                last_pos: tuple[float, float] | None = None
                had_effects = False
                prev_had_cleanup = False

                for idx, p in enumerate(poses, start=1):
                    name = str(p["name"])
                    dim = str(p.get("dimension") or "overworld").removeprefix("minecraft:")
                    x, y, z = (float(v) for v in p["pos"])
                    yaw, pitch = (float(v) for v in p["rot"])
                    weather = str(p.get("weather") or "clear").lower()
                    gamemode = str(p.get("gamemode") or "spectator").lower()
                    effects = list(p.get("effects") or [])
                    setup_cmds = list(p.get("setup") or [])
                    cleanup_cmds = list(p.get("cleanup") or [])

                    h.cmd("tick unfreeze")
                    if gamemode != last_gamemode:
                        h.cmd(f"gamemode {gamemode} @s")
                        last_gamemode = gamemode
                    if had_effects:
                        h.cmd("effect clear @s")
                        had_effects = False

                    far_move = last_pos is None or math.hypot(x - last_pos[0], z - last_pos[1]) > 32.0
                    dim_changed = dim != last_dim
                    h.cmd(f"execute in minecraft:{dim} run tp @s {x:.4f} {y - 1.62:.4f} {z:.4f} {yaw:.3f} {pitch:.3f}")
                    if dim_changed or far_move:
                        time.sleep(0.6)
                        h.wait_settled(timeout=90)
                        h.wait_ticks(6)
                        last_dim = dim
                    last_pos = (x, z)

                    if p.get("time_ticks") is not None:
                        h.cmd(f"time set {int(p['time_ticks'])}")
                    if weather != last_weather or p.get("rain") is not None:
                        h.cmd(f"weather {weather} 999999")
                        h.cmd("tick sprint 120")
                        time.sleep(0.6)
                        last_weather = weather
                    if effects:
                        for eff in effects:
                            h.cmd(f"effect give @s {eff}")
                        had_effects = True
                    for sc in setup_cmds:
                        h.cmd(str(sc))
                    if setup_cmds:
                        h.cmd(f"tick sprint {int(p.get('setup_wait_ticks', 14))}")
                        h.cmd("kill @e[type=minecraft:item]")
                        h.cmd("tick sprint 40")
                        h.cmd("kill @e[type=minecraft:item]")
                        time.sleep(0.4)
                    elif prev_had_cleanup:
                        h.cmd("tick sprint 40")
                        h.cmd("kill @e[type=minecraft:item]")
                    prev_had_cleanup = False
                    h.cmd("tick freeze")
                    h.wait_ticks(6)

                    h.set_camera_pose(x, y, z, yaw, pitch)
                    h.wait_settled(timeout=90)
                    time.sleep(0.25)
                    png_path = out_dir / "captures" / f"{name}.png"
                    for attempt in range(3):
                        try:
                            h.screenshot_sequence(
                                png_path,
                                frames=int(p.get("frames", 24)),
                                step_ms=float(p.get("step_ms", 50.0)),
                            )
                            break
                        except RuntimeError as exc:
                            if "changed while it ran" in str(exc) and attempt < 2:
                                h.wait_settled(timeout=90)
                                time.sleep(0.4)
                                continue
                            raise
                    captured[name] = png_path
                    print(f"[Horizon {idx}/{len(poses)}] Captured {name}")

                    if cleanup_cmds:
                        h.cmd("tick unfreeze")
                        for cc in cleanup_cmds:
                            h.cmd(str(cc))
                        h.cmd("kill @e[type=minecraft:item]")
                        h.cmd("tick sprint 30")
                        h.wait_ticks(2)
                        h.cmd("tick freeze")
                        prev_had_cleanup = True

                log_txt = h.read_client_log()
                (out_dir / "client_latest.log").write_text(log_txt, encoding="utf-8")
                for ln in log_txt.splitlines():
                    low = ln.lower()
                    if any(tok in low for tok in ("error", "panicked", "refused", "failed")):
                        if not is_benign_client_error(ln):
                            client_errors.append(ln)
    finally:
        shutil.rmtree(tmp_world_dir, ignore_errors=True)

    results: dict[str, dict[str, Any]] = {}
    failed = len(client_errors) > 0
    if client_errors:
        print(f"[FAIL] Client log has {len(client_errors)} error line(s): {client_errors[0]}")

    ref_dir = Path(args.ref_dir).expanduser().resolve() if args.ref_dir else None
    if args.java_instance:
        if src_world is None:
            raise SystemExit("--java-instance requires --world so Java and Horizon use the exact same save.")
        if ref_dir is None:
            ref_dir = out_dir / "java_refs"
        have_all = ref_dir.is_dir() and all((ref_dir / f"{p['name']}.png").is_file() for p in poses)
        if args.fresh_java or not have_all:
            first_png = next(iter(captured.values()))
            cap_w, cap_h = Image.open(first_png).size
            print(f"[JavaOracle] Capturing {len(poses)} pose(s) headlessly at {cap_w}x{cap_h} (RD={args.render_distance})...")
            capture_java_poses(
                instance_dir=Path(args.java_instance),
                world_dir=src_world,
                poses_path=resolved_poses_path,
                out_dir=ref_dir,
                mc_dir=Path(args.mc_dir) if args.mc_dir else None,
                java_bin=args.java,
                javac_bin=args.javac,
                width=cap_w,
                height=cap_h,
                render_distance=args.render_distance,
                shader_profile=args.profile,
                hidden=not args.visible_java,
                timeout_sec=args.java_timeout or None,
            )

    for name, cand_png in captured.items():
        if ref_dir is not None and (ref_dir / f"{name}.png").is_file():
            meta = pose_meta.get(name, {})
            rep = analyze_pair(
                ref_dir / f"{name}.png",
                cand_png,
                out_dir=out_dir / "diffs",
                prefix=f"{name}_",
                thresholds=thresholds,
                name=name,
                category=str(meta.get("category") or ""),
            )
            if meta.get("category"):
                rep["category"] = str(meta["category"])
            if meta.get("description"):
                rep["description"] = str(meta["description"])
            results[name] = rep
            print_pair_summary(name, rep)
            if not rep["passed"]:
                failed = True
        else:
            health = frame_health(load_rgb_u8(cand_png))
            ok = (not health["is_flat"]) and (health["magenta_ratio"] <= thresholds.max_magenta)
            print(f"[{'PASS' if ok else 'FAIL'}] {name} (health only): mean_rgb={health['mean_rgb']} std={health['std_luma']}")
            if not ok:
                failed = True

    if results:
        (out_dir / "report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "report.md").write_text(
            format_markdown_report("RPhoton Visual Parity Suite", results),
            encoding="utf-8",
        )
        write_html_report("RPhoton Visual Parity Suite", results, out_dir / "report.html")
    print(f"[Output] {out_dir}")
    return 1 if failed else 0


def _add_threshold_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max-mean-de", type=float, default=Thresholds.max_mean_de)
    p.add_argument("--max-cell-de", type=float, default=Thresholds.max_cell_de)
    p.add_argument("--max-cell-dy", type=float, default=Thresholds.max_cell_dy)
    p.add_argument("--min-ssim", type=float, default=Thresholds.min_ssim)
    p.add_argument("--max-seam-step", type=float, default=Thresholds.max_seam_step)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RPhoton automated visual diff & Java Photon parity checker.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cmp = sub.add_parser("compare", help="Compare one reference PNG against one candidate PNG.")
    p_cmp.add_argument("reference", type=Path)
    p_cmp.add_argument("candidate", type=Path)
    p_cmp.add_argument("--out-dir", type=Path, default=None)
    _add_threshold_args(p_cmp)

    p_batch = sub.add_parser("batch", help="Compare matching PNG filenames across two directories.")
    p_batch.add_argument("ref_dir", type=Path)
    p_batch.add_argument("cand_dir", type=Path)
    p_batch.add_argument("--out-dir", type=Path, default=None)
    _add_threshold_args(p_batch)

    p_suite = sub.add_parser("suite", help="Capture isolated Horizon poses and compare against Java refs.")
    p_suite.add_argument("--poses", required=True, help="JSON path or 'builtin' for the 50-scene parity suite")
    p_suite.add_argument("--origin", type=int, nargs=3, default=[0, 180, 0], metavar=("X", "Y", "Z"))
    p_suite.add_argument("--cave-y", type=int, default=44)
    p_suite.add_argument("--forest-pose", type=float, nargs=5, default=None, metavar=("X", "Y", "Z", "YAW", "PITCH"))
    p_suite.add_argument("--categories", default=None, help="Comma-separated category filter for poses")
    p_suite.add_argument("--filter", default=None, help="Regex filter on scene name")
    p_suite.add_argument("--world", default=None, help="Optional world save dir to copy into an isolated temp save")
    p_suite.add_argument("--ref-dir", default=None, help="Directory with matching <pose_name>.png reference screenshots")
    p_suite.add_argument("--java-instance", default=None, help="Fabric 26.3 instance dir to auto-capture Java Photon references")
    p_suite.add_argument("--mc-dir", default=None, help="Optional Minecraft root dir (versions/, libraries/, assets/) for --java-instance")
    p_suite.add_argument("--java", default=None, help="Optional JDK 25+ java binary path")
    p_suite.add_argument("--javac", default=None, help="Optional JDK 25+ javac binary path")
    p_suite.add_argument("--java-timeout", type=int, default=0, help="Java oracle timeout in seconds (0 = auto)")
    p_suite.add_argument("--fresh-java", action="store_true", help="Re-capture Java references even if already present in --ref-dir")
    p_suite.add_argument("--visible-java", action="store_true", help="Show Java window instead of hiding it")
    p_suite.add_argument("--pack-dir", default=str(PACK_DIR))
    p_suite.add_argument("--instance", default=None)
    p_suite.add_argument("--profile", default="Ultra", choices=["Low", "Medium", "High", "Ultra"])
    p_suite.add_argument("--rt", action="store_true", help="Enable hardware RT during capture (default: off for Photon parity)")
    p_suite.add_argument("--render-distance", type=int, default=32)
    p_suite.add_argument("--width", type=int, default=1280)
    p_suite.add_argument("--height", type=int, default=720)
    p_suite.add_argument("--out-dir", default=None)
    _add_threshold_args(p_suite)

    args = parser.parse_args(argv)
    thresholds = Thresholds(
        max_mean_de=args.max_mean_de,
        max_cell_de=args.max_cell_de,
        max_cell_dy=args.max_cell_dy,
        min_ssim=args.min_ssim,
        max_seam_step=args.max_seam_step,
    )

    if args.cmd == "compare":
        out_dir = args.out_dir.resolve() if args.out_dir else Path(tempfile.mkdtemp(prefix="rphoton_vdiff_"))
        rep = analyze_pair(args.reference, args.candidate, out_dir=out_dir, thresholds=thresholds)
        name = args.candidate.stem
        print_pair_summary(name, rep)
        (out_dir / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "report.md").write_text(format_markdown_report("RPhoton Visual Diff", {name: rep}), encoding="utf-8")
        write_html_report("RPhoton Visual Diff", {name: rep}, out_dir / "report.html")
        print(f"[Output] {out_dir}")
        return 0 if rep["passed"] else 1

    if args.cmd == "batch":
        ref_dir = args.ref_dir.expanduser().resolve()
        cand_dir = args.cand_dir.expanduser().resolve()
        out_dir = args.out_dir.resolve() if args.out_dir else Path(tempfile.mkdtemp(prefix="rphoton_vdiff_batch_"))
        ref_pngs = sorted(ref_dir.glob("*.png"))
        if not ref_pngs:
            raise SystemExit(f"No .png files found in {ref_dir}")
        results: dict[str, dict[str, Any]] = {}
        failed = False
        for rp in ref_pngs:
            cp = cand_dir / rp.name
            if not cp.is_file():
                print(f"[SKIP] Missing candidate for {rp.name}")
                continue
            rep = analyze_pair(rp, cp, out_dir=out_dir, prefix=f"{rp.stem}_", thresholds=thresholds)
            results[rp.stem] = rep
            print_pair_summary(rp.stem, rep)
            if not rep["passed"]:
                failed = True
        if not results:
            raise SystemExit("No matching PNG filenames found between reference and candidate directories.")
        (out_dir / "report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "report.md").write_text(format_markdown_report("RPhoton Batch Visual Diff", results), encoding="utf-8")
        write_html_report("RPhoton Batch Visual Diff", results, out_dir / "report.html")
        print(f"[Output] {out_dir}")
        return 1 if failed else 0

    return _run_suite(args, thresholds)


if __name__ == "__main__":
    sys.exit(main())
