"""Automated visual parity & regression checker for RPhoton vs Java/original Photon.

Solves the blind spot of global-only SSIM/dE scores (where a matching sky hides
localized bugs in distant forests, grass shadows, or SSRT seams) via three modes:

1. `compare REF CAND`  - Deep single-pair diff: CIEDE2000, 4x4 spatial grid,
   signed luma bias, sharp horizontal/vertical seam detector, diagnostic hints,
   2x2 contact sheet, 3x zoomed worst-cell crop, JSON + Markdown report.
2. `batch REF_DIR CAND_DIR` - Batch compare matching PNGs across two directories.
3. `suite` - Isolated Horizon capture on a copied save or seeded world using a
   poses JSON file, comparing against Java Photon reference PNGs (or baseline)
   plus automatic client-log & frame-health verification.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from tools.build.package import PACK_DIR, resolve_target_instance
from tools.e2e.metrics import compute_ssim, delta_e_2000, frame_health, load_rgb_u8
from tools.e2e.rphoton_harness import RPhotonHarness, cleanup_stale_sockets
from tools.e2e.test_profiles import patch_manifest_defaults


@dataclass(frozen=True)
class Thresholds:
    max_mean_de: float = 5.0
    max_cell_de: float = 9.0
    max_cell_dy: float = 6.5
    min_ssim: float = 0.78
    max_seam_step: float = 8.0
    max_magenta: float = 0.005


def _luma(rgb_f: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb_f[..., 0] + 0.7152 * rgb_f[..., 1] + 0.0722 * rgb_f[..., 2]


def detect_seams(dy_map: np.ndarray) -> dict[str, Any]:
    """Detect unnatural sharp full-width horizontal or full-height vertical steps in signed luma diff.

    Catches screen-space artifacts such as grazing SSRT self-intersection bands or sharp
    shadow/RT fade cutoffs across open terrain without triggering on isolated grass tufts.
    """
    h, w = dy_map.shape
    # Row-median suppresses isolated foliage/objects and exposes continuous horizontal bands.
    row_med = np.median(dy_map, axis=1)
    row_grad = np.abs(np.diff(row_med))
    # Ignore 4px border margin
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


def _build_hints(
    cells: list[dict[str, Any]],
    seams: dict[str, Any],
    cand_health: dict[str, Any],
    thresholds: Thresholds,
) -> list[str]:
    hints: list[str] = []
    if cand_health["is_flat"]:
        hints.append("Кадр плоский (std_luma < 1.0): возможен сбой рендера или пустая текстура.")
    if cand_health["magenta_ratio"] > thresholds.max_magenta:
        hints.append(f"Обнаружены magenta-пиксели ({cand_health['magenta_ratio']:.4f}): ошибка шейдера/текстуры.")

    sky_cells = [c for c in cells if c["row"] <= 1]
    terrain_cells = [c for c in cells if c["row"] >= 2]
    max_sky_dy = max((abs(c["dy_mean"]) for c in sky_cells), default=0.0)
    max_ter_pos = max((c["dy_mean"] for c in terrain_cells), default=0.0)
    min_ter_neg = min((c["dy_mean"] for c in terrain_cells), default=0.0)

    if max_sky_dy > thresholds.max_cell_dy:
        hints.append("Расхождение в верхней половине (небо/облака/виньетка): проверь время суток, облака или vignette.")
    if max_ter_pos > thresholds.max_cell_dy:
        hints.append(
            f"Нижняя половина пересвечена (до +{max_ter_pos:.1f} Y): проверь SHADOW_SSRT, sss_depth, sheen или альфа-тест теней."
        )
    if min_ter_neg < -thresholds.max_cell_dy:
        hints.append(
            f"Нижняя половина темнее эталона (до {min_ter_neg:.1f} Y): проверь solid_materials, перетемнение теней или контровой SSRT."
        )
    if seams["horizontal_max_step"] >= thresholds.max_seam_step:
        hints.append(
            f"Резкий горизонтальный шов на строке y={seams['horizontal_row']} ({seams['horizontal_frac']:.2%}, "
            f"скачок {seams['horizontal_max_step']:.1f} Y): проверь SSRT normal_bias или границу shadow_distance/ray_distance."
        )
    if seams["vertical_max_step"] >= thresholds.max_seam_step:
        hints.append(
            f"Резкий вертикальный шов на столбце x={seams['vertical_col']} ({seams['vertical_frac']:.2%}, "
            f"скачок {seams['vertical_max_step']:.1f} Y)."
        )
    return hints


def _save_visuals(
    ref_u8: np.ndarray,
    cand_u8: np.ndarray,
    de_map: np.ndarray,
    dy_map: np.ndarray,
    worst_cell: dict[str, Any],
    out_dir: Path,
    prefix: str,
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w, _ = ref_u8.shape

    # Signed luma heatmap: red = candidate brighter, blue = candidate darker, dark green = match
    signed_vis = np.zeros_like(ref_u8)
    signed_vis[..., 0] = np.clip(dy_map * 3.0, 0, 255).astype(np.uint8)
    signed_vis[..., 2] = np.clip(-dy_map * 3.0, 0, 255).astype(np.uint8)
    signed_vis[..., 1] = np.clip(64.0 - np.abs(dy_map) * 2.0, 0, 64).astype(np.uint8)

    de_u8 = np.clip(de_map * (255.0 / 25.0), 0, 255).astype(np.uint8)
    de_heat = cv2.cvtColor(cv2.applyColorMap(de_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

    # Mark worst cell on candidate and heatmaps
    x0, y0, x1, y1 = worst_cell["box"]
    cand_box = cand_u8.copy()
    cv2.rectangle(cand_box, (x0, y0), (x1 - 1, y1 - 1), (255, 40, 255), 3)
    cv2.rectangle(signed_vis, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 0), 3)

    # Downscale contact sheet panels to <= 960px wide so PNG stays lightweight
    scale = min(1.0, 960.0 / max(w, 1))
    pw, ph = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    panels = [
        cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA)
        for img in (ref_u8, cand_box, signed_vis, de_heat)
    ]
    sheet = np.vstack([np.hstack([panels[0], panels[1]]), np.hstack([panels[2], panels[3]])])
    sheet_path = out_dir / f"{prefix}contact_sheet.png"
    Image.fromarray(sheet, mode="RGB").save(sheet_path, format="PNG", compress_level=3)

    # 2x-3x zoomed side-by-side crop of the worst cell
    crop_ref = ref_u8[y0:y1, x0:x1]
    crop_cand = cand_u8[y0:y1, x0:x1]
    zoom = 2 if (x1 - x0) >= 360 else 3
    zw, zh = (x1 - x0) * zoom, (y1 - y0) * zoom
    z_ref = cv2.resize(crop_ref, (zw, zh), interpolation=cv2.INTER_NEAREST)
    z_cand = cv2.resize(crop_cand, (zw, zh), interpolation=cv2.INTER_NEAREST)
    sep = np.full((zh, 6, 3), [255, 0, 255], dtype=np.uint8)
    zoom_img = np.hstack([z_ref, sep, z_cand])
    zoom_path = out_dir / f"{prefix}worst_cell_zoom.png"
    Image.fromarray(zoom_img, mode="RGB").save(zoom_path, format="PNG", compress_level=3)

    return {"contact_sheet": str(sheet_path), "worst_cell_zoom": str(zoom_path)}


def analyze_pair(
    ref_path: Path,
    cand_path: Path,
    *,
    out_dir: Path | None = None,
    prefix: str = "",
    thresholds: Thresholds = Thresholds(),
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

    hints = _build_hints(cells, seams, cand_health, thresholds)
    visuals: dict[str, str] = {}
    if out_dir is not None:
        visuals = _save_visuals(ref_u8, cand_u8, de_map, dy_map, worst_cell, out_dir, prefix)

    return {
        "reference": str(ref_path),
        "candidate": str(cand_path),
        "resized_candidate": resized,
        "passed": len(failures) == 0,
        "failures": failures,
        "hints": hints,
        "global": {
            "ssim": round(ssim, 5),
            "psnr_db": round(psnr, 2),
            "mae_255": round(float(abs_diff.mean()), 2),
            "de_mean": round(mean_de, 2),
            "de_median": round(float(np.median(de_map)), 2),
            "de_p90": round(float(np.percentile(de_map, 90)), 2),
            "de_p95": round(float(np.percentile(de_map, 95)), 2),
            "dy_mean": round(float(dy_map.mean()), 2),
            "channel_bias_rgb": [round(float((cand_f[..., i] - ref_f[..., i]).mean()), 2) for i in range(3)],
            "ref_rgb": [round(float(ref_f[..., i].mean()), 1) for i in range(3)],
            "cand_rgb": [round(float(cand_f[..., i].mean()), 1) for i in range(3)],
        },
        "max_cell_de": round(max_cell_de, 2),
        "max_cell_abs_dy": round(max_cell_dy, 2),
        "worst_cell": worst_cell,
        "grid_4x4": cells,
        "seams": seams,
        "ref_health": ref_health,
        "cand_health": cand_health,
        "visuals": visuals,
    }


def format_markdown_report(title: str, results: dict[str, dict[str, Any]]) -> str:
    """Render concise Markdown summary table for one or more analyzed image pairs."""
    lines = [f"# {title}", ""]
    lines.append("| Сцена | Статус | SSIM | mean ΔE | median ΔE | max cell ΔE | max \\|dY\\| | Худший сектор | Шов H/V |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |")
    for name, r in results.items():
        g = r["global"]
        wc = r["worst_cell"]
        sm = r["seams"]
        st = "PASS" if r["passed"] else "FAIL"
        lines.append(
            f"| `{name}` | **{st}** | {g['ssim']:.4f} | {g['de_mean']:.2f} | {g['de_median']:.2f} | "
            f"{r['max_cell_de']:.2f} | {r['max_cell_abs_dy']:.1f} | "
            f"`[{wc['row']},{wc['col']}]` (dY {wc['dy_mean']:+.1f}) | "
            f"{sm['horizontal_max_step']:.1f} / {sm['vertical_max_step']:.1f} |"
        )
    lines.append("")
    for name, r in results.items():
        lines.append(f"## Сцена `{name}`")
        if r["failures"]:
            lines.append("- **Нарушения порогов:** " + "; ".join(r["failures"]))
        if r["hints"]:
            for h in r["hints"]:
                lines.append(f"- **Подсказка:** {h}")
        if r["visuals"]:
            lines.append(
                f"- **Визуализация:** `contact_sheet` = `{r['visuals']['contact_sheet']}`, "
                f"`worst_cell_zoom` = `{r['visuals']['worst_cell_zoom']}`"
            )
        lines.append("")
    return "\n".join(lines)


def _print_pair_summary(name: str, r: dict[str, Any]) -> None:
    g = r["global"]
    wc = r["worst_cell"]
    sm = r["seams"]
    tag = "PASS" if r["passed"] else "FAIL"
    print(
        f"[{tag}] {name}: SSIM={g['ssim']:.4f} mean_dE={g['de_mean']:.2f} med_dE={g['de_median']:.2f} "
        f"max_cell_dE={r['max_cell_de']:.2f} max_|dY|={r['max_cell_abs_dy']:.1f} "
        f"worst=[{wc['row']},{wc['col']}](dY={wc['dy_mean']:+.1f}) "
        f"seam_H/V={sm['horizontal_max_step']:.1f}/{sm['vertical_max_step']:.1f}"
    )
    for f in r["failures"]:
        print(f"    FAIL: {f}")
    for h in r["hints"]:
        print(f"    HINT: {h}")


def _run_suite(args: argparse.Namespace, thresholds: Thresholds) -> int:
    """Capture poses in an isolated Horizon session (temp copy of world) and verify parity."""
    poses_spec = json.loads(Path(args.poses).read_text(encoding="utf-8"))
    poses: list[dict[str, Any]] = poses_spec if isinstance(poses_spec, list) else poses_spec["poses"]
    if not poses:
        raise SystemExit("Poses JSON contains no poses.")

    out_dir = Path(args.out_dir).resolve() if args.out_dir else Path(tempfile.mkdtemp(prefix="rphoton_vdiff_suite_"))
    out_dir.mkdir(parents=True, exist_ok=True)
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
                h.cmd("gamerule doDaylightCycle false")
                h.cmd("weather clear 999999")
                for p in poses:
                    name = str(p["name"])
                    if p.get("time_ticks") is not None:
                        h.cmd(f"time set {int(p['time_ticks'])}")
                    if p.get("weather"):
                        h.cmd(f"weather {p['weather']} 999999")
                    x, y, z = p["pos"]
                    yaw, pitch = p["rot"]
                    h.set_camera_pose(float(x), float(y), float(z), float(yaw), float(pitch))
                    h.wait_settled(timeout=90)
                    png_path = out_dir / "captures" / f"{name}.png"
                    h.screenshot_sequence(
                        png_path,
                        frames=int(p.get("frames", 32)),
                        step_ms=float(p.get("step_ms", 50.0)),
                    )
                    captured[name] = png_path

                log_txt = h.read_client_log()
                (out_dir / "client_latest.log").write_text(log_txt, encoding="utf-8")
                for ln in log_txt.splitlines():
                    low = ln.lower()
                    if any(tok in low for tok in ("error", "panicked", "refused", "failed")):
                        client_errors.append(ln)
    finally:
        shutil.rmtree(tmp_world_dir, ignore_errors=True)

    results: dict[str, dict[str, Any]] = {}
    failed = len(client_errors) > 0
    if client_errors:
        print(f"[FAIL] Client log has {len(client_errors)} error line(s): {client_errors[0]}")

    ref_dir = Path(args.ref_dir).expanduser().resolve() if args.ref_dir else None
    for name, cand_png in captured.items():
        if ref_dir is not None and (ref_dir / f"{name}.png").is_file():
            rep = analyze_pair(
                ref_dir / f"{name}.png",
                cand_png,
                out_dir=out_dir / "diffs",
                prefix=f"{name}_",
                thresholds=thresholds,
            )
            results[name] = rep
            _print_pair_summary(name, rep)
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
    p_suite.add_argument("--poses", required=True, help="JSON file listing camera poses and time_ticks")
    p_suite.add_argument("--world", default=None, help="Optional world save dir to copy into an isolated temp save")
    p_suite.add_argument("--ref-dir", default=None, help="Directory with matching <pose_name>.png reference screenshots")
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
        _print_pair_summary(name, rep)
        (out_dir / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "report.md").write_text(format_markdown_report("RPhoton Visual Diff", {name: rep}), encoding="utf-8")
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
            _print_pair_summary(rp.stem, rep)
            if not rep["passed"]:
                failed = True
        if not results:
            raise SystemExit("No matching PNG filenames found between reference and candidate directories.")
        (out_dir / "report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "report.md").write_text(format_markdown_report("RPhoton Batch Visual Diff", results), encoding="utf-8")
        print(f"[Output] {out_dir}")
        return 1 if failed else 0

    return _run_suite(args, thresholds)


if __name__ == "__main__":
    sys.exit(main())
