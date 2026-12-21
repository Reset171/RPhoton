"""Reporting, thresholds, diagnostic hints, and annotated contact sheets for visual_diff."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Thresholds:
    max_mean_de: float = 5.0
    max_cell_de: float = 9.0
    max_cell_dy: float = 6.5
    min_ssim: float = 0.78
    max_seam_step: float = 8.0
    max_magenta: float = 0.005


def _draw_label(img: np.ndarray, text: str, x: int = 8, y: int = 8) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, min(0.7, img.shape[1] / 1600.0))
    thick = 1
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    pad = 5
    x1, y1 = min(img.shape[1] - 1, x + tw + pad * 2), min(img.shape[0] - 1, y + th + base + pad * 2)
    overlay = img[y:y1, x:x1].astype(np.float32) * 0.25
    img[y:y1, x:x1] = overlay.astype(np.uint8)
    cv2.putText(img, text, (x + pad, y + th + pad), font, scale, (245, 245, 245), thick, cv2.LINE_AA)


def build_hints(
    cells: list[dict[str, Any]],
    seams: dict[str, Any],
    cand_health: dict[str, Any],
    thresholds: Thresholds,
    *,
    category: str = "",
    global_metrics: dict[str, Any] | None = None,
) -> list[str]:
    hints: list[str] = []
    if cand_health["is_flat"]:
        hints.append("Кадр плоский (std_luma < 1.0): возможен сбой рендера или пустая текстура.")
    if cand_health["magenta_ratio"] > thresholds.max_magenta:
        hints.append(f"Обнаружены magenta-пиксели ({cand_health['magenta_ratio']:.4f}): ошибка шейдера/текстуры.")

    g = global_metrics or {}
    de_mean = float(g.get("de_mean", 0.0))
    de_med = float(g.get("de_median", 0.0))
    dy_mean = float(g.get("dy_mean", 0.0))
    out_pct = float(g.get("outlier_area_pct", 0.0))

    if de_mean > thresholds.max_mean_de and abs(dy_mean) < 6.0:
        if category in ("lights", "translucent"):
            hints.append("Цветовой сдвиг или обесцвечивание при близкой яркости: проверь [[lights]], тинт и Rec.2020.")
        else:
            hints.append("Заметный цветовой сдвиг при близкой средней яркости: проверь оттенки, туман или баланс белого.")
    if abs(dy_mean) >= 8.0:
        direction = "светлее" if dy_mean > 0 else "темнее"
        hints.append(f"Глобальная экспозиция {direction} эталона ({dy_mean:+.1f} Y): проверь свет, auto-exposure или ambient.")
    if de_med < 2.0 and out_pct < 3.0 and max((c["de_mean"] for c in cells), default=0.0) > thresholds.max_cell_de:
        hints.append(f"Локальный шум или края (med ΔE={de_med:.2f}, >10ΔE={out_pct:.1f}%): проверь частицы, траву или силуэты.")

    sky_cells = [c for c in cells if c["row"] <= 1]
    terrain_cells = [c for c in cells if c["row"] >= 2]
    max_sky_dy = max((abs(c["dy_mean"]) for c in sky_cells), default=0.0)
    max_ter_pos = max((c["dy_mean"] for c in terrain_cells), default=0.0)
    min_ter_neg = min((c["dy_mean"] for c in terrain_cells), default=0.0)

    if category == "lights":
        if max_ter_pos > thresholds.max_cell_dy:
            hints.append(f"Ближняя подсветка блоков ярче эталона (до +{max_ter_pos:.1f} Y): проверь BLOCKLIGHT_SCALE и спад света.")
        if min_ter_neg < -thresholds.max_cell_dy:
            hints.append(f"Ближняя подсветка блоков темнее эталона (до {min_ter_neg:.1f} Y): проверь [[lights]] и смешивание света.")
    elif category == "dimensions":
        if max_sky_dy > thresholds.max_cell_dy or max(abs(max_ter_pos), abs(min_ter_neg)) > thresholds.max_cell_dy:
            hints.append("Расхождение в измерении: проверь fog/ambient Незера или Энда и свечение лавы/кристалла.")
    elif category == "water":
        if max(abs(max_ter_pos), abs(min_ter_neg)) > thresholds.max_cell_dy:
            hints.append("Расхождение на воде/под водой: проверь поглощение, каустику, подводный VL-туман и фазу волн.")
    elif category == "entities":
        if max(abs(max_ter_pos), abs(min_ter_neg)) > thresholds.max_cell_dy:
            hints.append("Расхождение на сущностях/частицах: проверь [[particle_lights]], entity_materials и огонь.")
    else:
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
            f"скачок {seams['horizontal_max_step']:.1f} Y)."
        )
    if seams["vertical_max_step"] >= thresholds.max_seam_step:
        hints.append(
            f"Резкий вертикальный шов на столбце x={seams['vertical_col']} ({seams['vertical_frac']:.2%}, "
            f"скачок {seams['vertical_max_step']:.1f} Y)."
        )
    return hints


def save_visuals(
    ref_u8: np.ndarray,
    cand_u8: np.ndarray,
    de_map: np.ndarray,
    dy_map: np.ndarray,
    worst_cell: dict[str, Any],
    out_dir: Path,
    prefix: str,
    *,
    flip_map: np.ndarray | None = None,
    label: str = "",
    summary_line: str = "",
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w, _ = ref_u8.shape

    signed_vis = np.zeros_like(ref_u8)
    signed_vis[..., 0] = np.clip(dy_map * 3.0, 0, 255).astype(np.uint8)
    signed_vis[..., 2] = np.clip(-dy_map * 3.0, 0, 255).astype(np.uint8)
    signed_vis[..., 1] = np.clip(64.0 - np.abs(dy_map) * 2.0, 0, 64).astype(np.uint8)

    if flip_map is not None:
        heat_src = np.clip(flip_map * 255.0, 0, 255).astype(np.uint8)
        heat_title = "[4] Perceptual Error (FLIP)"
    else:
        heat_src = np.clip(de_map * (255.0 / 25.0), 0, 255).astype(np.uint8)
        heat_title = "[4] Delta-E 2000 (0..25)"
    heat_vis = cv2.cvtColor(cv2.applyColorMap(heat_src, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

    x0, y0, x1, y1 = worst_cell["box"]
    cand_box = cand_u8.copy()
    cv2.rectangle(cand_box, (x0, y0), (x1 - 1, y1 - 1), (255, 40, 255), 3)
    cv2.rectangle(signed_vis, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 0), 3)

    scale = min(1.0, 960.0 / max(w, 1))
    pw, ph = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    panels = [
        cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA)
        for img in (ref_u8, cand_box, signed_vis, heat_vis)
    ]
    _draw_label(panels[0], "[1] Java Photon (ref)")
    _draw_label(panels[1], f"[2] RPhoton (cand) | worst [{worst_cell['row']},{worst_cell['col']}]")
    _draw_label(panels[2], "[3] Signed Luma dY (Red=+ / Blue=-)")
    _draw_label(panels[3], heat_title)

    sheet = np.vstack([np.hstack([panels[0], panels[1]]), np.hstack([panels[2], panels[3]])])
    if summary_line or label:
        bar_h = 36
        bar = np.full((bar_h, sheet.shape[1], 3), 24, dtype=np.uint8)
        txt = summary_line or label
        cv2.putText(bar, txt[:180], (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (238, 238, 238), 1, cv2.LINE_AA)
        sheet = np.vstack([sheet, bar])

    sheet_path = out_dir / f"{prefix}contact_sheet.png"
    Image.fromarray(sheet, mode="RGB").save(sheet_path, format="PNG", compress_level=3)

    crop_ref = ref_u8[y0:y1, x0:x1]
    crop_cand = cand_u8[y0:y1, x0:x1]
    zoom = 2 if (x1 - x0) >= 360 else 3
    zw, zh = (x1 - x0) * zoom, (y1 - y0) * zoom
    z_ref = cv2.resize(crop_ref, (zw, zh), interpolation=cv2.INTER_NEAREST)
    z_cand = cv2.resize(crop_cand, (zw, zh), interpolation=cv2.INTER_NEAREST)
    _draw_label(z_ref, "Java Photon (ref)")
    _draw_label(z_cand, "RPhoton (cand)")
    sep = np.full((zh, 6, 3), [255, 0, 255], dtype=np.uint8)
    zoom_img = np.hstack([z_ref, sep, z_cand])
    zoom_path = out_dir / f"{prefix}worst_cell_zoom.png"
    Image.fromarray(zoom_img, mode="RGB").save(zoom_path, format="PNG", compress_level=3)

    return {"contact_sheet": str(sheet_path), "worst_cell_zoom": str(zoom_path)}


def print_pair_summary(name: str, r: dict[str, Any]) -> None:
    g = r["global"]
    wc = r["worst_cell"]
    sm = r["seams"]
    tag = "PASS" if r["passed"] else "FAIL"
    cat = f" [{r['category']}]" if r.get("category") else ""
    flip_s = f" FLIP={g['flip_mean']:.3f}" if "flip_mean" in g else ""
    area_s = f" >10dE={g['outlier_area_pct']:.1f}%" if "outlier_area_pct" in g else ""
    print(
        f"[{tag}]{cat} {name}: SSIM={g['ssim']:.4f}{flip_s} mean_dE={g['de_mean']:.2f} med_dE={g['de_median']:.2f}"
        f"{area_s} max_cell_dE={r['max_cell_de']:.2f} max_|dY|={r['max_cell_abs_dy']:.1f} "
        f"worst=[{wc['row']},{wc['col']}](dY={wc['dy_mean']:+.1f}) "
        f"seam_H/V={sm['horizontal_max_step']:.1f}/{sm['vertical_max_step']:.1f}"
    )
    for f in r["failures"]:
        print(f"    FAIL: {f}")
    for h in r["hints"]:
        print(f"    HINT: {h}")


def format_markdown_report(title: str, results: dict[str, dict[str, Any]]) -> str:
    """Render concise Markdown summary with overall stats, categories, FLIP, and worst-first ranking."""
    lines = [f"# {title}", ""]
    if not results:
        lines.append("Нет проанализированных пар изображений.")
        return "\n".join(lines)

    ordered = sorted(
        results.items(),
        key=lambda kv: (kv[1]["max_cell_de"], kv[1]["global"]["de_mean"], -kv[1]["global"]["ssim"]),
        reverse=True,
    )
    total = len(ordered)
    passed = sum(1 for _, r in ordered if r["passed"])
    failed = total - passed
    avg_ssim = sum(r["global"]["ssim"] for _, r in ordered) / total
    avg_de = sum(r["global"]["de_mean"] for _, r in ordered) / total
    avg_flip = sum(float(r["global"].get("flip_mean", 0.0)) for _, r in ordered) / total
    worst_name, worst_rep = ordered[0]

    lines.extend([
        f"- Всего сцен: **{total}** (PASS: **{passed}**, FAIL: **{failed}**)",
        f"- Средний `SSIM`: **{avg_ssim:.4f}**, средний `FLIP`: **{avg_flip:.4f}**, средний `mean ΔE`: **{avg_de:.2f}**",
        f"- Худшая сцена: `{worst_name}` (`max cell ΔE` = **{worst_rep['max_cell_de']:.2f}**, `mean ΔE` = **{worst_rep['global']['de_mean']:.2f}**)",
        "- Интерактивный отчёт со шторкой сравнения: `report.html` (рядом с этим файлом)",
        "",
    ])

    has_categories = any(r.get("category") for _, r in ordered)
    if has_categories:
        by_cat: dict[str, list[dict[str, Any]]] = {}
        for _, r in ordered:
            cat = str(r.get("category") or "uncategorized")
            by_cat.setdefault(cat, []).append(r)
        lines.extend([
            "## Сводка по категориям",
            "",
            "| Категория | Сцен | PASS | FAIL | avg SSIM | avg FLIP | avg mean ΔE | worst cell ΔE |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        cat_rows = sorted(
            by_cat.items(),
            key=lambda kv: max(x["max_cell_de"] for x in kv[1]),
            reverse=True,
        )
        for cat, items in cat_rows:
            n = len(items)
            ok = sum(1 for x in items if x["passed"])
            c_ssim = sum(x["global"]["ssim"] for x in items) / n
            c_flip = sum(float(x["global"].get("flip_mean", 0.0)) for x in items) / n
            c_de = sum(x["global"]["de_mean"] for x in items) / n
            c_worst = max(x["max_cell_de"] for x in items)
            lines.append(f"| `{cat}` | {n} | {ok} | {n - ok} | {c_ssim:.4f} | {c_flip:.4f} | {c_de:.2f} | {c_worst:.2f} |")
        lines.append("")

    lines.extend([
        "## Сцены (от худшей к лучшей)",
        "",
        "| Сцена | Категория | Статус | SSIM | FLIP | mean ΔE | median ΔE | >10ΔE % | max cell ΔE | max \\|dY\\| | Худший сектор | Шов H/V |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ])
    for name, r in ordered:
        g = r["global"]
        wc = r["worst_cell"]
        sm = r["seams"]
        st = "PASS" if r["passed"] else "FAIL"
        cat = str(r.get("category") or "")
        flip_v = float(g.get("flip_mean", 0.0))
        out_v = float(g.get("outlier_area_pct", 0.0))
        lines.append(
            f"| `{name}` | `{cat}` | **{st}** | {g['ssim']:.4f} | {flip_v:.4f} | {g['de_mean']:.2f} | {g['de_median']:.2f} | "
            f"{out_v:.1f}% | {r['max_cell_de']:.2f} | {r['max_cell_abs_dy']:.1f} | "
            f"`[{wc['row']},{wc['col']}]` (dY {wc['dy_mean']:+.1f}) | "
            f"{sm['horizontal_max_step']:.1f} / {sm['vertical_max_step']:.1f} |"
        )
    lines.append("")

    detail_items = [(n, r) for n, r in ordered if r["failures"] or r["hints"]]
    if detail_items:
        lines.extend(["## Детали расхождений", ""])
        for name, r in detail_items:
            lines.append(f"### `{name}`")
            if r.get("description"):
                lines.append(f"- **Описание:** {r['description']}")
            if r["failures"]:
                lines.append("- **Нарушения порогов:** " + "; ".join(r["failures"]))
            for h in r["hints"]:
                lines.append(f"- **Подсказка:** {h}")
            if r["visuals"]:
                lines.append(
                    f"- **Визуализация:** `contact_sheet` = `{r['visuals']['contact_sheet']}`, "
                    f"`worst_cell_zoom` = `{r['visuals']['worst_cell_zoom']}`"
                )
            lines.append("")

    vis_items = [(n, r) for n, r in ordered if r["visuals"]]
    if vis_items:
        lines.extend(["## Файлы контакт-листов", ""])
        for name, r in vis_items:
            lines.append(f"- `{name}`: `{r['visuals']['contact_sheet']}`")
        lines.append("")
    return "\n".join(lines)
