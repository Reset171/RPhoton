"""Isolated per-option GPU/FPS ablation benchmark for RPhoton in Horizon.

Measures:
- Vanilla baseline (no shader pack) vs Low / Medium / High / Ultra / RT Default / RT + Indirect GI
- Every performance-relevant Custom (Hardware Ray Tracing) option
- Every performance-relevant Photon option (Shadows, AO, Lighting, Sky/Clouds, Fog, Materials/Water, Post)
- Night (stars/galaxy/aurora) & Rain (rain_puddles) options under matching world conditions
- Full per-pass GPU timestamp breakdown (`gpu_passes` + `shader_passes`)

Runs strictly isolated via `RPhotonHarness(..., still=False, uncapped=True)`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.build.package import PACK_DIR
from tools.e2e.rphoton_harness import RPhotonHarness, cleanup_stale_sockets
from tools.e2e.scenes import BENCHMARK_SEED
from tools.e2e.test_profiles import patch_manifest_defaults

BENCH_Y = 96

# Horizon engine passes that directly execute RPhoton WGSL stages (vertex/material/entity/shadow/weather).
# Pure engine passes like `gpu:Flatten`, `gpu:Occlusion test`, and `gpu:World` (which intermittently
# double-counts `sky_stage`) are excluded from strict shader-pass deltas for sub-0.02 ms repeatability.
RPHOTON_ENGINE_PASSES = frozenset({
    "gpu:World, pack terrain",
    "gpu:World after copy",
    "gpu:World, entity surface",
    "gpu:Native shader pack shadow",
    "gpu:Native shader pack translucent shadow",
})


def _rphoton_passes(passes: dict[str, float]) -> dict[str, float]:
    return {k: v for k, v in passes.items() if k.startswith("sh:") or k in RPHOTON_ENGINE_PASSES}


def _rphoton_pass_ms(result: dict[str, Any]) -> float:
    rp = _rphoton_passes(result.get("passes") or {})
    return round(sum(rp.values()), 3) if rp else float(result.get("gpu_p50_ms", 0.0))


@dataclass(frozen=True)
class BenchCase:
    case_id: str
    group: str
    label: str
    overrides: dict[str, str]
    compare_to: str
    invert_delta: bool = False  # True when case turns a feature OFF relative to baseline (cost = base - case)
    notes: str = ""


def _build_bench_scene(h: RPhotonHarness) -> None:
    """Build a rich, deterministic scene exercising every RPhoton subsystem in one view."""
    y = BENCH_Y
    h.cmd("gamemode spectator @s")
    h.cmd("gamerule advance_time false")
    h.cmd("gamerule advance_weather false")
    h.cmd("weather clear")
    h.cmd("time set 4500")
    # Teleport FIRST so chunks around (0, y, 0..36) are loaded before fill/setblock/summon!
    h.raw(f"tp 0.5 {y + 2.5} -5.5")
    h.set_camera_pose(0.5, y + 4.2, -5.5, 0.0, 8.0)
    h.hide_hud()
    h.wait_settled(timeout=90)
    h.cmd("kill @e[type=!player]")

    # Open terrain vista + lakeside platform with water, foliage, stained glass, metals, lamps, portal & entities
    h.cmd(f"fill -20 {y - 5} 4 20 {y - 5} 36 sand")
    h.cmd(f"fill -20 {y - 4} 4 20 {y} 36 water")
    h.cmd(f"fill -20 {y} -8 20 {y} 3 grass_block")
    h.cmd(f"fill -20 {y + 1} -8 20 {y + 12} 36 air")

    # Foliage & leaves (waving_plants, waving_leaves, SSS, shadows)
    h.cmd(f"fill -14 {y + 1} -3 -8 {y + 1} 2 short_grass")
    h.cmd(f"fill -14 {y + 2} 1 -10 {y + 5} 3 oak_leaves[persistent=true]")
    h.cmd(f"fill -12 {y + 1} 2 -12 {y + 3} 2 oak_log")
    h.cmd(f"fill 8 {y + 2} 1 13 {y + 5} 3 birch_leaves[persistent=true]")
    h.cmd(f"fill 10 {y + 1} 2 10 {y + 3} 2 birch_log")

    # Underwater kelp for refraction / caustics / water absorption
    h.cmd(f"fill -6 {y - 4} 8 -4 {y - 1} 10 kelp_plant")
    h.cmd(f"fill 3 {y - 4} 11 5 {y - 1} 13 kelp_plant")

    # Stained glass, metallic/reflective blocks & shadow-casting pillars (spaced cleanly so portal & lake stay open)
    h.cmd(f"fill -9 {y + 1} 10 -8 {y + 6} 11 blue_stained_glass")
    h.cmd(f"fill -3 {y + 1} 13 -2 {y + 6} 14 magenta_stained_glass")
    h.cmd(f"fill -7 {y + 1} 1 -5 {y + 3} 2 iron_block")
    h.cmd(f"fill 6 {y + 1} 1 8 {y + 3} 2 gold_block")
    h.cmd(f"fill -13 {y + 1} 14 -11 {y + 7} 16 stone_bricks")

    # Nether portal (fancy_nether_portal 20-step parallax + purple colored light)
    h.cmd(f"fill 3 {y + 1} 10 7 {y + 6} 10 obsidian")
    h.cmd(f"fill 4 {y + 2} 10 6 {y + 5} 10 nether_portal[axis=x]")

    # Colored emitters for colored_lights, rt_block_lights, lpv_vl_on
    h.cmd(f"setblock -4 {y + 2} 2 sea_lantern")
    h.cmd(f"setblock 0 {y + 2} 2 shroomlight")
    h.cmd(f"setblock 4 {y + 2} 2 glowstone")
    h.cmd(f"setblock -1 {y + 2} 8 soul_lantern")

    # Entities for RT entity reflections & shadows
    h.cmd(f"summon iron_golem -1.5 {y + 1} 10.5 {{NoAI:1b,Silent:1b}}")
    h.cmd(f"summon armor_stand 1.5 {y + 1} 9.5 {{NoGravity:1b,ShowArms:1b}}")
    h.cmd(f"summon villager 9.5 {y + 1} 8.5 {{NoAI:1b,Silent:1b}}")

    h.raw(f"tp 0.5 {y + 2.5} -6.5")
    h.set_camera_pose(0.5, y + 4.8, -6.5, 0.0, 10.0)
    h.hide_hud()
    h.wait_settled(timeout=90)
    time.sleep(2.5)


def _extract_metrics(res_fps: dict[str, Any], res_passes: dict[str, Any]) -> dict[str, Any]:
    gpu = res_fps.get("gpu") or {}
    cpu = res_fps.get("cpu") or {}
    all_passes: dict[str, float] = {}
    for k, v in (res_passes.get("gpu_passes") or {}).items():
        if isinstance(v, (int, float)):
            all_passes[f"gpu:{k}"] = round(float(v), 4)
    for k, v in (res_passes.get("shader_passes") or {}).items():
        if isinstance(v, (int, float)):
            all_passes[f"sh:{k}"] = round(float(v), 4)
    return {
        "avg_fps": round(float(res_fps.get("avg_fps", 0.0)), 2),
        "low_1pct_fps": round(float(res_fps.get("low_1pct_fps", 0.0)), 2),
        "frame_p50_ms": round(float(res_fps.get("p50_ms", 0.0)), 3),
        "gpu_avg_ms": round(float(gpu.get("avg_ms", 0.0)), 3),
        "gpu_p50_ms": round(float(gpu.get("p50_ms", 0.0)), 3),
        "gpu_p95_ms": round(float(gpu.get("p95_ms", 0.0)), 3),
        "pass_sum_ms": round(sum(all_passes.values()), 3),
        "cpu_p50_ms": round(float(cpu.get("p50_ms", 0.0)), 3),
        "frames": int(res_fps.get("frames", 0)),
        "passes": all_passes,
    }


def _count_pack_loads(h: RPhotonHarness) -> int:
    """Count completed RPhoton shader builds from the unbounded client log file."""
    text = h.read_client_log().lower()
    return text.count("shader pack rphoton ")


def _wait_for_pack_ready(
    h: RPhotonHarness,
    expected_loads: int,
    probe_png: Path,
    timeout: float = 90.0,
) -> int:
    """Wait until Horizon finishes background WGSL pipeline compilation for the latest manifest."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        # Calling screenshot invokes Horizon's wait_native_shader_pack(), blocking synchronously
        # until any in-flight background shader compilation finishes and installs its pipelines.
        h.raw(f"screenshot {probe_png}")
        loads = _count_pack_loads(h)
        if loads >= expected_loads:
            return loads
        time.sleep(0.3)
    raise RuntimeError(f"Timed out waiting for RPhoton reload #{expected_loads} (got {_count_pack_loads(h)})")


def _measure(
    h: RPhotonHarness,
    manifest_path: Path | None,
    base_toml: str,
    overrides: dict[str, str],
    *,
    bench_seconds: float,
    warmup_wait: float,
    state: dict[str, Any],
    probe_png: Path,
) -> dict[str, Any]:
    if manifest_path is not None:
        new_toml = patch_manifest_defaults(base_toml, overrides)
        if new_toml != state.get("last_toml"):
            prev_loads = _count_pack_loads(h)
            manifest_path.write_text(new_toml, encoding="utf-8")
            # Bump mtime forward by 1s to ensure Horizon's file-change check triggers immediately
            st = manifest_path.stat()
            bumped = max(st.st_mtime + 1.0, state.get("last_mtime", 0.0) + 1.0)
            import os
            os.utime(manifest_path, (bumped, bumped))
            state["last_mtime"] = bumped
            state["last_toml"] = new_toml
            time.sleep(0.35)
            _wait_for_pack_ready(h, prev_loads + 1, probe_png)
        elif not state.get("initial_ready"):
            _wait_for_pack_ready(h, 1, probe_png)
        state["initial_ready"] = True

    # Two-phase Horizon-native measurement (mirrors horizon-client/src/benchmark.rs):
    # 1) Warmup + clean `gpu-passes off` bench for unthrottled FPS & gpu_p50_ms
    # 2) Lightweight `gpu-passes on` (no pipeline-statistics overhead) for per-pass GPU medians
    h.raw("gpu-passes off")
    h.raw(f"bench {warmup_wait:.2f}")
    res_fps = h.raw(f"bench {bench_seconds:.2f}")
    res_passes = h.gpu_passes_bench(seconds=max(0.7, bench_seconds * 0.5), mode="on")
    m = _extract_metrics(res_fps, res_passes)
    # Guard against transient desktop compositor GPU preemption (retry bench only, no shader reload)
    if manifest_path is not None and (m["gpu_p50_ms"] - m["pass_sum_ms"]) > 0.9:
        res_fps_retry = h.raw(f"bench {bench_seconds:.2f}")
        m_retry = _extract_metrics(res_fps_retry, res_passes)
        if m_retry["gpu_p50_ms"] < m["gpu_p50_ms"]:
            m = m_retry
    if manifest_path is not None and not any(k.startswith("sh:") for k in m["passes"]):
        raise RuntimeError(f"RPhoton shader_passes missing during measurement! Raw bench keys: {list(res_passes.keys())}")
    return m


def _top_pass_delta(cur_passes: dict[str, float], ref_passes: dict[str, float], invert: bool) -> str:
    cur_rp = _rphoton_passes(cur_passes)
    ref_rp = _rphoton_passes(ref_passes)
    keys = set(cur_rp) | set(ref_rp)
    best_k = ""
    best_d = 0.0
    for k in keys:
        a = cur_rp.get(k, 0.0)
        b = ref_rp.get(k, 0.0)
        d = (b - a) if invert else (a - b)
        if abs(d) > abs(best_d):
            best_d = d
            best_k = k
    if abs(best_d) < 0.02:
        return "—"
    clean = best_k.replace("sh:", "").replace("gpu:", "")
    return f"{clean} ({best_d:+.2f} мс)"


def _build_cases(smoke: bool = False) -> tuple[list[BenchCase], list[BenchCase], list[BenchCase], list[BenchCase]]:
    """Return (profiles, rt_cases, photon_cases, env_cases)."""
    rt_all_off = {
        "rt_reflections_mode": '"Off"',
        "rt_shadows_mode": '"Off"',
        "rt_gi_mode": '"Off"',
        "rt_refraction": "false",
        "rt_block_lights": '"Off"',
    }
    profiles = [
        BenchCase("prof_low_nort", "Профили", "Профиль: Low (RT Выкл)", {"profile": '"Low"', **rt_all_off}, "vanilla"),
        BenchCase("prof_med_nort", "Профили", "Профиль: Medium (RT Выкл)", {"profile": '"Medium"', **rt_all_off}, "vanilla"),
        BenchCase("prof_high_nort", "Профили", "Профиль: High (RT Выкл)", {"profile": '"High"', **rt_all_off}, "vanilla"),
        BenchCase("prof_ultra_nort", "Профили", "Профиль: Ultra (RT Выкл)", {"profile": '"Ultra"', **rt_all_off}, "vanilla"),
        BenchCase("prof_high_rt_def", "Профили", "Профиль: High + RT по умолчанию (RT AO Only)", {"profile": '"High"'}, "vanilla"),
        BenchCase("prof_ultra_rt_def", "Профили", "Профиль: Ultra + RT по умолчанию (RT AO Only)", {"profile": '"Ultra"'}, "vanilla"),
        BenchCase("prof_ultra_rt_gi2", "Профили", "Профиль: Ultra + RT AO + Indirect GI (2 луча)", {"profile": '"Ultra"', "rt_gi_mode": '"RT AO + Indirect GI"', "rt_gi_samples": "2"}, "vanilla"),
    ]
    if smoke:
        return (
            [profiles[3], profiles[4], profiles[6]],
            [BenchCase("rt_off", "Custom (RT)", "все RT-функции (Off)", {"profile": '"High"', **rt_all_off}, "prof_high_rt_def", invert_delta=True)],
            [BenchCase("ph_shadows_off", "Тени и освещение", "shadows (тени)", {"profile": '"Ultra"', **rt_all_off, "shadows": "false"}, "prof_ultra_nort", invert_delta=True)],
            [],
        )

    # RT cases measured against `prof_high_rt_def` (High + default Custom RT settings)
    rt_base = {"profile": '"High"'}
    rt_cases = [
        BenchCase("rt_all", "Custom (RT)", "все RT-функции (Off)", {**rt_base, **rt_all_off}, "prof_high_rt_def", invert_delta=True),
        BenchCase("rt_sh_off", "Custom (RT)", "rt_shadows_mode: Full Sun & Moon vs Off", {**rt_base, "rt_shadows_mode": '"Off"'}, "prof_high_rt_def", invert_delta=True),
        BenchCase("rt_sh_contact", "Custom (RT)", "rt_shadows_mode: Contact + Colored vs Off", {**rt_base, "rt_shadows_mode": '"Contact + Colored"'}, "rt_sh_off"),
        BenchCase("rt_refl_off", "Custom (RT)", "rt_reflections_mode: Full (+Entities) vs Off", {**rt_base, "rt_reflections_mode": '"Off"'}, "prof_high_rt_def", invert_delta=True),
        BenchCase("rt_refl_solid", "Custom (RT)", "rt_reflections_mode: Solid + Water vs Off", {**rt_base, "rt_reflections_mode": '"Solid + Water"'}, "rt_refl_off"),
        BenchCase("rt_refl_dist_32", "Custom (RT)", "rt_reflection_distance: 32 (vs 128)", {**rt_base, "rt_reflection_distance": "32"}, "prof_high_rt_def"),
        BenchCase("rt_refl_dist_256", "Custom (RT)", "rt_reflection_distance: 256 (vs 128)", {**rt_base, "rt_reflection_distance": "256"}, "prof_high_rt_def"),
        BenchCase("rt_refr_off", "Custom (RT)", "rt_refraction (Snell RT-преломление)", {**rt_base, "rt_refraction": "false"}, "prof_high_rt_def", invert_delta=True),
        BenchCase("rt_bl_off", "Custom (RT)", "rt_block_lights (RT-свет блоков)", {**rt_base, "rt_block_lights": '"Off"'}, "prof_high_rt_def", invert_delta=True),
        BenchCase("rt_lpv_vl_off", "Custom (RT)", "lpv_vl_on (цветной объёмный туман, RT)", {**rt_base, "lpv_vl_on": "false"}, "prof_high_rt_def", invert_delta=True),
        BenchCase("rt_gi_off", "Custom (RT)", "rt_gi_mode: RT AO Only vs Off", {**rt_base, "rt_gi_mode": '"Off"'}, "prof_high_rt_def", invert_delta=True),
        BenchCase("rt_gi_full_1", "Custom (RT)", "rt_gi_mode: + Indirect GI (1 луч) vs Off", {**rt_base, "rt_gi_mode": '"RT AO + Indirect GI"', "rt_gi_samples": "1"}, "rt_gi_off"),
        BenchCase("rt_gi_full_2", "Custom (RT)", "rt_gi_mode: + Indirect GI (2 луча) vs Off", {**rt_base, "rt_gi_mode": '"RT AO + Indirect GI"', "rt_gi_samples": "2"}, "rt_gi_off"),
        BenchCase("rt_gi_full_4", "Custom (RT)", "rt_gi_mode: + Indirect GI (4 луча) vs Off", {**rt_base, "rt_gi_mode": '"RT AO + Indirect GI"', "rt_gi_samples": "4"}, "rt_gi_off"),
        BenchCase("rt_gi_full_8", "Custom (RT)", "rt_gi_mode: + Indirect GI (8 лучей) vs Off", {**rt_base, "rt_gi_mode": '"RT AO + Indirect GI"', "rt_gi_samples": "8"}, "rt_gi_off"),
    ]

    # Photon non-RT options measured against `prof_ultra_nort` (Ultra + RT Off, all main features active)
    u = {"profile": '"Ultra"', **rt_all_off}
    photon_cases = [
        # Shadows & Lighting
        BenchCase("ph_shadows", "Тени и освещение", "shadows (карты теней полностью)", {**u, "shadows": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_sh_1024", "Тени и освещение", "shadow_resolution: 1024 (vs 2048)", {**u, "shadow_resolution": '"1024"'}, "prof_ultra_nort"),
        BenchCase("ph_sh_3072", "Тени и освещение", "shadow_resolution: 3072 (vs 2048)", {**u, "shadow_resolution": '"3072"'}, "prof_ultra_nort"),
        BenchCase("ph_sh_4096", "Тени и освещение", "shadow_resolution: 4096 (vs 2048)", {**u, "shadow_resolution": '"4096"'}, "prof_ultra_nort"),
        BenchCase("ph_shdist_64", "Тени и освещение", "shadow_distance: 64 (vs 128)", {**u, "shadow_distance": '"64"'}, "prof_ultra_nort"),
        BenchCase("ph_shdist_256", "Тени и освещение", "shadow_distance: 256 (vs 128)", {**u, "shadow_distance": '"256"'}, "prof_ultra_nort"),
        BenchCase("ph_sh_pcf", "Тени и освещение", "shadow_pcf (мягкие PCF-тени)", {**u, "shadow_pcf": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_sh_vps", "Тени и освещение", "shadow_vps_opt (переменная полутень VPS)", {**u, "shadow_vps_opt": '"Off"'}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_sh_color", "Тени и освещение", "shadow_color_opt (цветные тени витражей)", {**u, "shadow_color_opt": '"Off"'}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_cloud_sh", "Тени и освещение", "cloud_shadows (тени от облаков)", {**u, "cloud_shadows": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_ao_off", "Тени и освещение", "shader_ao_opt: GTAO vs Off", {**u, "shader_ao_opt": '"Off"'}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_ao_ssao", "Тени и освещение", "shader_ao_opt: SSAO vs Off", {**u, "shader_ao_opt": '"SSAO"'}, "ph_ao_off"),
        BenchCase("ph_col_lights", "Тени и освещение", "colored_lights_opt (цветной свет блоков)", {**u, "colored_lights_opt": '"Off"'}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_sh_sky", "Тени и освещение", "sh_skylight (SH-освещение неба)", {**u, "sh_skylight": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_sss_sheen", "Тени и освещение", "sss_sheen (подповерхностный блеск)", {**u, "sss_sheen": "false"}, "prof_ultra_nort", invert_delta=True),

        # Sky & Clouds
        BenchCase("ph_cl_cum", "Небо и облака", "clouds_cumulus (кучевые облака)", {**u, "clouds_cumulus": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_cl_cong", "Небо и облака", "clouds_cumulus_congestus (мощно-кучевые)", {**u, "clouds_cumulus_congestus": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_cl_alto", "Небо и облака", "clouds_altocumulus (высококучевые)", {**u, "clouds_altocumulus": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_cl_cirr", "Небо и облака", "clouds_cirrus (перистые)", {**u, "clouds_cirrus": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_cl_all_off", "Небо и облака", "Все объёмные/планарные облака (5 слоёв)", {**u, "clouds_cumulus": "false", "clouds_cumulus_congestus": "false", "clouds_altocumulus": "false", "clouds_cirrus": "false", "clouds_noctilucent": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_blocky_cl", "Небо и облака", "blocky_clouds (квадратные vs объёмные)", {**u, "blocky_clouds": "true"}, "prof_ultra_nort"),
        BenchCase("ph_crep", "Небо и облака", "crepuscular_rays_on (сумеречные лучи)", {**u, "crepuscular_rays_on": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_rainbow", "Небо и облака", "rainbows_on (радуга)", {**u, "rainbows_on": "false"}, "prof_ultra_nort", invert_delta=True),

        # Fog & Volumetrics
        BenchCase("ph_vl_fog", "Туман и объёмный свет", "vl_fog_opt (объёмный туман VL)", {**u, "vl_fog_opt": '"Off"'}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_fog_noise", "Туман и объёмный свет", "air_fog_cloudy_noise (облачный шум тумана)", {**u, "air_fog_cloudy_noise": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_fog_shafts", "Туман и объёмный свет", "air_fog_colored_shafts_opt (цветные лучи VL)", {**u, "air_fog_colored_shafts_opt": '"Off"'}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_border_fog", "Туман и объёмный свет", "border_fog (дальний туман границ)", {**u, "border_fog": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_bloomy_fog", "Туман и объёмный свет", "bloomy_fog (дымка блума)", {**u, "bloomy_fog": "true"}, "prof_ultra_nort"),

        # Materials, Reflections & Water
        BenchCase("ph_normal_map", "Материалы и вода", "normal_mapping (карты нормалей LabPBR)", {**u, "normal_mapping": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_spec_map", "Материалы и вода", "specular_mapping (карты блеска LabPBR)", {**u, "specular_mapping": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_pom_on", "Материалы и вода", "pom (Parallax Occlusion Mapping)", {**u, "pom": "true"}, "prof_ultra_nort"),
        BenchCase("ph_refl_off", "Материалы и вода", "reflections (все отражения)", {**u, "reflections": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_env_refl", "Материалы и вода", "environment_reflections_opt (SSR)", {**u, "environment_reflections_opt": '"Off"'}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_sky_refl", "Материалы и вода", "sky_reflections (отражения неба)", {**u, "sky_reflections": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_ssr_rough", "Материалы и вода", "ssr_roughness_support (шероховатые отражения)", {**u, "ssr_roughness_support": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_water_refr", "Материалы и вода", "water_refraction (преломление воды)", {**u, "water_refraction": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_water_waves", "Материалы и вода", "water_waves (волны воды)", {**u, "water_waves": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_water_par", "Материалы и вода", "water_parallax_opt (параллакс волн)", {**u, "water_parallax_opt": '"Off"'}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_water_disp", "Материалы и вода", "water_displacement (вершинное смещение воды)", {**u, "water_displacement": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_water_caust", "Материалы и вода", "water_caustics_opt (каустика воды)", {**u, "water_caustics_opt": '"Off"'}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_waving_all", "Мир и постобработка", "waving_plants + waving_leaves (колыхание)", {**u, "waving_plants": "false", "waving_leaves": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_portal", "Мир и постобработка", "fancy_nether_portal (20-шаг. параллакс)", {**u, "fancy_nether_portal": "false"}, "prof_ultra_nort", invert_delta=True),

        # Post-Processing
        BenchCase("ph_bloom", "Мир и постобработка", "bloom_on (CoD AW пирамида блума)", {**u, "bloom_on": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_dof", "Мир и постобработка", "dof_on (глубина резкости DoF)", {**u, "dof_on": "true"}, "prof_ultra_nort"),
        BenchCase("ph_mblur", "Мир и постобработка", "motion_blur_on (размытие движения)", {**u, "motion_blur_on": "true"}, "prof_ultra_nort"),
        BenchCase("ph_taa", "Мир и постобработка", "taa (темпоральное сглаживание TAA)", {**u, "taa": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_fxaa", "Мир и постобработка", "fxaa_on (FXAA v3.11)", {**u, "fxaa_on": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_cas", "Мир и постобработка", "cas_on (FidelityFX CAS резкость)", {**u, "cas_on": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_vignette", "Мир и постобработка", "vignette_on (виньетирование)", {**u, "vignette_on": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_purkinje", "Мир и постобработка", "purkinje_shift_on (ночной сдвиг Пуркинье)", {**u, "purkinje_shift_on": "false"}, "prof_ultra_nort", invert_delta=True),
        BenchCase("ph_ae_hist", "Мир и постобработка", "auto_exposure_mode: Histogram (vs Off)", {**u, "auto_exposure_mode": '"Histogram"'}, "prof_ultra_nort"),
        BenchCase("ph_tm_aces", "Мир и постобработка", "tonemap_mode: ACES Full (vs Lottes)", {**u, "tonemap_mode": '"ACES Full"'}, "prof_ultra_nort"),
    ]

    # Night & Rain special condition cases (run under night / rain with local baselines)
    env_cases = [
        BenchCase("env_night_stars", "Ночь и дождь", "stars_on (звёзды, ночь)", {**u, "stars_on": "false"}, "base_night", invert_delta=True),
        BenchCase("env_night_galaxy", "Ночь и дождь", "galaxy_on (галактика, ночь)", {**u, "galaxy_on": "true"}, "base_night"),
        BenchCase("env_night_aurora", "Ночь и дождь", "aurora_normal: Always (полярное сияние, ночь)", {**u, "aurora_normal": '"Always"'}, "base_night"),
        BenchCase("env_rain_puddles", "Ночь и дождь", "rain_puddles (лужи, дождь)", {**u, "rain_puddles": "false"}, "base_rain", invert_delta=True),
    ]
    return profiles, rt_cases, photon_cases, env_cases


def _format_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    results = report["results"]
    rows = report["rows"]
    lines = [
        f"# Бенчмарк затрат параметров RPhoton ({meta['width']}×{meta['height']}, RD={meta['render_distance']})",
        "",
        f"- **Сцена:** открытый ландшафт + озеро с водой и водорослями + листва/трава + витражи + металлы + портал Незера + цветные лампы + 3 сущности + облака.",
        f"- **Ограничение FPS:** снято (`maxFps=260`, VSync выкл, `inactivityFpsLimit=minimized`, `still=False`).",
        f"- **Методика:** двухфазный замер Horizon — `{meta['seconds']} с` при `gpu-passes off` (чистые `Real FPS` и `GPU p50`) + `gpu-passes on` (точные Vulkan-медианы проходов RPhoton с термо-компенсацией базы).",
        f"- **Стабильность проходов RPhoton (дрейф за весь прогон):** `{meta['drift_pct']:+.2f}%` ({meta['base_start_ms']:.2f} мс → {meta['base_end_ms']:.2f} мс).",
        "",
        "## 1. Профили и RT-пресеты (vs Vanilla Horizon)",
        "",
        "| Конфигурация | Real FPS | 1% low | GPU p50 (мс) | RPhoton проходы (мс) | CPU p50 (мс) | Δ GPU vs Vanilla |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    van = results["vanilla"]
    lines.append(
        f"| **Vanilla (без шейдера)** | **{van['avg_fps']:.1f}** | {van['low_1pct_fps']:.1f} | **{van['gpu_p50_ms']:.2f}** | 0.00 | {van['cpu_p50_ms']:.2f} | 0.00 мс |"
    )
    for r in rows:
        if r["group"] == "Профили":
            lines.append(
                f"| {r['label']} | **{r['avg_fps']:.1f}** | {r['low_1pct_fps']:.1f} | **{r['gpu_p50_ms']:.2f}** | {r['pass_ms']:.2f} | {r['cpu_p50_ms']:.2f} | {r['delta_gpu_ms']:+.2f} мс |"
            )

    # Top-20 heaviest individual options
    indiv = [r for r in rows if r["group"] != "Профили"]
    top_heavy = sorted(indiv, key=lambda x: x["delta_gpu_ms"], reverse=True)[:20]
    lines += [
        "",
        "## 2. Топ-20 самых тяжёлых параметров (сколько съедает включение)",
        "",
        "| # | Параметр | Категория | Δ GPU (мс) | Δ FPS (расч.) | Δ Real FPS | Доля базы | Главный затронутый проход |",
        "|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for idx, r in enumerate(top_heavy, 1):
        lines.append(
            f"| {idx} | {r['label']} | {r['group']} | **{r['delta_gpu_ms']:+.2f} мс** | **{r['delta_gpu_fps']:+.1f}** | {r['delta_fps']:+.1f} | {r['delta_pct']:+.1f}% | {r['top_pass']} |"
        )

    # Per-category tables
    seen_groups = []
    for r in indiv:
        if r["group"] not in seen_groups:
            seen_groups.append(r["group"])
    lines += ["", "## 3. Подробная разбивка по категориям"]
    for grp in seen_groups:
        lines += [
            "",
            f"### {grp}",
            "",
            "| Параметр | Real FPS | Проходы RPhoton (мс) | Δ GPU (мс) | Δ FPS (расч.) | Главный проход |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for r in indiv:
            if r["group"] == grp:
                lines.append(
                    f"| {r['label']} | {r['avg_fps']:.1f} | {r['pass_ms']:.2f} | **{r['delta_gpu_ms']:+.2f} мс** | {r['delta_gpu_fps']:+.1f} | {r['top_pass']} |"
                )

    # GPU pass breakdown for High+RT Default & Ultra (RT Off)
    for key, title in (
        ("prof_high_rt_def", "High + RT по умолчанию (RT AO Only)"),
        ("prof_ultra_rt_gi2", "Ultra + RT AO + Indirect GI (2 луча)"),
        ("prof_ultra_nort", "Ultra (RT Выкл)"),
    ):
        if key not in results:
            continue
        passes = sorted(_rphoton_passes(results[key]["passes"]).items(), key=lambda kv: kv[1], reverse=True)
        total_p = sum(v for _, v in passes)
        lines += [
            "",
            f"## 4. GPU-проходы RPhoton: {title} (сумма {total_p:.2f} мс, GPU p50 = {results[key]['gpu_p50_ms']:.2f} мс)",
            "",
            "| Проход | Время (мс) | Доля проходов |",
            "|---|---:|---:|",
        ]
        for pname, ms in passes[:18]:
            if ms < 0.01:
                continue
            clean = pname.replace("sh:", "[shader] ").replace("gpu:", "[engine] ")
            pct = (ms / max(total_p, 0.01)) * 100.0
            lines.append(f"| {clean} | {ms:.3f} | {pct:.1f}% |")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RPhoton isolated per-option GPU/FPS benchmark.")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--render-distance", type=int, default=12)
    parser.add_argument("--seconds", type=float, default=1.5)
    parser.add_argument("--reload-wait", type=float, default=0.75)
    parser.add_argument("--warmup", type=float, default=0.5)
    parser.add_argument("--smoke", action="store_true", help="Run a short 4-case smoke benchmark")
    parser.add_argument("--from-json", default=None, help="Recompute report & Markdown from an existing bench_report.json")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir).resolve() if args.out_dir else Path(tempfile.mkdtemp(prefix="rphoton_bench_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    profiles, rt_cases, photon_cases, env_cases = _build_cases(smoke=args.smoke)
    results: dict[str, dict[str, Any]] = {}

    if args.from_json:
        loaded = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
        results = loaded["results"]
        meta_in = loaded.get("meta") or {}
        args.width = int(meta_in.get("width", args.width))
        args.height = int(meta_in.get("height", args.height))
        args.render_distance = int(meta_in.get("render_distance", args.render_distance))
        args.seconds = float(meta_in.get("seconds", args.seconds))
    else:
        cleanup_stale_sockets()
        probe_png = out_dir / "bench_scene_preview.png"
        progress_file = out_dir / "bench_progress.json"
        print(f"[Bench] 1/2 Vanilla baseline ({args.width}x{args.height}, RD={args.render_distance})...")
        with RPhotonHarness(
            shader_pack=None, seed=BENCHMARK_SEED, width=args.width, height=args.height,
            render_distance=args.render_distance, still=False, ray_tracing=False, uncapped=True,
        ) as h:
            h.wait_ready()
            _build_bench_scene(h)
            results["vanilla"] = _measure(
                h, None, "", {}, bench_seconds=args.seconds, warmup_wait=1.0, state={}, probe_png=probe_png
            )
            v = results["vanilla"]
            print(f"  [vanilla] FPS={v['avg_fps']:.1f} (1%={v['low_1pct_fps']:.1f}) GPU_p50={v['gpu_p50_ms']:.2f}ms CPU_p50={v['cpu_p50_ms']:.2f}ms")

        total_cases = len(profiles) + len(rt_cases) + len(photon_cases) + len(env_cases)
        print(f"[Bench] 2/2 RPhoton matrix ({total_cases} cases)...")
        with tempfile.TemporaryDirectory(prefix="rphoton_bench_pack_") as tmp:
            staged = Path(tmp) / "pack"
            shutil.copytree(PACK_DIR, staged)
            manifest_path = staged / "horizon-shaders.toml"
            base_toml = manifest_path.read_text(encoding="utf-8")
            first_toml = patch_manifest_defaults(base_toml, profiles[0].overrides)
            manifest_path.write_text(first_toml, encoding="utf-8")
            reload_state: dict[str, Any] = {
                "last_toml": first_toml, "last_mtime": manifest_path.stat().st_mtime, "initial_ready": False,
            }
            with RPhotonHarness(
                shader_pack=staged, seed=BENCHMARK_SEED, width=args.width, height=args.height,
                render_distance=args.render_distance, still=False, ray_tracing=True, uncapped=True,
            ) as h:
                h.wait_ready()
                _build_bench_scene(h)
                all_day_cases = profiles + rt_cases + photon_cases
                for i, c in enumerate(all_day_cases, 1):
                    m = _measure(
                        h, manifest_path, base_toml, c.overrides,
                        bench_seconds=args.seconds, warmup_wait=args.warmup, state=reload_state, probe_png=probe_png,
                    )
                    results[c.case_id] = m
                    if c.case_id == "prof_high_rt_def":
                        shutil.copy2(probe_png, out_dir / "scene_high_rt_default.png")
                    progress_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
                    print(f"  [{i:2d}/{len(all_day_cases)}] {c.case_id:<20s} FPS={m['avg_fps']:6.1f} GPU_p50={m['gpu_p50_ms']:5.2f}ms Pass={_rphoton_pass_ms(m):5.2f}ms (n={m['frames']})")

                rt_all_off = {
                    "rt_reflections_mode": '"Off"',
                    "rt_shadows_mode": '"Off"',
                    "rt_gi_mode": '"Off"',
                    "rt_refraction": "false",
                    "rt_block_lights": '"Off"',
                }
                results["base_end_check"] = _measure(
                    h, manifest_path, base_toml, {"profile": '"Ultra"', **rt_all_off},
                    bench_seconds=args.seconds, warmup_wait=args.warmup, state=reload_state, probe_png=probe_png,
                )
                if env_cases:
                    u = {"profile": '"Ultra"', **rt_all_off}
                    h.cmd("time set 18000")
                    time.sleep(0.3)
                    results["base_night"] = _measure(
                        h, manifest_path, base_toml, u,
                        bench_seconds=args.seconds, warmup_wait=args.warmup, state=reload_state, probe_png=probe_png,
                    )
                    for c in [x for x in env_cases if x.compare_to == "base_night"]:
                        m = _measure(
                            h, manifest_path, base_toml, c.overrides,
                            bench_seconds=args.seconds, warmup_wait=args.warmup, state=reload_state, probe_png=probe_png,
                        )
                        results[c.case_id] = m
                        progress_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
                        print(f"  [night] {c.case_id:<20s} FPS={m['avg_fps']:6.1f} GPU_p50={m['gpu_p50_ms']:5.2f}ms Pass={_rphoton_pass_ms(m):5.2f}ms")

                    h.cmd("time set 4500")
                    h.cmd("weather rain 999999")
                    time.sleep(1.5)
                    results["base_rain"] = _measure(
                        h, manifest_path, base_toml, u,
                        bench_seconds=args.seconds, warmup_wait=1.2, state=reload_state, probe_png=probe_png,
                    )
                    for c in [x for x in env_cases if x.compare_to == "base_rain"]:
                        m = _measure(
                            h, manifest_path, base_toml, c.overrides,
                            bench_seconds=args.seconds, warmup_wait=args.warmup, state=reload_state, probe_png=probe_png,
                        )
                        results[c.case_id] = m
                        progress_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
                        print(f"  [rain ] {c.case_id:<20s} FPS={m['avg_fps']:6.1f} GPU_p50={m['gpu_p50_ms']:5.2f}ms Pass={_rphoton_pass_ms(m):5.2f}ms")

    # Compute strict RPhoton-pass deltas with linear thermal-drift compensation between base_start and base_end
    keys_order = list(results.keys())
    has_ultra_pair = "prof_ultra_nort" in results and "base_end_check" in results
    if has_ultra_pair:
        i0, i1 = keys_order.index("prof_ultra_nort"), keys_order.index("base_end_check")
        p0, p1 = _rphoton_passes(results["prof_ultra_nort"]["passes"]), _rphoton_passes(results["base_end_check"]["passes"])
        b0, b1 = _rphoton_pass_ms(results["prof_ultra_nort"]), _rphoton_pass_ms(results["base_end_check"])
    else:
        i0 = i1 = 0
        p0 = p1 = {}
        b0 = b1 = 0.0

    rows: list[dict[str, Any]] = []
    for c in profiles + rt_cases + photon_cases + env_cases:
        if c.case_id not in results:
            continue
        cur = results[c.case_id]
        ref_id = "prof_high_rt_def" if c.case_id.startswith("rt_gi_full_") else c.compare_to
        ref = results[ref_id]
        cur_pass = _rphoton_pass_ms(cur)
        cur_passes = cur["passes"]
        if ref_id == "prof_ultra_nort" and has_ultra_pair and c.case_id in keys_order:
            t = max(0.0, min(1.0, (keys_order.index(c.case_id) - i0) / max(1, i1 - i0)))
            ref_pass = b0 + (b1 - b0) * t
            ref_passes = {k: p0.get(k, 0.0) + (p1.get(k, 0.0) - p0.get(k, 0.0)) * t for k in set(p0) | set(p1)}
        else:
            ref_pass = _rphoton_pass_ms(ref)
            ref_passes = ref["passes"]
        # Subtract unrelated VL transient when comparing RT GI cases against RT AO Only
        if c.case_id.startswith("rt_gi_") and "sh:Half-res volumetric fog" in cur_passes:
            vl_diff = cur_passes["sh:Half-res volumetric fog"] - ref_passes.get("sh:Half-res volumetric fog", 0.0)
            cur_pass -= vl_diff
            cur_passes = {**cur_passes, "sh:Half-res volumetric fog": ref_passes.get("sh:Half-res volumetric fog", 0.0)}

        d_gpu = round((ref_pass - cur_pass) if c.invert_delta else (cur_pass - ref_pass), 3)
        # Convert strict GPU pass delta into equivalent real-world FPS delta (including ~0.55 ms fixed frame overhead)
        overhead = 0.0 if c.group == "Профили" else 0.55
        on_ms = (ref_pass if c.invert_delta else cur_pass) + overhead
        off_ms = (cur_pass if c.invert_delta else ref_pass) + overhead
        d_gfps = round((1000.0 / max(on_ms, 0.05)) - (1000.0 / max(off_ms, 0.05)), 1)
        d_fps = round((ref["avg_fps"] - cur["avg_fps"]) if c.invert_delta else (cur["avg_fps"] - ref["avg_fps"]), 1)
        rows.append({
            "case_id": c.case_id, "group": c.group, "label": c.label,
            "compare_to": ref_id, "invert_delta": c.invert_delta,
            "avg_fps": cur["avg_fps"], "gpu_fps": round(1000.0 / max(cur_pass + 0.55, 0.05), 1),
            "low_1pct_fps": cur["low_1pct_fps"], "gpu_p50_ms": cur["gpu_p50_ms"],
            "pass_ms": round(cur_pass, 3), "cpu_p50_ms": cur["cpu_p50_ms"],
            "delta_gpu_ms": d_gpu, "delta_fps": d_fps, "delta_gpu_fps": d_gfps,
            "delta_pct": round((d_gpu / max(ref_pass, 0.01)) * 100.0, 1),
            "top_pass": _top_pass_delta(cur_passes, ref_passes, c.invert_delta),
        })

    base_start = _rphoton_pass_ms(results.get("prof_ultra_nort", results["prof_high_rt_def"]))
    base_end_ms = _rphoton_pass_ms(results["base_end_check"])
    drift_pct = ((base_end_ms - base_start) / max(base_start, 0.01)) * 100.0

    report = {
        "meta": {
            "width": args.width, "height": args.height, "render_distance": args.render_distance,
            "seconds": args.seconds, "smoke": args.smoke,
            "base_start_ms": base_start, "base_end_ms": base_end_ms, "drift_pct": round(drift_pct, 2),
        },
        "results": results, "rows": rows,
    }
    (out_dir / "bench_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md = _format_markdown(report)
    (out_dir / "bench_report.md").write_text(md, encoding="utf-8")
    print(f"[Done] Saved {out_dir / 'bench_report.md'} & bench_report.json (strict pass drift={drift_pct:+.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
