**English** | [Русский](BENCHMARKS-ru.md) · [Back to README](../README.md)

# RPhoton 0.1.0-beta Benchmarks (1920×1080, RD=12)

Hardware GPU timestamp and uncapped FPS ablation benchmark of **RPhoton `0.1.0-beta`** on **Horizon (Shader API 0.2)**.

## Test System & Methodology

- **GPU:** NVIDIA GeForce RTX 4060 Ti (Vulkan, driver `620.85.02`)
- **CPU:** Intel Core i5-12400F
- **OS:** Linux
- **Resolution & Distance:** `1920×1080`, Render Distance `12`, uncapped FPS (`maxFps=260`, VSync off, `batteryMode=false`, `still=False`)
- **Scene:** deterministic lakeside vista built by [`tools/e2e/rphoton_bench.py`](../tools/e2e/rphoton_bench.py) exercising every subsystem in a single view: open terrain, 40×32 water lake with kelp, grass and tree foliage, stained glass towers, metallic blocks (gold/iron), shadow pillar, Nether portal, 4 colored light emitters, 3 entities, and volumetric clouds.
- **Measurement method:** two-phase Horizon benchmark (`gpu-passes off` for unthrottled Real FPS / 1% low / `GPU p50`, followed by lightweight `gpu-passes on` for hardware Vulkan timestamp medians of RPhoton's passes with thermal baseline drift compensation). Baseline pass drift across the full 78-case matrix was `+0.85%` (noise floor `±0.01 ms`).

> Negative `Δ GPU` values (such as `shadow_resolution = 1024` or `blocky_clouds`) indicate a **speedup** relative to the default setting (`2048` / volumetric clouds). Positive `Δ GPU` values show the GPU cost of enabling an option.

---

## 1. Profiles & RT Presets vs Vanilla Horizon

| Configuration | Real FPS | 1% Low | GPU p50 (ms) | RPhoton Passes (ms) | CPU p50 (ms) | Δ GPU vs Vanilla |
|---|---:|---:|---:|---:|---:|---:|
| **Vanilla Horizon (no shaders)** | **2753.8** | 820.6 | **0.30** | 0.00 | 0.28 | 0.00 ms |
| Profile: **Low** (RT Off) | **166.7** | 82.2 | **4.88** | 4.14 | 1.80 | +3.84 ms |
| Profile: **Medium** (RT Off) | **172.2** | 112.8 | **5.44** | 4.45 | 1.87 | +4.16 ms |
| Profile: **High** (RT Off) | **173.2** | 112.9 | **5.46** | 4.69 | 1.73 | +4.39 ms |
| Profile: **Ultra** (RT Off) | **159.2** | 101.8 | **6.12** | 5.15 | 1.87 | +4.85 ms |
| Profile: **High + Default RT (`RT AO Only`)** | **125.9** | 80.2 | **7.63** | 6.57 | 1.66 | +6.27 ms |
| Profile: **Ultra + Default RT (`RT AO Only`)** | **122.3** | 83.3 | **8.00** | 6.83 | 1.87 | +6.53 ms |
| Profile: **Ultra + `RT AO + Indirect GI` (2 spp)** | **115.7** | 93.2 | **8.42** | 7.26 | 1.92 | +6.96 ms |

---

## 2. 20 Heaviest Options

Sorted by isolated GPU pass cost (`Δ GPU ms`, precision `±0.01 ms`). RT options are measured on `High + Default RT` (`6.57 ms` passes); classic Photon options are measured on `Ultra (RT Off)` (`5.15 ms` passes).

| # | Option | Category | Δ GPU (ms) | Est. Δ FPS | Primary Affected Pass |
|---:|---|---|---:|---:|---|
| 1 | `shadow_resolution`: `4096` (vs `2048`) | Lighting & Shadows | **+2.16 ms** | **-48.1** | `Half-res volumetric fog` (+1.01 ms), `translucent shadow` (+0.62 ms) |
| 2 | `rt_enabled` (all default Hardware RT) | Custom (RT) | **+1.88 ms** | **-47.3** | `World, pack terrain` (+0.91 ms), `World after copy` (+0.54 ms) |
| 3 | `shadows` (all shadow maps) | Lighting & Shadows | **+1.66 ms** | **-71.7** | `Native shader pack shadow` (+0.62 ms), `Half-res VL` (+0.31 ms) |
| 4 | `rt_gi_mode`: `+ Indirect GI` (8 spp) vs `RT AO Only` | Custom (RT) | **+1.60 ms** | **-26.2** | `Half-res ambient occlusion` (+1.38 ms), `À-Trous` (+0.18 ms) |
| 5 | `rt_gi_mode`: `+ Indirect GI` (4 spp) vs `RT AO Only` | Custom (RT) | **+0.92 ms** | **-16.5** | `Half-res ambient occlusion` (+0.68 ms), `À-Trous` (+0.18 ms) |
| 6 | `rt_block_lights` (RT Block Lights) | Custom (RT) | **+0.90 ms** | **-20.1** | `World, pack terrain` (+0.75 ms), `World after copy` (+0.12 ms) |
| 7 | All volumetric/planar clouds (5 layers) | Sky & Clouds | **+0.71 ms** | **-24.6** | `Quarter-res volumetric clouds` (+0.46 ms), `Cloud shadow` (+0.12 ms) |
| 8 | `shadow_resolution`: `3072` (vs `2048`) | Lighting & Shadows | **+0.65 ms** | **-17.8** | `translucent shadow` (+0.26 ms), `opaque shadow` (+0.22 ms) |
| 9 | `rt_gi_mode`: `+ Indirect GI` (2 spp) vs `RT AO Only` | Custom (RT) | **+0.51 ms** | **-9.8** | `Half-res ambient occlusion` (+0.31 ms), `À-Trous` (+0.18 ms) |
| 10 | `shadow_color_opt` (colored stained-glass shadows) | Lighting & Shadows | **+0.45 ms** | **-14.9** | `Half-res volumetric fog` (+0.24 ms), `World, pack terrain` (+0.13 ms) |
| 11 | `rt_refraction` (Snell RT water refraction) | Custom (RT) | **+0.42 ms** | **-8.8** | `World after copy` (+0.42 ms) |
| 12 | `vl_fog_opt` (volumetric fog, RT Off) | Fog & Volumetrics | **+0.40 ms** | **-13.1** | `Half-res volumetric fog` (+0.40 ms) |
| 13 | `rt_gi_mode`: `+ Indirect GI` (1 spp) vs `RT AO Only` | Custom (RT) | **+0.39 ms** | **-7.6** | `À-Trous` (+0.18 ms), `Half-res ambient occlusion` (+0.13 ms) |
| 14 | `rt_reflections_mode`: `Full (+Entities)` vs `Off` | Custom (RT) | **+0.39 ms** | **-8.1** | `World after copy` (+0.22 ms), `HDR composite` (+0.16 ms) |
| 15 | `clouds_cumulus` (cumulus clouds) | Sky & Clouds | **+0.38 ms** | **-12.5** | `Quarter-res volumetric clouds` (+0.32 ms), `Sky map` (+0.07 ms) |
| 16 | `rt_shadows_mode`: `Contact + Colored` vs `Off` | Custom (RT) | **+0.37 ms** | **-7.7** | `World after copy` (+0.20 ms), `World, pack terrain` (+0.17 ms) |
| 17 | `rt_reflections_mode`: `Solid + Water` vs `Off` | Custom (RT) | **+0.34 ms** | **-7.1** | `World after copy` (+0.19 ms), `HDR composite` (+0.16 ms) |
| 18 | `reflections` (all reflections, RT Off) | Materials & Water | **+0.32 ms** | **-10.3** | `World after copy` (+0.20 ms), `Specular prefilter` (+0.06 ms) |
| 19 | `shadow_distance`: `256` (vs `128`) | Lighting & Shadows | **+0.28 ms** | **-8.2** | `Native shader pack shadow` (+0.23 ms) |
| 20 | `rt_shadows_mode`: `Full Sun & Moon` vs `Off` | Custom (RT) | **+0.26 ms** | **-5.4** | `World, pack terrain` (+0.22 ms), `World after copy` (+0.04 ms) |

---

## 3. Full Breakdown by Category

### 3.1 Custom (Hardware Ray Tracing, baseline `High + Default RT`, `6.57 ms` / `125.9 FPS`)

| Option | Δ GPU (ms) | Notes / Primary Pass |
|---|---:|---|
| `rt_enabled` (all default RT vs Off) | **+1.88 ms** | `High RT Off` `173.2 FPS` → `High + RT` `125.9 FPS` |
| `rt_block_lights` | **+0.90 ms** | `World, pack terrain` (+0.75 ms), `World after copy` (+0.12 ms) |
| `rt_refraction` (Snell RT refraction) | **+0.42 ms** | `World after copy` (+0.42 ms) |
| `rt_reflections_mode`: `Full (+Entities)` vs `Off` | **+0.39 ms** | `World after copy` (+0.22 ms), `HDR composite` (+0.16 ms) |
| `rt_reflections_mode`: `Solid + Water` vs `Off` | **+0.34 ms** | Entities add only `+0.05 ms` |
| `rt_reflection_distance`: `32` (vs `128`) | **-0.19 ms** | `World after copy` (-0.20 ms) |
| `rt_reflection_distance`: `256` (vs `128`) | **~0.00 ms** | Within noise (`±0.02 ms`, bounded by TLAS radius) |
| `rt_shadows_mode`: `Full Sun & Moon` vs `Off` | **+0.26 ms** | `World, pack terrain` (+0.22 ms) |
| `rt_shadows_mode`: `Contact + Colored` vs `Off` | **+0.37 ms** | `World after copy` (+0.20 ms), `World, pack terrain` (+0.17 ms) |
| `lpv_vl_on` (colored volumetric fog in RT) | **+0.22 ms** | `Half-res volumetric fog` (+0.25 ms, stratified sampling) |
| `rt_gi_mode`: `RT AO Only` vs `Off` (GTAO) | **~0.00 ms** | Matches screen-space GTAO cost (`0.161 ms` vs `0.163 ms`) |
| `rt_gi_mode`: `+ Indirect GI` (`1` / `2` / `4` / `8` spp) | **+0.39 / +0.51 / +0.92 / +1.60 ms** | `+0.18 ms` À-Trous denoiser + `~0.17 ms` per ray |

### 3.2 Lighting & Shadows (baseline `Ultra RT Off`, `5.15 ms` / `159.2 FPS`)

| Option | Δ GPU (ms) | Primary Pass |
|---|---:|---|
| `shadows` (all shadow maps) | **+1.66 ms** | `Native shader pack shadow` (+0.62 ms), `Half-res VL` (+0.31 ms) |
| `shadow_resolution`: `1024` (vs `2048`) | **-0.46 ms** | `Native shader pack shadow` (-0.20 ms), `Half-res VL` (-0.19 ms) |
| `shadow_resolution`: `3072` (vs `2048`) | **+0.65 ms** | `translucent shadow` (+0.26 ms), `opaque shadow` (+0.22 ms) |
| `shadow_resolution`: `4096` (vs `2048`) | **+2.16 ms** | `Half-res volumetric fog` (+1.01 ms), `translucent shadow` (+0.62 ms) |
| `shadow_distance`: `64` (vs `128`) | **-0.37 ms** | `Native shader pack shadow` (-0.34 ms) |
| `shadow_distance`: `256` (vs `128`) | **+0.28 ms** | `Native shader pack shadow` (+0.23 ms) |
| `shadow_color_opt` | **+0.45 ms** | `Half-res volumetric fog` (+0.24 ms), `World, pack terrain` (+0.13 ms) |
| `shadow_pcf` | **+0.25 ms** | `World, pack terrain` (+0.14 ms), `World after copy` (+0.09 ms) |
| `cloud_shadows` | **+0.19 ms** | `Cloud shadow & coverage map` (+0.12 ms) |
| `shader_ao_opt`: `GTAO` / `SSAO` vs `Off` | **+0.14 / +0.13 ms** | `World, pack terrain` (+0.07 ms), `Half-res AO` (+0.07 ms) |
| `shadow_vps_opt` | **+0.04 ms** | `World, pack terrain` (+0.03 ms) |
| `sh_skylight` | **+0.03 ms** | `World, pack terrain` (+0.04 ms) |
| `colored_lights_opt`, `sss_sheen` | **~0.01 ms** | Nearly free |

### 3.3 Sky, Clouds & Fog

| Option | Δ GPU (ms) | Primary Pass |
|---|---:|---|
| All 5 volumetric/planar cloud layers | **+0.71 ms** | `Quarter-res volumetric clouds` (+0.46 ms) |
| `blocky_clouds` (vs volumetric clouds) | **-0.63 ms** | `Quarter-res volumetric clouds` (-0.44 ms), `Sky map` (-0.11 ms) |
| `clouds_cumulus` | **+0.38 ms** | `Quarter-res volumetric clouds` (+0.32 ms) |
| `clouds_cirrus` / `clouds_altocumulus` / `congestus` | **+0.11 / +0.09 / +0.03 ms** | `Cloud shadow` / `Quarter-res clouds` |
| `vl_fog_opt` (volumetric fog, RT Off) | **+0.40 ms** | `Half-res volumetric fog` (+0.40 ms) |
| `air_fog_colored_shafts_opt` | **+0.23 ms** | `Half-res volumetric fog` (+0.24 ms) |
| `border_fog` | **+0.22 ms** | `World, pack terrain` (+0.22 ms) |
| `crepuscular_rays_on`, `rainbows_on`, `air_fog_cloudy_noise`, `bloomy_fog` | **~0.01 ms** | Nearly free |

### 3.4 Materials, Reflections, Water, Post-Processing, Night & Rain

| Option | Δ GPU (ms) | Notes / Primary Pass |
|---|---:|---|
| `reflections` (all reflections, RT Off) | **+0.32 ms** | `World after copy` (+0.20 ms), `Specular prefilter` (+0.06 ms) |
| `rain_puddles` (during rain) | **+0.24 ms** | `HDR scene composite` (+0.11 ms) |
| `specular_mapping` (LabPBR) | **+0.20 ms** | `World, pack terrain` (+0.08 ms), `Specular prefilter` (+0.06 ms) |
| `environment_reflections_opt` (SSR) | **+0.18 ms** | `World after copy` (+0.15 ms) |
| `water_caustics_opt` | **+0.17 ms** | `World, pack terrain` (+0.10 ms), `World after copy` (+0.07 ms) |
| `taa` | **+0.16 ms** | `Temporal anti-aliasing (TAA)` (+0.15 ms) |
| `motion_blur_on` | **+0.13 ms** | `Motion blur` (+0.12 ms) |
| `stars_on` (at night) | **+0.11 ms** | `HDR composite` (+0.05 ms), `sky_stage` (+0.04 ms) |
| `dof_on` | **+0.09 ms** | `Depth of field` (+0.10 ms) |
| `tonemap_mode`: `ACES Full` (vs `Lottes`) | **+0.09 ms** | `Bloom blend & tonemapping` (+0.06 ms) |
| `cas_on` (FidelityFX CAS) | **+0.08 ms** | `FidelityFX CAS & 8-bit dithering` (+0.08 ms) |
| `ssr_roughness_support` | **+0.07 ms** | Deterministic mip prefilter (`+0.06 ms`) |
| `auto_exposure_mode`: `Histogram` (vs `Off`) | **+0.06 ms** | `Auto-exposure & focus tracking` (+0.06 ms) |
| `bloom_on` (CoD AW pyramid) | **+0.05 ms** | `Bloom tile 0 downsample` (+0.03 ms) |
| `water_waves`, `normal_mapping`, `fxaa_on` | **+0.03 – 0.04 ms** | Very cheap |
| `pom`* (vanilla textures), `waving_*`, `water_parallax`, `water_displacement`, `water_refraction` (non-RT), `sky_reflections`, `fancy_nether_portal`, `vignette_on`, `purkinje_shift_on`, `galaxy_on`, `aurora_normal` | **≤ 0.01 ms** | *`pom` cost increases with high-res LabPBR height maps |

---

## 4. Per-Pass GPU Time Breakdown (`0.1.0-beta`)

| GPU Pass | High + Default RT (`6.57 ms`) | Ultra + RT GI 2 spp (`7.26 ms`) | Ultra, RT Off (`5.15 ms`) |
|---|---:|---:|---:|
| `[engine] World, pack terrain` | **1.719 ms** (26.2%) | **1.711 ms** (23.6%) | **0.933 ms** (18.1%) |
| `[engine] World after copy` (water/glass) | **0.952 ms** (14.5%) | **0.990 ms** (13.6%) | **0.510 ms** (9.9%) |
| `[engine] Native shader pack shadow` | **0.613 ms** (9.3%) | **0.614 ms** (8.5%) | **0.624 ms** (12.1%) |
| `[shader] Half-res volumetric fog` | **0.426 ms** (6.5%) | **0.615 ms** (8.5%) | **0.413 ms** (8.0%) |
| `[shader] Quarter-res volumetric clouds` | **0.500 ms** (7.6%) | **0.503 ms** (6.9%) | **0.503 ms** (9.8%) |
| `[shader] HDR scene composite & debug views` | **0.474 ms** (7.2%) | **0.475 ms** (6.5%) | **0.313 ms** (6.1%) |
| `[engine] Native shader pack translucent shadow` | **0.269 ms** (4.1%) | **0.272 ms** (3.8%) | **0.276 ms** (5.4%) |
| `[shader] Half-res ambient occlusion` | **0.161 ms** (2.5%) | **0.456 ms** (6.3%) | **0.163 ms** (3.2%) |
| `[shader] RT GI À-Trous (4 passes total)` | **0.042 ms** (0.6%) | **0.220 ms** (3.0%) | **0.042 ms** (0.8%) |
| `[shader] Temporal anti-aliasing (TAA)` | **0.189 ms** (2.9%) | **0.190 ms** (2.6%) | **0.188 ms** (3.6%) |
| `[shader] sky_stage.wgsl` | **0.162 ms** (2.5%) | **0.163 ms** (2.2%) | **0.163 ms** (3.2%) |
| `[shader] Cloud shadow & coverage map` | **0.140 ms** (2.1%) | **0.139 ms** (1.9%) | **0.140 ms** (2.7%) |
| `[shader] Omnidirectional sky map` | **0.135 ms** (2.1%) | **0.134 ms** (1.9%) | **0.135 ms** (2.6%) |
| `[shader] FidelityFX CAS & 8-bit dithering` | **0.126 ms** (1.9%) | **0.125 ms** (1.7%) | **0.125 ms** (2.4%) |
| `[shader] Temporal cloud upscaling` | **0.107 ms** (1.6%) | **0.107 ms** (1.5%) | **0.107 ms** (2.1%) |
| `[shader] Bloom blend, exposure & tonemap` | **0.087 ms** (1.3%) | **0.087 ms** (1.2%) | **0.087 ms** (1.7%) |
| `[engine] World, entity surface` | **0.068 ms** (1.0%) | **0.070 ms** (1.0%) | **0.037 ms** (0.7%) |
| `[shader] FXAA v3.11` | **0.068 ms** (1.0%) | **0.068 ms** (0.9%) | **0.067 ms** (1.3%) |
| `[shader] Specular prefilter mip2` | **0.066 ms** (1.0%) | **0.064 ms** (0.9%) | **0.062 ms** (1.2%) |

---

## 5. FPS Tuning & Running Locally

- **Biggest FPS wins with RT enabled:** disabling `rt_block_lights` (`-0.90 ms`, `+20 FPS`) and `rt_refraction` (`-0.42 ms`) keeps RT shadows, RT reflections, and `RT AO Only` while jumping to `~155+ FPS`.
- **Biggest FPS wins without RT:** keep `shadow_resolution` at `2048` or `1024` (avoid `4096`, which adds `+2.16 ms`), switch to `blocky_clouds` (`-0.63 ms`), or lower `shadow_distance` to `64` (`-0.37 ms`).
- **Keep these ON (essentially free):** `RT AO Only` (`0.00 ms` vs GTAO), `ssr_roughness_support` (`+0.07 ms`), `bloom_on` (`+0.05 ms`), `shadow_vps_opt` (`+0.04 ms`), `water_waves` (`+0.04 ms`), `normal_mapping` (`+0.03 ms`).

Run locally:

```sh
python3 -m tools.e2e.rphoton_bench --width 1920 --height 1080
```

---

## 6. Real-World 32-Chunk Benchmark (`0.1.1-beta`)

Measured in a full natural world (`seed = 12345`, `1920×1044` window height, render distance `32`, `shadowCache = false`, `3,725` loaded chunks, `31,917` resident sections, `2,341` drawn sections, `93–111` mobs, `4,873` block entities): ocean bay, dark-oak forest, snowy peaks, and volumetric clouds on the same RTX 4060 Ti (`620.85.02`) and i5-12400F.

### Horizon Ray Tracing Off (`HORIZON_RAY_TRACING=0`)

| Configuration | Real FPS | 1% low | Frame p50 | GPU p50 | RPhoton Passes | CPU p50 |
|---|---:|---:|---:|---:|---:|---:|
| **Vanilla Horizon (32 chunks)** | **967.5** | 537.1 | 1.00 ms | 0.97 ms | 0.00 ms | 0.45 ms |
| **Low** (RT Off) | **142.9** | 81.7 | 7.01 ms | 6.69 ms | 6.01 ms | 2.51 ms |
| **Medium** (RT Off) | **136.3** | 86.0 | 7.30 ms | 6.97 ms | 6.42 ms | 2.08 ms |
| **High** (RT Off) | **131.7** | 82.6 | 7.55 ms | 7.03 ms | 6.58 ms | 2.11 ms |
| **Ultra** (RT Off) | **119.8** | 73.5 | 8.37 ms | 7.97 ms | 7.53 ms | 2.19 ms |

Key option deltas vs `Ultra` (`7.53 ms`, end check `116.2 FPS` / `7.35 ms`):

| Option Change | Real FPS | RPhoton Passes | Δ Passes |
|---|---:|---:|---:|
| `shadows = false` | **138.7** | 5.06 ms | **-2.47 ms** |
| `shadow_resolution = 4096` | **87.0** | 9.59 ms | **+2.06 ms** |
| `shadow_distance = 256` | **93.8** | 8.76 ms | **+1.23 ms** |
| `shadow_distance = 64` | **133.0** | 6.62 ms | **-0.91 ms** |
| `shadow_color_opt = Off` | **129.6** | 6.66 ms | **-0.87 ms** |
| `border_fog = false` | **121.8** | 6.67 ms | **-0.86 ms** |
| All clouds off | **132.8** | 6.68 ms | **-0.85 ms** |
| `vl_fog_opt = Off` | **130.6** | 6.69 ms | **-0.84 ms** |
| `reflections = false` | **126.9** | 6.94 ms | **-0.59 ms** |
| `water_caustics_opt = Off` | **125.3** | 6.98 ms | **-0.55 ms** |
| `shader_ao_opt = Off` | **124.3** | 7.03 ms | **-0.50 ms** |
| `shadow_ssrt_opt = Off` | **122.7** | 7.06 ms | **-0.47 ms** |

### Horizon Ray Tracing On (`HORIZON_RAY_TRACING=1`)

| Configuration | Real FPS | 1% low | Frame p50 | GPU p50 | RPhoton Passes | CPU p50 |
|---|---:|---:|---:|---:|---:|---:|
| **High + Default RT (`RT AO Only`)** | **32.1** | 28.7 | 30.20 ms | 10.49 ms | 8.72 ms | 4.98 ms |
| **Ultra + Default RT (`RT AO Only`)** | **30.7** | 27.7 | 32.10 ms | 10.61 ms | 9.78 ms | 4.44 ms |
| **Ultra + `RT AO + Indirect GI` (2 spp)** | **30.1** | 21.6 | 32.27 ms | 9.99 ms | 9.93 ms | 4.71 ms |
| **`rt_enabled = false` in pack (Horizon RT still on)** | **29.4** | 25.4 | 33.59 ms | 10.38 ms | 9.47 ms | 4.86 ms |

At 32 chunks, enabling `HORIZON_RAY_TRACING=1` holds frame time around `30–33 ms` (`29.4–32.1 FPS`) even when `rt_enabled = false` inside RPhoton, while RPhoton's own passes stay at `8.7–9.9 ms` (`1` to `8` RT GI samples all land at `29.4–30.1 FPS`). Disable Ray Tracing in Horizon settings or lower render distance to get `120–143 FPS` at 32 chunks.
