**English** | [Русский](README-ru.md)

# RPhoton

**RPhoton** (`id = "rphoton"`) is a native port of **Photon Shaders** by **Benjamin Stott ("SixthSurge")** to **Horizon Shader API 0.2** (WGSL, linear Rec.2020 HDR pipeline), with optional hardware ray tracing under the **`Custom`** tab.

- **Upstream Photon Shaders:** https://github.com/sixthsurge/photon
- **License:** [LICENSE](LICENSE) (Photon Shaders License Agreement, Copyright © 2021–2025 Benjamin Stott ("SixthSurge"))

---

## Screenshots

| | |
|---|---|
| ![Misty valley and lava fall](docs/screenshots/1.jpg) | ![Night village with warm block lights](docs/screenshots/2.jpg) |
| ![Morning lake reflections and volumetric clouds](docs/screenshots/3.jpg) | ![The End sky and obsidian pillars](docs/screenshots/4.jpg) |

---

## Installation

1. Download the `en` or `ru` build from **Releases**.
2. Drop the `.hshader` file into your Horizon instance's `shaderpacks/` directory (requires **Horizon Shader API 0.2**).
3. In-game, open **Options → Video Settings → Shaders → Shader Packs** and select `RPhoton` or `RPhoton (RU)`.

---

## Features

- **Atmosphere & Sky:** precomputed 3D Rayleigh/Mie scattering LUT (`scattering_f16`), omnidirectional sky map (`sky_map`) with SH irradiance reduction, stars, galaxy, aurora, rainbows, crepuscular rays, lightning & End flashes, and daily/biome weather variation.
- **Clouds:** volumetric cumulus, cumulus congestus, altocumulus, cirrus, noctilucent, and optional `Blocky Clouds` (`blocky_clouds`), rendered with quarter-res marching, temporal upscaling, and cloud shadow maps.
- **Lighting, Shadows & Materials:** soft PCF/VPS shadows, colored stained-glass shadows, GTAO/SSAO with bent normals, SH skylight, foliage SSS & sheen, LabPBR normal/specular/POM, rain puddles, colored block & handheld lighting (`[[lights]]`, `[[particle_lights]]`), and entity shading (`[entity]`).
- **Water, Fog & Dimensions:** Gerstner water waves, wave parallax, refraction, underwater caustics, SSR & sky reflections with deterministic rough-surface prefiltering, raymarched Overworld/underwater/End volumetric fog, colored blocklight fog (`lpv_vl_on`), border/cave fog, Nether & End dimensions, 20-step Nether portal parallax, and custom weather (`[weather]`).
- **Post-Processing & Profiles:** TAA (Catmull-Rom + YCoCg variance clipping), auto-exposure (`Off` / `Simple` / `32-bin Histogram`), 12-pass CoD AW bloom pyramid + Bloomy Fog, optional Depth of Field & Motion Blur, vignette, Purkinje shift, Bradford color grading, all 10 Photon tonemappers (`Lottes`, `ACES Fit`, `ACES Full`, `Hejl 2015`, `Hejl Burgess`, `Tech`, `Uncharted 2`, `Ozius`, `Reinhard`, `Reinhard Jodie`), FXAA v3.11, FidelityFX CAS + 8-bit dithering, and `Low` / `Medium` / `High` / `Ultra` profiles.
- **Hardware Ray Tracing (`Custom` tab):** RT reflections (`Off` / `Solid + Water` / `Full (+Entities)`), full & contact RT sun/moon shadows with stained-glass tinting and underwater absorption, `RT AO Only` / `RT AO + Indirect GI`, hardware-accelerated RT block lighting, and Snell RT water refraction.

---

## Benchmarks (`1920×1080`, RD=12)

Measured on **NVIDIA GeForce RTX 4060 Ti** + **Intel Core i5-12400F** (Linux, Vulkan, uncapped FPS, VSync off). Full per-option ablation across all **71 options**, per-pass GPU timings, and FPS tuning tips are available in [**docs/BENCHMARKS.md**](docs/BENCHMARKS.md).

| Configuration | Real FPS | 1% Low | GPU p50 (ms) | RPhoton Passes (ms) |
|---|---:|---:|---:|---:|
| **Vanilla Horizon (no shaders)** | **2753.8** | 820.6 | **0.30** | 0.00 |
| Profile: **Low** (RT Off) | **166.7** | 82.2 | **4.88** | 4.14 |
| Profile: **Medium** (RT Off) | **172.2** | 112.8 | **5.44** | 4.45 |
| Profile: **High** (RT Off) | **173.2** | 112.9 | **5.46** | 4.69 |
| Profile: **Ultra** (RT Off) | **159.2** | 101.8 | **6.12** | 5.15 |
| Profile: **High + Default RT (`RT AO Only`)** | **125.9** | 80.2 | **7.63** | 6.57 |
| Profile: **Ultra + Default RT (`RT AO Only`)** | **122.3** | 83.3 | **8.00** | 6.83 |
| Profile: **Ultra + `RT AO + Indirect GI` (2 spp)** | **115.7** | 93.2 | **8.42** | 7.26 |

---

## Known Horizon RT Notes

- By default, Horizon builds its ray-tracing TLAS for `8` chunks (`128` blocks) around the camera. For farther RT reflections, set `HORIZON_RT_CHUNKS` (e.g., `16`, at extra CPU cost).
- In first-person view, the local player model is only submitted to the shadow pass; switch to third-person (**F5**) to see yourself in RT reflections.

---

## Repository Layout

- `pack/` — Horizon Shader API 0.2 pack (`horizon-shaders.toml`, WGSL stages, LUTs/textures, `LICENSE`, `README.md`).
- `lang/` — `en_us.json` and `ru_ru.json` localization tables with strict key parity (`342` keys).
- `docs/` — hardware GPU/FPS benchmark report ([`BENCHMARKS.md`](docs/BENCHMARKS.md)).
- `tools/build/` — asset converter (`convert_assets.py`), EN/RU `.hshader` packager and instance installer (`package.py`), and pre-flight validation suite (`pr_ready.py`).
- `tools/parity/` — direct `GLSL` vs `WGSL` GPU parity probes (`wgpu` + `glslc`).
- `tools/e2e/` — isolated E2E verification harness, per-option GPU/FPS ablation benchmark (`rphoton_bench.py`), and visual parity suite (`SSIM`, `PSNR`, `MAE`, `ΔE2000`, `rt_e2e_verify.py`).
- `tools/java_capture_mod/` — minimal Fabric client mod for hidden-window, exact-pose Java Photon reference capture.

## Building & Verification

```sh
# Validate WGSL/manifest and build with horizon-shader
horizon-shader check pack && horizon-shader pack pack

# Quick checks (syntax, hygiene, line limits, lang parity, unit tests)
python3 -m tools.build.pr_ready --quick

# Build both EN and RU archives into dist/ and install to instance (default: ru)
python3 -m tools.build.package --lang all --install
# Build and install only English or Russian
python3 -m tools.build.package --lang en --install
python3 -m tools.build.package --lang ru --install

# GPU parity tests comparing original GLSL vs WGSL port
cargo test --manifest-path tools/parity/Cargo.toml

# Profile and per-option benchmark (1920x1080)
python3 -m tools.e2e.rphoton_bench --width 1920 --height 1080

# E2E verification for hardware RT and the Custom tab
python3 -m tools.e2e.rt_e2e_verify

# E2E parity run against original Photon (core scene subset)
python3 -m tools.e2e.rphoton_e2e --photon-dir /path/to/photon --fast

# E2E checks for profiles and post-processing options
python3 -m tools.e2e.test_profiles
```

Running `tools.build.package --lang all` produces both `rphoton-*-en.hshader` and `rphoton-*-ru.hshader` in `dist/` (use `--install-lang en` or `--install-lang ru` to choose which variant is deployed to your Horizon instance).

## Credits & License

RPhoton is a native Horizon port of **Photon Shaders** by **Benjamin Stott ("SixthSurge")**. All original shader design, atmosphere math, and lighting architecture belong to SixthSurge. See [LICENSE](LICENSE) for full terms.
