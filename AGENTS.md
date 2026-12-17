# RPhoton — Agent & Contributor Guide

**1:1 port of Photon Shaders** (SixthSurge) to **Horizon** (`id = "rphoton"`).

## 1. Port Goal, Attribution & Policy (CRITICAL)

- **Port Scope:** Faithful 1:1 recreation of Photon's visual pipeline, atmosphere, lighting, water, volumetric effects, post-processing, presets/profiles, and user settings inside Horizon.
- **Original License & Attribution (`MOD-POLICY.md` Promise #2):**
  - Photon Shaders is `Copyright © 2021-2025 Benjamin Stott ("SixthSurge")` under the **Photon Shaders License Agreement** (all rights reserved except as explicitly permitted).
  - You MUST include the upstream `LICENSE` notice in substantial copies, credit **Benjamin Stott ("SixthSurge")** and link the upstream Photon repository, and obey its redistribution clauses (do **not** redistribute Photon or derivative works on monetized platforms such as Modrinth/CurseForge or charge money without SixthSurge's explicit written permission).
  - Never include Minecraft/Mojang/Microsoft proprietary assets or game-data tables (`MOD-POLICY.md`).
- **Localization & Hygiene:**
  - Maintain strict key parity between English and Russian localizations (clean native Russian without English parentheticals; Photon's upstream `ru_RU.lang` is a useful reference).
  - Zero `eprintln!` spam; zero hardcoded personal host paths (`/home/...`), local instance names, or `.agents/` inside committed files.

## 2. Target Horizon Architecture (Shader API 0.2 & Optional Native Companion)

Verify with the repository layout (once scaffolded) whether `RPhoton` ships as a pure `.hshader` pack (`horizon-shaders.toml`), an OptiFine-format `shaders/` pack, or a hybrid `.hshader` + `.hmod` (`horizon-mod.toml`):

### Route A — Horizon Shader API 0.2 (`horizon-shaders.toml` / `.hshader`)
- **Single Source of Truth:** `horizon-shaders.toml` (`schema = 1`, `id = "rphoton"`, `api = "0.2"`, WGSL stages only — no C preprocessor, no GLSL).
- **Linear Light Contract (API 0.2):**
  - All colour values read/returned by WGSL stages are **linear light** (BT.709 by default; `1.0` = paper white), NOT gamma 2.2. Decode gamma constants with `pow(c, vec3(2.2))` and compute luminance via `frame.luminance`.
  - Keep `material` and `entity` alpha compliant with `coverage = "engine"` vs `"pack"` (`discard` is refused unless `coverage = "pack"`).
  - Lift shadows onto `frame.black_level` only after `[tonemap]` (Horizon handles `black_level` post-tonemap; pack reads it, does not re-apply it).
- **Frame, TAA Jitter & Temporal Buffers:**
  - `[frame] blend = "linear"` for physically accurate translucent light blending; `[frame] fog = "pack"` when the shader handles its own volumetric/aerial fog (`vanilla_fog(position)` remains available).
  - `[frame] jitter = "<option>"` enables sub-pixel Halton TAA offsets (`frame.jitter`, `frame.previous_jitter`) when using custom temporal passes (`TAA` / `TAAU`). Keep motion/reprojection consistent and **never emit `Inf`/`NaN`** into the frame (temporal history preserves infinities across frames).
- **Horizon Shader API 0.2 Limits & Keys (`shaders-reference-0.2.md`):**
  - Up to `40` `[[post]]` passes, `128` `[[options]]` (compiled as WGSL `override` constants), `16` `[[resource]]` entries (`keep = "view"` for temporal history / `<name>_previous`), `8` `[[textures]]` (`2D` or `depth = N` stacked `3D` PNGs, e.g. Worley/weather noise or LUTs, max 16 MiB RGBA8 per `3D` texture), and `24,000` naga expressions per stage.
  - Check `[entity]` / hand / particle coverage in the active Horizon build (`shaders-reference-0.2.md`: particles/first-person hand may fall outside `[entity]` depending on SDK revision — verify before relying on them).
  - Package bounds: manifest + named `.wgsl` files (≤ 256 KiB each) + `README.md`, `LICENSE`, `icon.png`, `<= 8 MiB` total `.hshader`.
  - Validate before launching Horizon:
    ```sh
    horizon-shader check . && horizon-shader pack .
    ```

### Route B — Native `.hmod` Companion / Custom `wgpu` Hooks (If Needed Beyond `.hshader`)
Only use `horizon-mod.toml` + Rust + `horizon-mod-render` where `.hshader` API 0.2 lacks a required Photon pass (e.g., voxel LPV / custom pre-world compute dispatch or unsupported stages):
- **Flat `.hmod` / No Mod `build.rs`:** Horizon rejects mod-owned `build.rs` (`E_NATIVE_BUILD_SCRIPT`). Keep modular Rust under `src/` and let `tools/build/package.py` inject `horizon-mod-api` (`.horizon/sdk/api/crates/horizon-mod-api`).
- **Strictly One Bundle:** Keep at most one `rphoton-*.hshader` in `shaderpacks/` (and at most one `rphoton-*.hmod` in `horizon-native-mods/` if using a native module).
- **Official Hooks & `horizon-mod-render`:**
  - Prefer `horizon_mod_render::render::{render_needs, world_views, world_view_drawn, world_drawn, hand_drawn}` via `HEAD` mixins before touching private engine internals (`Cargo.toml` cannot depend directly on `horizon-mod-render`).
  - `[[native.module]]` is ONLY allowed inside `crates/horizon-client/src/game/...` (never `horizon-client-render`), and external type extensions MUST use Extension Traits (`pub trait FooExt`), never inherent `impl Foo` (`E0116`).
- **Horizon Mixin AST Limits (`horizon-mixins`):**
  - Verify every target against the active SDK's `functions.json` (both present in `functions` and NOT in `refused` for body-rewriting mixins).
  - `HEAD` (including `cancellable = true`) bypasses AST rewriting; `RETURN` / `BEFORE_CALL` / `AFTER_CALL` / `WRAP_OPERATION` / `MODIFY_*` fail on `#[cfg(...)]`, unqualified macros (`format!`, `matches!`, `assert!`, `log::warn!`), `?`, closures, `async`, `unsafe`, or `impl Trait` / generic / `const` / `#[inline(always)]` signatures.
  - Helper files contain a single private safe function with **no `use` lines**; `WRAP_OPERATION` `$operation` specifies explicit `-> Ret` with no trailing comma; `RETURN` binds `$value` **before** `&mut *self`; `bindings` never project fields (`&mut *self.field`).
- **Threading & Size Discipline:**
  - Horizon game structs (`Game`, `World`, `ClientWorld`) are `!Send + !Sync`; render callbacks run on the render thread with `wgpu`. Use lock-free snapshots or short locks (never hold a `Mutex` across `game.integrated.call(...)` or GPU submission).
  - Keep modules modular and compact (target ≤ 400–600 lines; hard ceiling 700 lines) and never build `Debug`-string AST parsers (`format!("{:?}", ...)`).

## 3. Photon Subsystem Porting Map (1:1 Reference Checklist)

Port each Photon subsystem cleanly from GLSL/Iris semantics into Horizon's coordinate space, linear HDR pipeline, and reversed-Z `Depth32Float` depth buffer:

1. **Profiles, Settings & Properties:**
   - Profiles (`Low`, `Medium`, `High`, `Ultra`), screen hierarchy (`World`, `Lighting`, `Sky`, `Fog`, `Materials`, `Water`, `Post`, `Misc`), sliders, `block` / `item` / `entity` material ID mappings, and `en_us` / `ru_ru` strings.
2. **Dimensions (`world0` / `world-1` / `world1` equivalents):**
   - Check `frame.dimension` (`0` Overworld, `-1` Nether, `1` End, `2+` custom levels) plus `frame.has_skylight` / `frame.has_ceiling` / `frame.end_flash`.
3. **Atmosphere, Sky & Dynamic Weather:**
   - Rayleigh/Mie scattering + transmittance LUT (`scattering.dat` / precompute), daily weather temperature/humidity/wind variation (`debug_weather`), stars, galaxy, aurora, rainbows, crepuscular rays, lightning flash, End sky glow, and cloud layers (cumulus, cumulus congestus, altocumulus, cirrus, noctilucent, and optional blocky clouds) + cloud shadows.
4. **Lighting, Shadows & Ambient Occlusion:**
   - Sun/moon path tilt (`sun_path_rotation`), soft variable-penumbra shadows (`PCF` / `VPS` / `PCSS` + Peter-panning / light-leak bias), `SSRT` contact shadows, `SSAO` / `GTAO`, directional lightmaps, SH skylight, foliage/SSS sheen, handheld block light, and voxel/LPV colored block lighting (`[[lights]]` / `[[particle_lights]]` / compute volume).
5. **Surfaces, Reflections & Water:**
   - `LabPBR` normal + specular + `POM` / `[displacement]`, rain puddles, hardcoded specular/emission/SSS materials, water waves & animated normals, water refraction/caustics/absorption/Snell's window, water-edge highlight, and screen-space reflections (`SSR` / `[reflection]` / roughness support).
6. **Fog & Volumetrics:**
   - Air volumetric fog (Rayleigh + Mie + biome profiles + cloudy noise + colored light shafts), border/cave/bloomy fog, underwater volumetric absorption & scattering, Nether & End volumetric fog.
7. **Post-Processing & Camera:**
   - `TAA` / `TAAU` temporal accumulation + `FXAA` + `CAS` sharpening, CoD-style multi-pass downsampling/upsampling Bloom, Depth of Field, Motion Blur, auto/manual exposure + histogram, ACES/custom tonemapping curve, colour grading, vignette, and Purkinje night-vision shift.

## 4. Planned Repository Layout

Adapt cleanly as files are created (and keep this section synchronized with reality):
- `horizon-shaders.toml` (and/or `horizon-mod.toml`, `Cargo.toml` if native) — Single Source of Truth for pins, stages, options, and budgets.
- `LICENSE` & `README.md` — Photon upstream attribution + license terms + RPhoton documentation.
- `shaders/` (or `src/*.wgsl`) — Modular WGSL shader stages (`shared/`, `sky/`, `lighting/`, `surface/`, `fog/`, `post/`, `tonemap/`) + textures/LUTs (`textures/`).
- `src/` (if hybrid native `.hmod`) — Focused Rust modules (`lib.rs`, `render/`, `hooks/`, `ext/`).
- `assets/` & `lang/` — Localizations (`en_us` / `ru_ru`), pack icons, LUT textures.
- `tools/build/` — `package.py`, `pr_ready.py` (pre-flight checks: shader check, manifest/mixin/lang parity, hygiene, `.hshader`/`.hmod` archive verification).
- `tools/e2e/` — `rphoton_e2e.py`, `rphoton_harness.py`, and thematic `tests/` modules.

## 5. Testing, Frame-Exact Verification & Isolation

- **Strict Isolation (CRITICAL):**
  - `tools/e2e/rphoton_e2e.py` and `RPhotonHarness()` MUST run **isolated by default** (dedicated socket in `tempfile.gettempdir()`, `--workers 1`, temporary `--player-dir` and `HORIZON_SHADER_PACK` override). Never connect to `$XDG_RUNTIME_DIR/horizon-control.sock` or personal user worlds from automated tests or diagnostic scripts.
  - Poll `proc.poll()` while waiting for Horizon startup so crashes fail immediately instead of hanging; always shut down cleanly via `quit` (only fallback to `terminate()` after timeout). Never use hardcoded `/tmp/...` paths — always use `tempfile.gettempdir()`.
- **Deterministic Visual Verification:**
  - Verify shader changes with `cargo test` (math, LUT conversion, `.properties`/config parsing, colour-space helpers) plus isolated `1280x720` E2E captures in `tempfile.gettempdir()` using `HORIZON_STILL=1` + `horizon-ctl screenshot-sequence FRAMES STEP_MS PATH` under frozen time.
  - Assert real visual outputs and invariants (valid non-flat frame, zero `NaN`/magenta/black corruption, Day/Night/Rain/Underwater/Nether/End differentiation, preset/option toggle visual deltas, GPU pass budgets via `gpu-passes detail`).
- **Git Hygiene:** One logical, bisect-safe commit per completed step; keep `pr_ready.py --quick` passing before committing.

## 6. Verification Commands

```sh
horizon-shader check . && horizon-shader pack .
python3 tools/build/pr_ready.py --quick
python3 tools/e2e/rphoton_e2e.py --fast
python3 tools/e2e/rphoton_e2e.py
```
