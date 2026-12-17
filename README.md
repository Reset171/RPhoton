# RPhoton

**RPhoton** (`id = "rphoton"`) — нативный 1:1 порт шейдер-пака **Photon Shaders** от **Benjamin Stott («SixthSurge»)** на **Horizon Shader API 0.2** (WGSL, линейный свет / HDR).

- Оригинальный репозиторий Photon Shaders: https://github.com/sixthsurge/photon
- Лицензия: [LICENSE](LICENSE) (Photon Shaders License Agreement, Copyright © 2021–2025 Benjamin Stott («SixthSurge»)).

> **Важно по условиям лицензии:** распространение Photon Shaders и производных работ на платформах с прямой или косвенной монетизацией авторов (Modrinth, CurseForge и аналоги) и взимание платы за копии запрещены без явного письменного разрешения SixthSurge. Подробные условия см. в [LICENSE](LICENSE).

## Структура репозитория

- `pack/` — чистый пакет шейдера Horizon Shader API 0.2 (`horizon-shaders.toml`, WGSL-модули, текстуры/LUT, `LICENSE`, `README.md`).
- `tools/build/` — конвертер ресурсов из эталонного Photon (`convert_assets.py`), упаковщик и установщик в инстанс (`package.py`), предполётная проверка (`pr_ready.py`).
- `tools/parity/` — прямые GPU-пробы `GLSL` оригинала против `WGSL` порта (`wgpu` + `glslc`).
- `tools/e2e/` — изолированный E2E-стенд и попиксельная/поэтапная сверка (`SSIM`, `PSNR`, `MAE`, `ΔE2000`, `DEBUG_VIEW`).

## Проверка и сборка

```sh
horizon-shader check pack && horizon-shader pack pack
python3 -m tools.build.pr_ready --quick
python3 -m tools.build.package --install
python3 -m tools.e2e.rphoton_e2e --fast
```
