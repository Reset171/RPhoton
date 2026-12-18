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

## Реализованные подсистемы (1:1 с Photon)

- **Атмосфера и небо:** предвычисленный 3D LUT рассеяния Рэлея/Ми (`scattering_f16`), всенаправленная карта неба (`sky_map`) и SH-редукция, звёзды, галактика, полярное сияние, радуги, сумеречные лучи, вспышки молнии и Энда, суточная и биомная погода.
- **Облака:** объёмные кучевые, мощно-кучевые, высококучевые, перистые, серебристые и опциональные блочные облака, четверть-разрешённый реймарш с временным апскейлингом и картой теней облаков.
- **Освещение, тени и материалы:** PCSS/VPS мягкие и цветные тени, контактные тени SSRT, GTAO/SSAO с изогнутыми нормалями, SH-освещение неба, SSS-листва, LabPBR normal/specular/POM, лужи в дождь, цветное блочное и ручное освещение (`[[lights]]`, `[[particle_lights]]`), сущности (`[entity]`).
- **Вода, туман и измерения:** волны Герстнера, параллакс, преломление, каустика, SSR/небесные отражения, объёмный туман Оверворлда/подводный/Энда, атмосферный и пещерный/граничный туман, полный Незер и Энд, осадки (`[weather]`).
- **Постобработка и профили:** TAA (Catmull-Rom + YCoCg variance clipping), автоэкспозиция (Off / Simple / 32-bin Histogram), 12-проходная CoD AW пирамида блума + Bloomy Fog, опциональные DoF и Motion Blur, виньетка, цветокоррекция с хроматической адаптацией Брэдфорда, все 10 тонмапперов Photon (Lottes, ACES Fit, ACES Full, Hejl 2015, Hejl Burgess, Tech, Uncharted 2, Ozius, Reinhard, Reinhard Jodie), FXAA v3.11, FidelityFX CAS + 8-bit дизеринг, профили `Low` / `Medium` / `High` / `Ultra`, локализации `en_us` и `ru_ru`.

## Проверка и сборка

```sh
horizon-shader check pack && horizon-shader pack pack
python3 -m tools.build.pr_ready
python3 -m tools.build.package --install
PHOTON_DIR=/path/to/photon cargo test --manifest-path tools/parity/Cargo.toml
python3 -m tools.e2e.rphoton_e2e --photon-dir /path/to/photon --fast
python3 -m tools.e2e.test_profiles
```
