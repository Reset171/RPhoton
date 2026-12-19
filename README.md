# RPhoton

**RPhoton** (`id = "rphoton"`) — нативный 1:1 порт шейдер-пака **Photon Shaders** от **Benjamin Stott («SixthSurge»)** на **Horizon Shader API 0.2** (WGSL, линейный свет / HDR) с опциональной аппаратной трассировкой лучей (вкладка `Custom` / `Свои`).

- Оригинальный репозиторий Photon Shaders: https://github.com/sixthsurge/photon
- Лицензия: [LICENSE](LICENSE) (Photon Shaders License Agreement, Copyright © 2021–2025 Benjamin Stott («SixthSurge»)).

> **Важно по условиям лицензии:** распространение Photon Shaders и производных работ на платформах с прямой или косвенной монетизацией авторов (Modrinth, CurseForge и аналоги) и взимание платы за копии запрещены без явного письменного разрешения SixthSurge. Подробные условия см. в [LICENSE](LICENSE).

## Установка для игроков

1. Скачайте нужную версию из релиза (обе собираются из одного исходного пакета):
   - `rphoton-0.1.0-en.hshader` — английский интерфейс (`RPhoton`).
   - `rphoton-0.1.0-ru.hshader` — русский интерфейс (`RPhoton (RU)`, включая вкладку `Свои`, описания и значения списков).
2. Поместите выбранный `.hshader` в папку `shaderpacks/` вашего инстанса Horizon (требуется поддержка **Shader API 0.2**).
3. В игре откройте **Настройки → Настройки видео → Шейдеры → Наборы шейдеров** и выберите `RPhoton` или `RPhoton (RU)`.

> **По умолчанию** в разделе `Custom` / `Свои` включён режим **`RT AO Only`** (`Только RT AO`) без непрямого освещения (`Indirect GI`), а для шероховатых отражений используется детерминированная мип-пирамида без стохастического шума. При желании одноотскоковый цветной `RT AO + Indirect GI` (с бесшовным кросс-тайловым À-Trous денойзом) включается там же вручную.

## Структура репозитория

- `pack/` — чистый пакет шейдера Horizon Shader API 0.2 (`horizon-shaders.toml`, WGSL-модули, текстуры/LUT, `LICENSE`, `README.md`).
- `lang/` — словари локализации `en_us.json` и `ru_ru.json` с полным паритетом ключей (233 ключа: вкладки, опции, описания, значения списков).
- `tools/build/` — конвертер ресурсов из эталонного Photon (`convert_assets.py`), упаковщик EN/RU `.hshader` и установщик в инстанс (`package.py`), предполётная проверка (`pr_ready.py`).
- `tools/parity/` — прямые GPU-пробы `GLSL` оригинала против `WGSL` порта (`wgpu` + `glslc`).
- `tools/e2e/` — изолированный E2E-стенд и попиксельная/поэтапная сверка (`SSIM`, `PSNR`, `MAE`, `ΔE2000`, `DEBUG_VIEW`, `rt_e2e_verify.py`).

## Реализованные подсистемы (1:1 с Photon + RT)

- **Атмосфера и небо:** предвычисленный 3D LUT рассеяния Рэлея/Ми (`scattering_f16`), всенаправленная карта неба (`sky_map`) и SH-редукция, звёзды, галактика, полярное сияние, радуги, сумеречные лучи, вспышки молнии и Энда, суточная и биомная погода.
- **Облака:** объёмные кучевые, мощно-кучевые, высококучевые, перистые, серебристые и опциональные блочные облака, четверть-разрешённый реймарш с временным апскейлингом и картой теней облаков.
- **Освещение, тени и материалы:** PCSS/VPS мягкие и цветные тени, контактные тени SSRT, GTAO/SSAO с изогнутыми нормалями, SH-освещение неба, SSS-листва, LabPBR normal/specular/POM, лужи в дождь, цветное блочное и ручное освещение (`[[lights]]`, `[[particle_lights]]`), сущности (`[entity]`).
- **Вода, туман и измерения:** волны Герстнера, параллакс, преломление, каустика, SSR/небесные отражения с детерминированным мип-префильтром для шероховатых материалов, объёмный туман Оверворлда/подводный/Энда, атмосферный и пещерный/граничный туман, полный Незер и Энд, осадки (`[weather]`).
- **Постобработка и профили:** TAA (Catmull-Rom + YCoCg variance clipping), автоэкспозиция (Off / Simple / 32-bin Histogram), 12-проходная CoD AW пирамида блума + Bloomy Fog, опциональные DoF и Motion Blur, виньетка, цветокоррекция с хроматической адаптацией Брэдфорда, все 10 тонмапперов Photon (Lottes, ACES Fit, ACES Full, Hejl 2015, Hejl Burgess, Tech, Uncharted 2, Ozius, Reinhard, Reinhard Jodie), FXAA v3.11, FidelityFX CAS + 8-bit дизеринг, профили `Low` / `Medium` / `High` / `Ultra`.
- **Аппаратная трассировка лучей (`Custom` / `Свои`):** RT-отражения (`Off` / `Solid + Water` / `Full (+Entities)`, включая экранное переиспользование воды Photon и `384×216` `sky_map` для более чётких облаков в зеркалах), RT-тени солнца и луны с цветным стеклом, RT AO (по умолчанию **`RT AO Only`**) и опциональный `RT AO + Indirect GI` (с кросс-тайловым адаптивным À-Trous `1 → 2 → 4 → 1` без доп. VRAM), RT-свет блоков и физическое RT-преломление Снелла. При недоступности RT в Horizon автоматически работает стандартный Photon.

> **Ограничения самого Horizon при RT:** по умолчанию RT-сцена (TLAS) строится на `8` чанков (`128` блоков) вокруг камеры — для более дальних отражений можно задать переменную окружения `HORIZON_RT_CHUNKS` (например `16`, ценой CPU). В виде от первого лица модель локального игрока попадает только в проход теней (в **F5** она отображается в RT-отражениях).

## Проверка и сборка

```sh
horizon-shader check pack && horizon-shader pack pack
python3 -m tools.build.pr_ready --quick
python3 -m tools.build.package --lang all --install
python3 -m tools.build.package --lang en --install
python3 -m tools.build.package --lang ru --install
cargo test --manifest-path tools/parity/Cargo.toml
python3 -m tools.e2e.rt_e2e_verify
python3 -m tools.e2e.rphoton_e2e --photon-dir /path/to/photon --fast
python3 -m tools.e2e.test_profiles
```

В `tools/build/package.py` при `--lang all` создаются оба архива в `dist/` (`rphoton-0.1.0-en.hshader` и `rphoton-0.1.0-ru.hshader`), а по умолчанию в инстанс `rphoton` ставится RU-сборка (можно выбрать `--install-lang en`).
