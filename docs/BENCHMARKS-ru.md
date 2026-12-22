[English](BENCHMARKS.md) | **Русский** · [Назад к README](../README-ru.md)

# Бенчмарк RPhoton 0.1.0-beta (1920×1080, RD=12)

Аппаратные замеры затрат GPU (Vulkan timestamp queries) и реального FPS без лимита кадров для всех профилей и **71 параметра** **RPhoton `0.1.0-beta`** на **Horizon (Shader API 0.2)**.

## Стенд и методика

- **Видеокарта:** NVIDIA GeForce RTX 4060 Ti (Vulkan, драйвер `620.85.02`)
- **Процессор:** Intel Core i5-12400F
- **ОС:** Linux
- **Разрешение и дальность:** `1920×1080`, дальность прорисовки `12` чанков, FPS без лимита (`maxFps=260`, VSync выкл., `batteryMode=false`, `still=False`)
- **Сцена:** детерминированный тестовый вид из [`tools/e2e/rphoton_bench.py`](../tools/e2e/rphoton_bench.py), который одновременно нагружает все подсистемы шейдера: открытый ландшафт, озеро 40×32 с водой и водорослями, траву и листву, витражи, блоки золота и железа, теневую колонну, портал Незера, 4 цветных источника света, 3 сущности и объёмные облака.
- **Методика:** двухфазный замер по методике Horizon. Сначала при `gpu-passes off` снимают честные Real FPS, 1% low и `GPU p50`, затем при лёгком `gpu-passes on` фиксируют аппаратные медианы проходов RPhoton с линейной термо-компенсацией базы. Дрейф чистых проходов по всей матрице из 78 конфигураций составил `+0.85%` (порог шума `±0.01 мс`).

> Отрицательное значение `Δ GPU` (например, `shadow_resolution = 1024` или `blocky_clouds`) означает **ускорение** относительно базовой настройки (`2048` или объёмных облаков). Положительное `Δ GPU` показывает, сколько миллисекунд GPU съедает включённая опция.

---

## 1. Профили и RT-пресеты против Vanilla Horizon

| Конфигурация | Real FPS | 1% low | GPU p50 (мс) | Проходы RPhoton (мс) | CPU p50 (мс) | Δ GPU vs Vanilla |
|---|---:|---:|---:|---:|---:|---:|
| **Vanilla Horizon (без шейдеров)** | **2753.8** | 820.6 | **0.30** | 0.00 | 0.28 | 0.00 мс |
| Профиль: **Low** (RT Выкл) | **166.7** | 82.2 | **4.88** | 4.14 | 1.80 | +3.84 мс |
| Профиль: **Medium** (RT Выкл) | **172.2** | 112.8 | **5.44** | 4.45 | 1.87 | +4.16 мс |
| Профиль: **High** (RT Выкл) | **173.2** | 112.9 | **5.46** | 4.69 | 1.73 | +4.39 мс |
| Профиль: **Ultra** (RT Выкл) | **159.2** | 101.8 | **6.12** | 5.15 | 1.87 | +4.85 мс |
| Профиль: **High + RT по умолчанию (`RT AO Only`)** | **125.9** | 80.2 | **7.63** | 6.57 | 1.66 | +6.27 мс |
| Профиль: **Ultra + RT по умолчанию (`RT AO Only`)** | **122.3** | 83.3 | **8.00** | 6.83 | 1.87 | +6.53 мс |
| Профиль: **Ultra + `RT AO + Indirect GI` (2 луча)** | **115.7** | 93.2 | **8.42** | 7.26 | 1.92 | +6.96 мс |

---

## 2. 20 самых тяжёлых параметров

Таблица отсортирована по убыванию чистого времени GPU-проходов (`Δ GPU мс`, точность `±0.01 мс`). Для RT-опций базой служила конфигурация `High + RT по умолчанию` (`6.57 мс` проходов), для классических опций Photon взяли `Ultra (RT Выкл)` (`5.15 мс` проходов).

| # | Параметр | Категория | Δ GPU (мс) | Расч. Δ FPS | Главный затронутый проход |
|---:|---|---|---:|---:|---|
| 1 | `shadow_resolution`: `4096` (vs `2048`) | Освещение и тени | **+2.16 мс** | **-48.1** | `Half-res volumetric fog` (+1.01 мс), `translucent shadow` (+0.62 мс) |
| 2 | `rt_enabled` (весь Hardware RT по умолчанию) | Свои (RT) | **+1.88 мс** | **-47.3** | `World, pack terrain` (+0.91 мс), `World after copy` (+0.54 мс) |
| 3 | `shadows` (карты теней полностью) | Освещение и тени | **+1.66 мс** | **-71.7** | `Native shader pack shadow` (+0.62 мс), `Half-res VL` (+0.31 мс) |
| 4 | `rt_gi_mode`: `+ Indirect GI` (8 лучей) vs `RT AO Only` | Свои (RT) | **+1.60 мс** | **-26.2** | `Half-res ambient occlusion` (+1.38 мс), `À-Trous` (+0.18 мс) |
| 5 | `rt_gi_mode`: `+ Indirect GI` (4 луча) vs `RT AO Only` | Свои (RT) | **+0.92 мс** | **-16.5** | `Half-res ambient occlusion` (+0.68 мс), `À-Trous` (+0.18 мс) |
| 6 | `rt_block_lights` (RT-свет блоков) | Свои (RT) | **+0.90 мс** | **-20.1** | `World, pack terrain` (+0.75 мс), `World after copy` (+0.12 мс) |
| 7 | Все объёмные и планарные облака (5 слоёв) | Небо и облака | **+0.71 мс** | **-24.6** | `Quarter-res volumetric clouds` (+0.46 мс), `Cloud shadow` (+0.12 мс) |
| 8 | `shadow_resolution`: `3072` (vs `2048`) | Освещение и тени | **+0.65 мс** | **-17.8** | `translucent shadow` (+0.26 мс), `opaque shadow` (+0.22 мс) |
| 9 | `rt_gi_mode`: `+ Indirect GI` (2 луча) vs `RT AO Only` | Свои (RT) | **+0.51 мс** | **-9.8** | `Half-res ambient occlusion` (+0.31 мс), `À-Trous` (+0.18 мс) |
| 10 | `shadow_color_opt` (цветные тени витражей) | Освещение и тени | **+0.45 мс** | **-14.9** | `Half-res volumetric fog` (+0.24 мс), `World, pack terrain` (+0.13 мс) |
| 11 | `rt_refraction` (Snell RT-преломление воды) | Свои (RT) | **+0.42 мс** | **-8.8** | `World after copy` (+0.42 мс) |
| 12 | `vl_fog_opt` (объёмный туман, без RT) | Туман и объёмный свет | **+0.40 мс** | **-13.1** | `Half-res volumetric fog` (+0.40 мс) |
| 13 | `rt_gi_mode`: `+ Indirect GI` (1 луч) vs `RT AO Only` | Свои (RT) | **+0.39 мс** | **-7.6** | `À-Trous` (+0.18 мс), `Half-res ambient occlusion` (+0.13 мс) |
| 14 | `rt_reflections_mode`: `Full (+Entities)` vs `Off` | Свои (RT) | **+0.39 мс** | **-8.1** | `World after copy` (+0.22 мс), `HDR composite` (+0.16 мс) |
| 15 | `clouds_cumulus` (кучевые облака) | Небо и облака | **+0.38 мс** | **-12.5** | `Quarter-res volumetric clouds` (+0.32 мс), `Sky map` (+0.07 мс) |
| 16 | `rt_shadows_mode`: `Contact + Colored` vs `Off` | Свои (RT) | **+0.37 мс** | **-7.7** | `World after copy` (+0.20 мс), `World, pack terrain` (+0.17 мс) |
| 17 | `rt_reflections_mode`: `Solid + Water` vs `Off` | Свои (RT) | **+0.34 мс** | **-7.1** | `World after copy` (+0.19 мс), `HDR composite` (+0.16 мс) |
| 18 | `reflections` (все отражения, без RT) | Материалы и вода | **+0.32 мс** | **-10.3** | `World after copy` (+0.20 мс), `Specular prefilter` (+0.06 мс) |
| 19 | `shadow_distance`: `256` (vs `128`) | Освещение и тени | **+0.28 мс** | **-8.2** | `Native shader pack shadow` (+0.23 мс) |
| 20 | `rt_shadows_mode`: `Full Sun & Moon` vs `Off` | Свои (RT) | **+0.26 мс** | **-5.4** | `World, pack terrain` (+0.22 мс), `World after copy` (+0.04 мс) |

---

## 3. Подробная разбивка по категориям

### 3.1 Свои (аппаратная трассировка лучей, база `High + RT по умолчанию`, `6.57 мс` / `125.9 FPS`)

| Параметр | Δ GPU (мс) | Комментарий / главный проход |
|---|---:|---|
| `rt_enabled` (весь RT по умолчанию vs Выкл) | **+1.88 мс** | `High RT Выкл` `173.2 FPS` → `High + RT` `125.9 FPS` |
| `rt_block_lights` (RT-свет блоков) | **+0.90 мс** | `World, pack terrain` (+0.75 мс), `World after copy` (+0.12 мс) |
| `rt_refraction` (Snell RT-преломление) | **+0.42 мс** | `World after copy` (+0.42 мс) |
| `rt_reflections_mode`: `Full (+Entities)` vs `Off` | **+0.39 мс** | `World after copy` (+0.22 мс), `HDR composite` (+0.16 мс) |
| `rt_reflections_mode`: `Solid + Water` vs `Off` | **+0.34 мс** | Отражения сущностей добавляют всего `+0.05 мс` |
| `rt_reflection_distance`: `32` (vs `128`) | **-0.19 мс** | `World after copy` (-0.20 мс) |
| `rt_reflection_distance`: `256` (vs `128`) | **~0.00 мс** | В пределах шума (`±0.02 мс`, ограничено радиусом TLAS) |
| `rt_shadows_mode`: `Full Sun & Moon` vs `Off` | **+0.26 мс** | `World, pack terrain` (+0.22 мс) |
| `rt_shadows_mode`: `Contact + Colored` vs `Off` | **+0.37 мс** | `World after copy` (+0.20 мс), `World, pack terrain` (+0.17 мс) |
| `lpv_vl_on` (цветной объёмный туман в RT) | **+0.22 мс** | `Half-res volumetric fog` (+0.25 мс, стратифицированная выборка) |
| `rt_gi_mode`: `RT AO Only` vs `Off` (GTAO) | **~0.00 мс** | Стоит столько же, сколько экранный GTAO (`0.161` vs `0.163 мс`) |
| `rt_gi_mode`: `+ Indirect GI` (`1` / `2` / `4` / `8` лучей) | **+0.39 / +0.51 / +0.92 / +1.60 мс** | `+0.18 мс` À-Trous денойзер + `~0.17 мс` за каждый луч |

### 3.2 Освещение и тени (база `Ultra RT Выкл`, `5.15 мс` / `159.2 FPS`)

| Параметр | Δ GPU (мс) | Главный проход |
|---|---:|---|
| `shadows` (карты теней целиком) | **+1.66 мс** | `Native shader pack shadow` (+0.62 мс), `Half-res VL` (+0.31 мс) |
| `shadow_resolution`: `1024` (vs `2048`) | **-0.46 мс** | `Native shader pack shadow` (-0.20 мс), `Half-res VL` (-0.19 мс) |
| `shadow_resolution`: `3072` (vs `2048`) | **+0.65 мс** | `translucent shadow` (+0.26 мс), `opaque shadow` (+0.22 мс) |
| `shadow_resolution`: `4096` (vs `2048`) | **+2.16 мс** | `Half-res volumetric fog` (+1.01 мс), `translucent shadow` (+0.62 мс) |
| `shadow_distance`: `64` (vs `128`) | **-0.37 мс** | `Native shader pack shadow` (-0.34 мс) |
| `shadow_distance`: `256` (vs `128`) | **+0.28 мс** | `Native shader pack shadow` (+0.23 мс) |
| `shadow_color_opt` (цветные тени витражей) | **+0.45 мс** | `Half-res volumetric fog` (+0.24 мс), `World, pack terrain` (+0.13 мс) |
| `shadow_pcf` (мягкие PCF-тени) | **+0.25 мс** | `World, pack terrain` (+0.14 мс), `World after copy` (+0.09 мс) |
| `cloud_shadows` (тени от облаков) | **+0.19 мс** | `Cloud shadow & coverage map` (+0.12 мс) |
| `shader_ao_opt`: `GTAO` / `SSAO` vs `Off` | **+0.14 / +0.13 мс** | `World, pack terrain` (+0.07 мс), `Half-res AO` (+0.07 мс) |
| `shadow_vps_opt` (переменная полутень VPS) | **+0.04 мс** | `World, pack terrain` (+0.03 мс) |
| `sh_skylight` (SH-освещение неба) | **+0.03 мс** | `World, pack terrain` (+0.04 мс) |
| `colored_lights_opt`, `sss_sheen` | **~0.01 мс** | Почти бесплатно |

### 3.3 Небо, облака и туман

| Параметр | Δ GPU (мс) | Главный проход |
|---|---:|---|
| Все 5 слоёв объёмных и планарных облаков | **+0.71 мс** | `Quarter-res volumetric clouds` (+0.46 мс) |
| `blocky_clouds` (квадратные vs объёмные) | **-0.63 мс** | `Quarter-res volumetric clouds` (-0.44 мс), `Sky map` (-0.11 мс) |
| `clouds_cumulus` (кучевые облака) | **+0.38 мс** | `Quarter-res volumetric clouds` (+0.32 мс) |
| `clouds_cirrus` / `altocumulus` / `congestus` | **+0.11 / +0.09 / +0.03 мс** | `Cloud shadow` / `Quarter-res clouds` |
| `vl_fog_opt` (объёмный туман, без RT) | **+0.40 мс** | `Half-res volumetric fog` (+0.40 мс) |
| `air_fog_colored_shafts_opt` (цветные лучи VL) | **+0.23 мс** | `Half-res volumetric fog` (+0.24 мс) |
| `border_fog` (дальний туман границ) | **+0.22 мс** | `World, pack terrain` (+0.22 мс) |
| `crepuscular_rays_on`, `rainbows_on`, `air_fog_cloudy_noise`, `bloomy_fog` | **~0.01 мс** | Почти бесплатно |

### 3.4 Материалы, отражения, вода, постобработка, ночь и дождь

| Параметр | Δ GPU (мс) | Комментарий / главный проход |
|---|---:|---|
| `reflections` (все отражения, без RT) | **+0.32 мс** | `World after copy` (+0.20 мс), `Specular prefilter` (+0.06 мс) |
| `rain_puddles` (лужи в дождь) | **+0.24 мс** | `HDR scene composite` (+0.11 мс) |
| `specular_mapping` (карты блеска LabPBR) | **+0.20 мс** | `World, pack terrain` (+0.08 мс), `Specular prefilter` (+0.06 мс) |
| `environment_reflections_opt` (SSR) | **+0.18 мс** | `World after copy` (+0.15 мс) |
| `water_caustics_opt` (каустика воды) | **+0.17 мс** | `World, pack terrain` (+0.10 мс), `World after copy` (+0.07 мс) |
| `taa` (темпоральное сглаживание) | **+0.16 мс** | `Temporal anti-aliasing (TAA)` (+0.15 мс) |
| `motion_blur_on` (размытие движения) | **+0.13 мс** | `Motion blur` (+0.12 мс) |
| `stars_on` (звёзды ночью) | **+0.11 мс** | `HDR composite` (+0.05 мс), `sky_stage` (+0.04 мс) |
| `dof_on` (глубина резкости) | **+0.09 мс** | `Depth of field` (+0.10 мс) |
| `tonemap_mode`: `ACES Full` (vs `Lottes`) | **+0.09 мс** | `Bloom blend & tonemapping` (+0.06 мс) |
| `cas_on` (резкость FidelityFX CAS) | **+0.08 мс** | `FidelityFX CAS & 8-bit dithering` (+0.08 мс) |
| `ssr_roughness_support` (шероховатые отражения) | **+0.07 мс** | Детерминированный мип-префильтр (`+0.06 мс`) |
| `auto_exposure_mode`: `Histogram` (vs `Off`) | **+0.06 мс** | `Auto-exposure & focus tracking` (+0.06 мс) |
| `bloom_on` (пирамида блума CoD AW) | **+0.05 мс** | `Bloom tile 0 downsample` (+0.03 мс) |
| `water_waves`, `normal_mapping`, `fxaa_on` | **+0.03–0.04 мс** | Минимальное влияние |
| `pom`* (ванильные текстуры), `waving_*`, `water_parallax`, `water_displacement`, `water_refraction` (без RT), `sky_reflections`, `fancy_nether_portal`, `vignette_on`, `purkinje_shift_on`, `galaxy_on`, `aurora_normal` | **≤ 0.01 мс** | *Стоимость `pom` растёт с ресурспаками с картами высот |

---

## 4. Разбивка по проходам GPU (`0.1.0-beta`)

| Проход GPU | High + RT по умолч. (`6.57 мс`) | Ultra + RT GI 2 луча (`7.26 мс`) | Ultra, RT Выкл (`5.15 мс`) |
|---|---:|---:|---:|
| `[engine] World, pack terrain` | **1.719 мс** (26.2%) | **1.711 мс** (23.6%) | **0.933 мс** (18.1%) |
| `[engine] World after copy` (вода/стекло) | **0.952 мс** (14.5%) | **0.990 мс** (13.6%) | **0.510 мс** (9.9%) |
| `[engine] Native shader pack shadow` | **0.613 мс** (9.3%) | **0.614 мс** (8.5%) | **0.624 мс** (12.1%) |
| `[shader] Half-res volumetric fog` | **0.426 мс** (6.5%) | **0.615 мс** (8.5%) | **0.413 мс** (8.0%) |
| `[shader] Quarter-res volumetric clouds` | **0.500 мс** (7.6%) | **0.503 мс** (6.9%) | **0.503 мс** (9.8%) |
| `[shader] HDR scene composite & debug views` | **0.474 мс** (7.2%) | **0.475 мс** (6.5%) | **0.313 мс** (6.1%) |
| `[engine] Native shader pack translucent shadow` | **0.269 мс** (4.1%) | **0.272 мс** (3.8%) | **0.276 мс** (5.4%) |
| `[shader] Half-res ambient occlusion` | **0.161 мс** (2.5%) | **0.456 мс** (6.3%) | **0.163 мс** (3.2%) |
| `[shader] RT GI À-Trous (4 прохода суммарно)` | **0.042 мс** (0.6%) | **0.220 мс** (3.0%) | **0.042 мс** (0.8%) |
| `[shader] Temporal anti-aliasing (TAA)` | **0.189 мс** (2.9%) | **0.190 мс** (2.6%) | **0.188 мс** (3.6%) |
| `[shader] sky_stage.wgsl` | **0.162 мс** (2.5%) | **0.163 мс** (2.2%) | **0.163 мс** (3.2%) |
| `[shader] Cloud shadow & coverage map` | **0.140 мс** (2.1%) | **0.139 мс** (1.9%) | **0.140 мс** (2.7%) |
| `[shader] Omnidirectional sky map` | **0.135 мс** (2.1%) | **0.134 мс** (1.9%) | **0.135 мс** (2.6%) |
| `[shader] FidelityFX CAS & 8-bit dithering` | **0.126 мс** (1.9%) | **0.125 мс** (1.7%) | **0.125 мс** (2.4%) |
| `[shader] Temporal cloud upscaling` | **0.107 мс** (1.6%) | **0.107 мс** (1.5%) | **0.107 мс** (2.1%) |
| `[shader] Bloom blend, exposure & tonemap` | **0.087 мс** (1.3%) | **0.087 мс** (1.2%) | **0.087 мс** (1.7%) |
| `[engine] World, entity surface` | **0.068 мс** (1.0%) | **0.070 мс** (1.0%) | **0.037 мс** (0.7%) |
| `[shader] FXAA v3.11` | **0.068 мс** (1.0%) | **0.068 мс** (0.9%) | **0.067 мс** (1.3%) |
| `[shader] Specular prefilter mip2` | **0.066 мс** (1.0%) | **0.064 мс** (0.9%) | **0.062 мс** (1.2%) |

---

## 5. Настройка FPS и запуск замера

- **С включённым RT:** выключите `rt_block_lights` (`-0.90 мс`, `+20 FPS`) и `rt_refraction` (`-0.42 мс`). Останутся RT-тени, RT-отражения и `RT AO Only`, а FPS вырастет выше `155`.
- **Без RT:** оставьте `shadow_resolution` на `2048` или `1024` (вариант `4096` добавляет `+2.16 мс`), переключите облака на `blocky_clouds` (`-0.63 мс`) или уменьшите `shadow_distance` до `64` (`-0.37 мс`).
- **Нет смысла выключать ради FPS:** `RT AO Only` (`0.00 мс` против GTAO), `ssr_roughness_support` (`+0.07 мс`), `bloom_on` (`+0.05 мс`), `shadow_vps_opt` (`+0.04 мс`), `water_waves` (`+0.04 мс`), `normal_mapping` (`+0.03 мс`).

Запуск бенчмарка:

```sh
python3 -m tools.e2e.rphoton_bench --width 1920 --height 1080
```

---

## 6. Реальный мир на 32 чанках (`0.1.1-beta`)

Замер в полноценном сгенерированном мире (`seed = 12345`, высота окна `1920×1044`, дальность прорисовки `32` чанка, `shadowCache = false`, `3 725` чанков, `31 917` секций, `2 341` рисуемая секция, `93–111` мобов, `4 873` block entities): залив океана, тёмный лес, снежные горы и объёмные облака. Железо то же: RTX 4060 Ti (`620.85.02`) и i5-12400F.

### Без RT в Horizon (`HORIZON_RAY_TRACING=0`)

| Конфигурация | Real FPS | 1% low | Frame p50 | GPU p50 | Проходы RPhoton | CPU p50 |
|---|---:|---:|---:|---:|---:|---:|
| **Vanilla Horizon (32 чанка)** | **967.5** | 537.1 | 1.00 мс | 0.97 мс | 0.00 мс | 0.45 мс |
| **Low** (RT выкл.) | **142.9** | 81.7 | 7.01 мс | 6.69 мс | 6.01 мс | 2.51 мс |
| **Medium** (RT выкл.) | **136.3** | 86.0 | 7.30 мс | 6.97 мс | 6.42 мс | 2.08 мс |
| **High** (RT выкл.) | **131.7** | 82.6 | 7.55 мс | 7.03 мс | 6.58 мс | 2.11 мс |
| **Ultra** (RT выкл.) | **119.8** | 73.5 | 8.37 мс | 7.97 мс | 7.53 мс | 2.19 мс |

Заметные изменения относительно `Ultra` (`7.53 мс`, повторная проверка в конце `116.2 FPS` / `7.35 мс`):

| Опция | Real FPS | Проходы RPhoton | Δ проходов |
|---|---:|---:|---:|
| `shadows = false` | **138.7** | 5.06 мс | **-2.47 мс** |
| `shadow_resolution = 4096` | **87.0** | 9.59 мс | **+2.06 мс** |
| `shadow_distance = 256` | **93.8** | 8.76 мс | **+1.23 мс** |
| `shadow_distance = 64` | **133.0** | 6.62 мс | **-0.91 мс** |
| `shadow_color_opt = Off` | **129.6** | 6.66 мс | **-0.87 мс** |
| `border_fog = false` | **121.8** | 6.67 мс | **-0.86 мс** |
| Все облака выкл. | **132.8** | 6.68 мс | **-0.85 мс** |
| `vl_fog_opt = Off` | **130.6** | 6.69 мс | **-0.84 мс** |
| `reflections = false` | **126.9** | 6.94 мс | **-0.59 мс** |
| `water_caustics_opt = Off` | **125.3** | 6.98 мс | **-0.55 мс** |
| `shader_ao_opt = Off` | **124.3** | 7.03 мс | **-0.50 мс** |
| `shadow_ssrt_opt = Off` | **122.7** | 7.06 мс | **-0.47 мс** |

### С RT в Horizon (`HORIZON_RAY_TRACING=1`)

| Конфигурация | Real FPS | 1% low | Frame p50 | GPU p50 | Проходы RPhoton | CPU p50 |
|---|---:|---:|---:|---:|---:|---:|
| **High + RT по умолч. (`RT AO Only`)** | **32.1** | 28.7 | 30.20 мс | 10.49 мс | 8.72 мс | 4.98 мс |
| **Ultra + RT по умолч. (`RT AO Only`)** | **30.7** | 27.7 | 32.10 мс | 10.61 мс | 9.78 мс | 4.44 мс |
| **Ultra + `RT AO + Indirect GI` (2 луча)** | **30.1** | 21.6 | 32.27 мс | 9.99 мс | 9.93 мс | 4.71 мс |
| **`rt_enabled = false` в паке (RT Horizon вкл.)** | **29.4** | 25.4 | 33.59 мс | 10.38 мс | 9.47 мс | 4.86 мс |

На 32 чанках включённый `HORIZON_RAY_TRACING=1` держит кадр на уровне `30–33 мс` (`29.4–32.1 FPS`) даже при выключенном `rt_enabled` внутри RPhoton, хотя сами проходы RPhoton занимают `8.7–9.9 мс` (при `1–8` лучах RT GI выходит `29.4–30.1 FPS`). Для `120–143 FPS` на 32 чанках выключите RT в настройках Horizon или уменьшите дальность прорисовки.
