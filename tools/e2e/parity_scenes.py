"""Built-in 50-scene visual parity suite covering Photon Shaders subsystems.

Generates world-agnostic pose specs (`poses.json`) using relative test rigs around
`origin` (plus an optional `forest_pose` for natural distant-terrain views).
All `/fill` and `/fillbiome` boxes stay well under Minecraft's 32768-block limit.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

CATEGORIES: tuple[str, ...] = (
    "sky",
    "weather",
    "lights",
    "water",
    "translucent",
    "materials",
    "entities",
    "fog_effects",
    "dimensions",
)

_STATIC_NBT = "NoAI:1b,Invulnerable:1b,Silent:1b,PersistenceRequired:1b"


def _pose(
    name: str,
    category: str,
    description: str,
    pos: tuple[float, float, float],
    rot: tuple[float, float],
    *,
    dimension: str = "overworld",
    time_ticks: int | None = 6000,
    weather: str = "clear",
    setup: list[str] | None = None,
    cleanup: list[str] | None = None,
    frames: int = 24,
    step_ms: float = 50.0,
    wait_ticks: int = 45,
    setup_wait_ticks: int = 14,
    reset_smooth: bool = False,
    gamemode: str = "spectator",
    effects: list[str] | None = None,
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "name": name,
        "category": category,
        "description": description,
        "dimension": dimension,
        "pos": [round(float(v), 4) for v in pos],
        "rot": [round(float(v), 4) for v in rot],
        "time_ticks": time_ticks,
        "weather": weather,
        "setup": list(setup or []),
        "cleanup": list(cleanup or []),
        "frames": int(frames),
        "step_ms": float(step_ms),
        "wait_ticks": int(wait_ticks),
        "setup_wait_ticks": int(setup_wait_ticks),
        "reset_smooth": bool(reset_smooth),
        "gamemode": gamemode,
    }
    if effects:
        spec["effects"] = list(effects)
    return spec


def _clear_arena(ox: int, oy: int, oz: int, r: int = 12, h: int = 12) -> list[str]:
    # (2r+1)^2 * (h+2) must stay <= 32768 (r=12, h=12 -> 25*25*14 = 8750).
    return [
        f"kill @e[type=!minecraft:player,x={ox},y={oy},z={oz},distance=..80]",
        f"fill {ox - r} {oy} {oz - r} {ox + r} {oy + h} {oz + r} minecraft:air",
        f"fill {ox - r} {oy - 1} {oz - r} {ox + r} {oy - 1} {oz + r} minecraft:stone_bricks",
    ]


def _mini_forest_setup(ox: int, oy: int, oz: int) -> list[str]:
    cmds = _clear_arena(ox, oy, oz, r=12, h=12)
    cmds.append(f"fill {ox - 12} {oy - 1} {oz - 12} {ox + 12} {oy - 1} {oz + 12} minecraft:grass_block")
    for tx, tz in ((-6, -8), (-2, -10), (4, -9), (8, -6), (-8, -4), (2, -5)):
        cmds.extend([
            f"fill {ox + tx} {oy} {oz + tz} {ox + tx} {oy + 5} {oz + tz} minecraft:spruce_log",
            f"fill {ox + tx - 2} {oy + 3} {oz + tz - 2} {ox + tx + 2} {oy + 4} {oz + tz + 2} minecraft:spruce_leaves[persistent=true]",
            f"fill {ox + tx - 1} {oy + 5} {oz + tz - 1} {ox + tx + 1} {oy + 6} {oz + tz + 1} minecraft:spruce_leaves[persistent=true]",
            f"setblock {ox + tx} {oy + 7} {oz + tz} minecraft:spruce_leaves[persistent=true]",
        ])
    cmds.append(f"fill {ox - 4} {oy} {oz - 3} {ox + 4} {oy} {oz - 1} minecraft:short_grass")
    return cmds


def _dark_room_setup(ox: int, oy: int, oz: int) -> list[str]:
    return [
        f"kill @e[type=!minecraft:player,x={ox},y={oy},z={oz},distance=..80]",
        f"fill {ox - 9} {oy - 1} {oz - 9} {ox + 9} {oy + 7} {oz + 9} minecraft:air",
        f"fill {ox - 7} {oy - 1} {oz - 8} {ox + 7} {oy + 6} {oz + 6} minecraft:stone_bricks",
        f"fill {ox - 6} {oy} {oz - 7} {ox + 6} {oy + 5} {oz + 5} minecraft:air",
        f"fill {ox - 6} {oy - 1} {oz - 7} {ox + 6} {oy - 1} {oz + 5} minecraft:white_concrete",
        f"fill {ox - 6} {oy} {oz - 7} {ox + 6} {oy + 5} {oz - 7} minecraft:white_concrete",
    ]


def _pool_setup(ox: int, oy: int, oz: int) -> list[str]:
    cmds = [
        f"kill @e[type=!minecraft:player,x={ox},y={oy},z={oz},distance=..80]",
        f"fill {ox - 10} {oy - 1} {oz - 10} {ox + 10} {oy + 9} {oz + 10} minecraft:air",
        f"fill {ox - 9} {oy - 7} {oz - 9} {ox + 9} {oy - 1} {oz + 9} minecraft:stone_bricks",
        f"fill {ox - 7} {oy - 6} {oz - 7} {ox + 7} {oy - 1} {oz + 7} minecraft:water",
        f"fill {ox - 7} {oy - 6} {oz - 7} {ox + 7} {oy - 6} {oz + 7} minecraft:sand",
        f"fill {ox - 3} {oy - 6} {oz - 3} {ox + 3} {oy - 6} {oz + 3} minecraft:prismarine_bricks",
        f"fill {ox - 7} {oy - 3} {oz + 3} {ox + 7} {oy - 3} {oz + 7} minecraft:sand",
        f"fill {ox - 7} {oy - 5} {oz + 3} {ox + 7} {oy - 4} {oz + 7} minecraft:stone_bricks",
        f"setblock {ox - 2} {oy - 5} {oz - 4} minecraft:sea_lantern",
        f"setblock {ox + 2} {oy - 5} {oz - 4} minecraft:sea_lantern",
        f"setblock {ox} {oy - 5} {oz} minecraft:sea_lantern",
        f"fill {ox - 5} {oy - 5} {oz - 5} {ox - 5} {oy - 3} {oz - 5} minecraft:kelp_plant",
        f"setblock {ox - 5} {oy - 2} {oz - 5} minecraft:kelp",
        f"fill {ox + 5} {oy - 5} {oz - 3} {ox + 5} {oy - 3} {oz - 3} minecraft:kelp_plant",
        f"setblock {ox + 5} {oy - 2} {oz - 3} minecraft:kelp",
        f"setblock {ox + 4} {oy - 5} {oz - 5} minecraft:sea_pickle[pickles=4,waterlogged=true]",
        f"setblock {ox - 3} {oy - 5} {oz - 2} minecraft:sea_pickle[pickles=4,waterlogged=true]",
    ]
    return cmds


def _cleanup_biome(ox: int, oy: int, oz: int, r: int = 16) -> list[str]:
    return [f"fillbiome {ox - r} {oy - 4} {oz - r} {ox + r} {oy + 12} {oz + r} minecraft:plains"]


def _build_sky_poses(
    ox: int, oy: int, oz: int, forest_pose: tuple[float, float, float, float, float] | None
) -> list[dict[str, Any]]:
    if forest_pose is not None:
        fx, fy, fz, fyaw, fpitch = forest_pose
        sunrise_pos, sunrise_rot = (fx, fy, fz), (-72.0, 3.0)
        morn_pos, morn_rot = (fx, fy, fz), (fyaw, fpitch)
        noon_pos, noon_rot = (fx, fy, fz), (fyaw, 8.0)
        sunset_pos, sunset_rot = (fx, fy, fz), (92.0, 3.0)
        sky_setup: list[str] = []
    else:
        sunrise_pos, sunrise_rot = (ox + 0.5, oy + 2.6, oz + 5.5), (-90.0, 2.0)
        morn_pos, morn_rot = (ox + 0.5, oy + 2.6, oz + 5.5), (180.0, 6.0)
        noon_pos, noon_rot = (ox + 0.5, oy + 2.6, oz + 5.5), (180.0, 8.0)
        sunset_pos, sunset_rot = (ox + 0.5, oy + 2.6, oz + 5.5), (90.0, 3.0)
        sky_setup = _mini_forest_setup(ox, oy, oz)

    return [
        _pose(
            "01_sky_sunrise_sun", "sky", "Восход с солнцем у горизонта",
            sunrise_pos, sunrise_rot, time_ticks=0, setup=sky_setup, frames=32, wait_ticks=85,
        ),
        _pose(
            "02_sky_morning_forest", "sky", "Утренний дальний лес от солнца (SSRT и тени облаков)",
            morn_pos, morn_rot, time_ticks=120, frames=32, wait_ticks=75,
        ),
        _pose(
            "03_sky_noon_overhead", "sky", "Ясный полдень",
            noon_pos, noon_rot, time_ticks=6000, frames=32, wait_ticks=60,
        ),
        _pose(
            "04_sky_sunset_sun", "sky", "Закат с солнцем у горизонта",
            sunset_pos, sunset_rot, time_ticks=12550, frames=32, wait_ticks=65,
        ),
        _pose(
            "05_sky_blue_hour", "sky", "Синий час и сумерки",
            sunset_pos, (sunset_rot[0], -4.0), time_ticks=13150, frames=32, wait_ticks=65,
        ),
        _pose(
            "06_sky_midnight_stars", "sky", "Полночь, звёзды, галактика и сдвиг Пуркинье",
            (ox + 0.5, oy + 3.0, oz + 4.0), (180.0, -28.0),
            time_ticks=18000, setup=_clear_arena(ox, oy, oz, r=10, h=8), frames=32, wait_ticks=60,
        ),
        _pose(
            "07_sky_aurora_snowy", "sky", "Полярное сияние и фаза луны в снежном биоме (day=5)",
            (ox + 0.5, oy + 3.0, oz + 4.0), (180.0, -26.0),
            time_ticks=138000,
            setup=[f"fillbiome {ox - 16} {oy - 4} {oz - 16} {ox + 16} {oy + 12} {oz + 16} minecraft:snowy_plains"],
            cleanup=_cleanup_biome(ox, oy, oz),
            frames=40, wait_ticks=85, setup_wait_ticks=18, reset_smooth=True,
        ),
    ]


def _build_weather_poses(
    ox: int, oy: int, oz: int, forest_pose: tuple[float, float, float, float, float] | None
) -> list[dict[str, Any]]:
    if forest_pose is not None:
        fx, fy, fz, fyaw, fpitch = forest_pose
        rain_pos, rain_rot = (fx, fy, fz), (fyaw, fpitch)
    else:
        rain_pos, rain_rot = (ox + 0.5, oy + 2.6, oz + 5.5), (180.0, 4.0)
    puddle_setup = _clear_arena(ox, oy, oz, r=10, h=8) + [
        f"fill {ox - 8} {oy - 1} {oz - 8} {ox + 8} {oy - 1} {oz + 2} minecraft:stone_bricks",
        f"fill {ox - 8} {oy - 1} {oz - 8} {ox - 3} {oy - 1} {oz + 2} minecraft:cobblestone",
        f"fill {ox + 3} {oy - 1} {oz - 8} {ox + 8} {oy - 1} {oz + 2} minecraft:oak_planks",
    ]
    return [
        _pose(
            "08_weather_clouds_up", "weather", "Слои кучевых, высококучевых и перистых облаков",
            (ox + 0.5, oy + 3.0, oz + 2.0), (180.0, -62.0),
            time_ticks=3000, weather="clear", frames=40, wait_ticks=80, reset_smooth=True,
        ),
        _pose(
            "09_weather_rain_day", "weather", "Дневной дождь и пасмурное небо",
            rain_pos, rain_rot,
            time_ticks=4000, weather="rain", frames=48, wait_ticks=95, setup_wait_ticks=18, reset_smooth=True,
        ),
        _pose(
            "10_weather_rain_puddles", "weather", "Мокрые поверхности и лужи под дождём",
            (ox + 0.5, oy + 2.0, oz + 5.5), (180.0, 24.0),
            time_ticks=4000, weather="rain", setup=puddle_setup, frames=40, wait_ticks=75,
        ),
        _pose(
            "11_weather_rain_night", "weather", "Ночной дождь на мокром камне",
            (ox + 0.5, oy + 2.0, oz + 5.5), (180.0, 18.0),
            time_ticks=18000, weather="rain", frames=40, wait_ticks=75,
        ),
        _pose(
            "12_weather_thunder_storm", "weather", "Гроза и плотные грозовые облака",
            rain_pos, (rain_rot[0], -8.0),
            time_ticks=6000, weather="thunder", frames=48, wait_ticks=95, setup_wait_ticks=18, reset_smooth=True,
        ),
    ]


def _build_light_poses(ox: int, oy: int, oz: int) -> list[dict[str, Any]]:
    cam = (ox + 0.5, oy + 1.8, oz + 3.8)
    rot = (180.0, 10.0)
    base = lambda extra: _dark_room_setup(ox, oy, oz) + extra
    return [
        _pose(
            "13_light_torch_campfire", "lights", "Факел, настенный факел и костёр",
            cam, rot, time_ticks=18000, reset_smooth=True, setup_wait_ticks=18, wait_ticks=65,
            setup=base([
                f"setblock {ox - 2} {oy} {oz - 4} minecraft:torch",
                f"setblock {ox + 2} {oy} {oz - 4} minecraft:campfire[lit=true]",
                f"setblock {ox} {oy + 1} {oz - 6} minecraft:wall_torch[facing=south]",
            ]),
        ),
        _pose(
            "14_light_glowstone_lantern", "lights", "Светокамень, фонарь, редстоун-лампа и светильник Джека",
            cam, rot, time_ticks=18000,
            setup=base([
                f"setblock {ox - 3} {oy} {oz - 4} minecraft:glowstone",
                f"setblock {ox - 1} {oy} {oz - 4} minecraft:lantern",
                f"setblock {ox + 1} {oy - 1} {oz - 4} minecraft:redstone_block",
                f"setblock {ox + 1} {oy} {oz - 4} minecraft:redstone_lamp",
                f"setblock {ox + 3} {oy} {oz - 4} minecraft:jack_o_lantern",
            ]),
        ),
        _pose(
            "15_light_sealantern_endrod", "lights", "Морской фонарь, стержень Энда и светящийся лишайник",
            cam, rot, time_ticks=18000,
            setup=base([
                f"setblock {ox - 2} {oy} {oz - 4} minecraft:sea_lantern",
                f"setblock {ox} {oy} {oz - 4} minecraft:end_rod[facing=up]",
                f"setblock {ox + 2} {oy} {oz - 6} minecraft:glow_lichen[south=true]",
                f"setblock {ox + 2} {oy + 1} {oz - 6} minecraft:glow_lichen[south=true]",
            ]),
        ),
        _pose(
            "16_light_soul_cyan", "lights", "Источники огня душ (бирюзовый свет)",
            cam, rot, time_ticks=18000,
            setup=base([
                f"setblock {ox - 3} {oy} {oz - 4} minecraft:soul_torch",
                f"setblock {ox - 1} {oy} {oz - 4} minecraft:soul_lantern",
                f"setblock {ox + 1} {oy} {oz - 4} minecraft:soul_campfire[lit=true]",
                f"setblock {ox + 3} {oy - 1} {oz - 4} minecraft:soul_soil",
                f"setblock {ox + 3} {oy} {oz - 4} minecraft:soul_fire",
            ]),
        ),
        _pose(
            "17_light_redstone_red", "lights", "Красные источники редстоуна",
            cam, rot, time_ticks=18000,
            setup=base([
                f"setblock {ox - 3} {oy} {oz - 4} minecraft:redstone_torch",
                f"setblock {ox - 1} {oy} {oz - 4} minecraft:redstone_block",
                f"setblock {ox + 1} {oy} {oz - 4} minecraft:deepslate_redstone_ore",
                f"setblock {ox + 3} {oy} {oz - 5} minecraft:redstone_torch",
                f"setblock {ox + 3} {oy} {oz - 4} minecraft:repeater[facing=north,powered=true]",
            ]),
        ),
        _pose(
            "18_light_lava_magma", "lights", "Лава, магма и грибосвет",
            cam, rot, time_ticks=18000,
            setup=base([
                f"fill {ox - 3} {oy - 1} {oz - 5} {ox - 1} {oy - 1} {oz - 3} minecraft:stone_bricks",
                f"setblock {ox - 2} {oy - 1} {oz - 4} minecraft:lava",
                f"setblock {ox} {oy} {oz - 4} minecraft:magma_block",
                f"setblock {ox + 2} {oy} {oz - 4} minecraft:shroomlight",
            ]),
        ),
        _pose(
            "19_light_froglights_trio", "lights", "Три квакшайта и смешение цветов на белом бетоне",
            cam, rot, time_ticks=18000,
            setup=base([
                f"setblock {ox - 3} {oy} {oz - 4} minecraft:ochre_froglight",
                f"setblock {ox} {oy} {oz - 4} minecraft:verdant_froglight",
                f"setblock {ox + 3} {oy} {oz - 4} minecraft:pearlescent_froglight",
            ]),
        ),
        _pose(
            "20_light_copper_emitters", "lights", "Медный факел, медный фонарь и медные лампы",
            cam, rot, time_ticks=18000,
            setup=base([
                f"setblock {ox - 3} {oy} {oz - 4} minecraft:copper_torch",
                f"setblock {ox - 1} {oy} {oz - 4} minecraft:copper_lantern",
                f"setblock {ox + 1} {oy} {oz - 4} minecraft:copper_bulb[lit=true]",
                f"setblock {ox + 3} {oy} {oz - 4} minecraft:oxidized_copper_bulb[lit=true]",
            ]),
        ),
        _pose(
            "21_light_amethyst_sculk", "lights", "Плачущий обсидиан, аметист, чародейский стол и скалк",
            cam, rot, time_ticks=18000,
            setup=base([
                f"setblock {ox - 4} {oy} {oz - 4} minecraft:crying_obsidian",
                f"setblock {ox - 2} {oy} {oz - 4} minecraft:amethyst_cluster[facing=up]",
                f"setblock {ox} {oy} {oz - 4} minecraft:enchanting_table",
                f"setblock {ox + 2} {oy} {oz - 4} minecraft:sculk_catalyst",
                f"setblock {ox + 4} {oy} {oz - 4} minecraft:sculk_sensor",
            ]),
        ),
        _pose(
            "22_light_mixed_occlusion", "lights", "Смешанный свет с перегородками (окклюзия стен и AO)",
            (ox + 0.5, oy + 1.8, oz + 4.2), (180.0, 6.0), time_ticks=18000,
            setup=base([
                f"fill {ox - 2} {oy} {oz - 6} {ox - 2} {oy + 4} {oz - 1} minecraft:stone_bricks",
                f"fill {ox + 2} {oy} {oz - 6} {ox + 2} {oy + 4} {oz - 1} minecraft:stone_bricks",
                f"setblock {ox - 4} {oy} {oz - 4} minecraft:torch",
                f"setblock {ox} {oy} {oz - 4} minecraft:soul_lantern",
                f"setblock {ox + 4} {oy} {oz - 4} minecraft:verdant_froglight",
            ]),
        ),
    ]


def _build_water_poses(ox: int, oy: int, oz: int) -> list[dict[str, Any]]:
    return [
        _pose(
            "23_water_calm_noon", "water", "Спокойная вода в полдень (волны и отражение неба)",
            (ox + 0.5, oy + 2.6, oz + 7.2), (180.0, 24.0),
            time_ticks=6000, setup=_pool_setup(ox, oy, oz), frames=32, wait_ticks=70,
        ),
        _pose(
            "24_water_sunset_grazing", "water", "Закатная солнечная дорожка и Френель под малым углом",
            (ox + 6.8, oy + 1.4, oz + 0.5), (90.0, 10.0),
            time_ticks=12500, frames=32, wait_ticks=60,
        ),
        _pose(
            "25_water_caustics_refract", "water", "Преломление, каустика и поглощение на ступенях бассейна",
            (ox + 0.5, oy + 4.0, oz + 4.0), (180.0, 52.0),
            time_ticks=4500, frames=32, wait_ticks=60,
        ),
        _pose(
            "26_water_underwater_horiz", "water", "Под водой горизонтально (объёмный подводный туман)",
            (ox + 0.5, oy - 3.5, oz + 1.5), (180.0, 0.0),
            time_ticks=5000, gamemode="creative", frames=32, wait_ticks=75,
            setup_wait_ticks=18, reset_smooth=True,
        ),
        _pose(
            "27_water_snells_window", "water", "Под водой вверх (окно Снелла)",
            (ox + 0.5, oy - 3.5, oz + 1.5), (180.0, -62.0),
            time_ticks=5000, gamemode="creative", frames=32, wait_ticks=60,
        ),
        _pose(
            "28_water_night_submerged", "water", "Ночной бассейн с подводными фонарями и ламинарией",
            (ox + 0.5, oy + 3.0, oz + 6.0), (180.0, 32.0),
            time_ticks=18000, frames=32, wait_ticks=75, setup_wait_ticks=18, reset_smooth=True,
        ),
    ]


def _build_translucent_poses(ox: int, oy: int, oz: int) -> list[dict[str, Any]]:
    glass_wall = _clear_arena(ox, oy, oz, r=10, h=8) + [
        f"fill {ox - 8} {oy - 1} {oz - 8} {ox + 8} {oy - 1} {oz + 4} minecraft:white_concrete",
    ]
    colors = ["red", "orange", "yellow", "lime", "cyan", "blue", "magenta"]
    for i, col in enumerate(colors):
        x = ox - 6 + i * 2
        glass_wall.append(f"fill {x} {oy} {oz - 2} {x} {oy + 4} {oz - 2} minecraft:{col}_stained_glass")

    ice_setup = _clear_arena(ox, oy, oz, r=10, h=8) + [
        f"fill {ox - 8} {oy - 1} {oz - 6} {ox + 8} {oy - 1} {oz + 4} minecraft:white_concrete",
        f"fill {ox - 6} {oy} {oz - 3} {ox - 6} {oy + 2} {oz - 3} minecraft:glass",
        f"fill {ox - 4} {oy} {oz - 3} {ox - 4} {oy + 2} {oz - 3} minecraft:tinted_glass",
        f"fill {ox - 2} {oy} {oz - 3} {ox - 2} {oy + 2} {oz - 3} minecraft:ice",
        f"fill {ox} {oy} {oz - 3} {ox} {oy + 2} {oz - 3} minecraft:packed_ice",
        f"fill {ox + 2} {oy} {oz - 3} {ox + 2} {oy + 2} {oz - 3} minecraft:blue_ice",
        f"fill {ox + 4} {oy} {oz - 3} {ox + 4} {oy + 2} {oz - 3} minecraft:slime_block",
        f"fill {ox + 6} {oy} {oz - 3} {ox + 6} {oy + 2} {oz - 3} minecraft:honey_block",
    ]
    wbg_setup = _pool_setup(ox, oy, oz) + [
        f"fill {ox - 5} {oy} {oz + 4} {ox - 1} {oy + 3} {oz + 4} minecraft:glass",
        f"fill {ox + 1} {oy} {oz + 4} {ox + 5} {oy + 3} {oz + 4} minecraft:light_blue_stained_glass",
        f"fill {ox - 3} {oy} {oz - 6} {ox - 3} {oy + 5} {oz - 6} minecraft:stone_bricks",
        f"fill {ox + 3} {oy} {oz - 6} {ox + 3} {oy + 5} {oz - 6} minecraft:gold_block",
    ]
    portal_setup = _clear_arena(ox, oy, oz, r=10, h=8) + [
        f"fill {ox - 2} {oy} {oz - 4} {ox + 2} {oy + 4} {oz - 4} minecraft:obsidian",
        f"fill {ox - 1} {oy + 1} {oz - 4} {ox + 1} {oy + 3} {oz - 4} minecraft:nether_portal[axis=x]",
    ]
    beacon_setup = _clear_arena(ox, oy, oz, r=10, h=12) + [
        f"fill {ox - 4} {oy - 1} {oz - 5} {ox - 2} {oy - 1} {oz - 3} minecraft:iron_block",
        f"setblock {ox - 3} {oy} {oz - 4} minecraft:beacon",
        f"fill {ox + 1} {oy} {oz - 6} {ox + 5} {oy} {oz - 2} minecraft:end_portal_frame[eye=true]",
        f"fill {ox + 2} {oy} {oz - 5} {ox + 4} {oy} {oz - 3} minecraft:end_portal",
        f"setblock {ox + 1} {oy} {oz - 6} minecraft:air",
        f"setblock {ox + 5} {oy} {oz - 6} minecraft:air",
        f"setblock {ox + 1} {oy} {oz - 2} minecraft:air",
        f"setblock {ox + 5} {oy} {oz - 2} minecraft:air",
    ]
    return [
        _pose(
            "29_trans_stained_glass_shadows", "translucent", "Цветные тени от витражей на белом бетоне",
            (ox + 0.5, oy + 4.5, oz + 5.8), (180.0, 26.0),
            time_ticks=2000, setup=glass_wall, frames=32, wait_ticks=65,
        ),
        _pose(
            "30_trans_glass_ice_slime", "translucent", "Стекло, тонированное стекло, лёд, слизь и мёд",
            (ox + 0.5, oy + 2.2, oz + 5.2), (180.0, 10.0),
            time_ticks=4000, setup=ice_setup,
        ),
        _pose(
            "31_trans_water_behind_glass", "translucent", "Вода и столбы за прозрачным и цветным стеклом",
            (ox + 0.5, oy + 2.1, oz + 7.4), (180.0, 12.0),
            time_ticks=4000, setup=wbg_setup, frames=32, wait_ticks=65,
        ),
        _pose(
            "32_trans_nether_portal", "translucent", "Активный портал Незера и свечение на обсидиане",
            (ox + 0.5, oy + 2.4, oz + 2.5), (180.0, 2.0),
            time_ticks=18000, setup=portal_setup, frames=32, wait_ticks=60,
        ),
        _pose(
            "33_trans_beacon_endportal", "translucent", "Активный маяк и портал Энда в сумерках",
            (ox + 0.5, oy + 3.2, oz + 3.5), (180.0, 12.0),
            time_ticks=13000, setup=beacon_setup, frames=32, wait_ticks=80, setup_wait_ticks=85,
        ),
    ]


def _build_material_poses(ox: int, oy: int, oz: int) -> list[dict[str, Any]]:
    metals = [
        "iron_block", "gold_block", "netherite_block", "copper_block", "weathered_copper",
        "oxidized_copper", "diamond_block", "emerald_block", "obsidian", "quartz_block",
    ]
    mat_setup = _clear_arena(ox, oy, oz, r=10, h=8)
    for i, blk in enumerate(metals):
        x = ox - 9 + i * 2
        mat_setup.append(f"fill {x} {oy} {oz - 4} {x} {oy + 2} {oz - 4} minecraft:{blk}")

    foliage_setup = _clear_arena(ox, oy, oz, r=10, h=8) + [
        f"fill {ox - 8} {oy - 1} {oz - 6} {ox + 8} {oy - 1} {oz + 4} minecraft:grass_block",
        f"fill {ox - 6} {oy} {oz - 4} {ox - 4} {oy + 3} {oz - 4} minecraft:oak_leaves[persistent=true]",
        f"fill {ox - 1} {oy} {oz - 4} {ox + 1} {oy + 3} {oz - 4} minecraft:spruce_leaves[persistent=true]",
        f"fill {ox + 4} {oy} {oz - 4} {ox + 6} {oy + 3} {oz - 4} minecraft:cherry_leaves[persistent=true]",
        f"fill {ox - 5} {oy} {oz - 1} {ox - 3} {oy} {oz - 1} minecraft:short_grass",
        f"setblock {ox - 1} {oy} {oz - 1} minecraft:tall_grass[half=lower]",
        f"setblock {ox - 1} {oy + 1} {oz - 1} minecraft:tall_grass[half=upper]",
        f"setblock {ox + 1} {oy} {oz - 1} minecraft:fern",
        f"setblock {ox + 3} {oy} {oz - 1} minecraft:poppy",
        f"fill {ox + 5} {oy} {oz - 1} {ox + 5} {oy + 2} {oz - 1} minecraft:sugar_cane",
        f"fill {ox + 7} {oy} {oz - 1} {ox + 7} {oy + 3} {oz - 1} minecraft:bamboo",
    ]
    ao_room = _dark_room_setup(ox, oy, oz) + [
        f"fill {ox - 6} {oy} {oz - 7} {ox + 6} {oy + 5} {oz - 7} minecraft:stone_bricks",
        f"fill {ox - 6} {oy - 1} {oz - 7} {ox + 6} {oy - 1} {oz + 5} minecraft:oak_planks",
        f"fill {ox - 1} {oy + 1} {oz - 7} {ox} {oy + 3} {oz - 7} minecraft:air",
    ]
    vps_setup = _clear_arena(ox, oy, oz, r=10, h=10) + [
        f"fill {ox - 8} {oy - 1} {oz - 8} {ox + 8} {oy - 1} {oz + 4} minecraft:white_concrete",
        f"fill {ox - 5} {oy} {oz - 3} {ox - 5} {oy + 6} {oz - 3} minecraft:stone_bricks",
        f"fill {ox - 2} {oy} {oz - 3} {ox - 2} {oy + 5} {oz - 3} minecraft:oak_fence",
        f"fill {ox + 1} {oy} {oz - 3} {ox + 1} {oy + 5} {oz - 3} minecraft:iron_bars",
        f"setblock {ox + 4} {oy} {oz - 3} minecraft:stone_brick_stairs[facing=south]",
        f"setblock {ox + 4} {oy + 1} {oz - 2} minecraft:stone_brick_stairs[facing=south]",
        f"setblock {ox + 4} {oy + 2} {oz - 1} minecraft:stone_brick_stairs[facing=south]",
    ]
    stems_setup = _dark_room_setup(ox, oy, oz) + [
        f"fill {ox - 6} {oy} {oz - 4} {ox - 6} {oy + 2} {oz - 4} minecraft:warped_stem[axis=y]",
        f"setblock {ox - 4} {oy} {oz - 4} minecraft:warped_stem[axis=x]",
        f"fill {ox - 2} {oy} {oz - 4} {ox - 2} {oy + 2} {oz - 4} minecraft:crimson_stem[axis=y]",
        f"setblock {ox} {oy} {oz - 4} minecraft:crimson_stem[axis=x]",
        f"setblock {ox + 2} {oy} {oz - 4} minecraft:warped_hyphae",
        f"setblock {ox + 4} {oy} {oz - 4} minecraft:crimson_hyphae",
        f"setblock {ox - 3} {oy} {oz - 2} minecraft:crimson_fungus",
        f"setblock {ox + 3} {oy} {oz - 2} minecraft:warped_fungus",
    ]
    return [
        _pose("34_mat_metals_gems_sun", "materials", "Металлы, медь, самоцветы, обсидиан и кварц на солнце", (ox + 0.5, oy + 2.4, oz + 5.8), (180.0, 12.0), time_ticks=3500, setup=mat_setup),
        _pose("35_mat_foliage_sss_backlit", "materials", "Листва и трава с контровым светом и SSS", (ox + 0.5, oy + 2.0, oz + 4.8), (180.0, 8.0), time_ticks=11500, setup=foliage_setup),
        _pose("36_mat_indoor_ao_window", "materials", "Комната с окном (skylight градиент и угловое AO)", (ox + 0.5, oy + 2.0, oz + 4.0), (180.0, 6.0), time_ticks=4500, setup=ao_room, reset_smooth=True, wait_ticks=65),
        _pose("37_mat_vps_penumbra", "materials", "Полутени VPS от колонн, забора, решётки и ступеней", (ox + 0.5, oy + 4.0, oz + 5.8), (180.0, 26.0), time_ticks=3000, setup=vps_setup),
        _pose("38_mat_nether_stems_night", "materials", "Стебли и гифы Незера (оси X/Y и подсветка краёв)", (ox + 0.5, oy + 1.8, oz + 3.8), (180.0, 8.0), time_ticks=18000, setup=stems_setup),
    ]


def _build_entity_poses(ox: int, oy: int, oz: int) -> list[dict[str, Any]]:
    mob_row = [("cow", -5), ("sheep", -3), ("pig", -1), ("zombie", 1), ("skeleton", 3), ("creeper", 5)]
    sun_setup = _clear_arena(ox, oy, oz, r=10, h=8) + [
        f"summon minecraft:{m} {ox + dx + 0.5} {oy} {oz - 3.0} {{{_STATIC_NBT},Rotation:[0.0f,0.0f]}}"
        for m, dx in mob_row
    ]
    em_row = [
        ("blaze", -6, 1.0), ("magma_cube", -4, 0.0), ("glow_squid", -2, 1.0), ("slime", 0, 0.0),
        ("enderman", 2, 0.0), ("allay", 4, 1.0), ("warden", 6, 0.0),
    ]
    em_setup = _clear_arena(ox, oy, oz, r=10, h=8) + [
        f"fill {ox - 9} {oy - 1} {oz - 9} {ox + 9} {oy - 1} {oz + 6} minecraft:deepslate_bricks",
        *[
            f"summon minecraft:{m} {ox + dx + 0.5} {oy + dy} {oz - 3.0} {{{_STATIC_NBT},NoGravity:1b,Rotation:[0.0f,0.0f]}}"
            for m, dx, dy in em_row
        ],
    ]
    burn_setup = _clear_arena(ox, oy, oz, r=8, h=8) + [
        f"setblock {ox} {oy} {oz - 5} minecraft:torch",
        f"summon minecraft:zombie {ox + 0.5} {oy} {oz - 3.0} {{{_STATIC_NBT},Fire:32767s,Rotation:[0.0f,0.0f]}}",
    ]
    armor_setup = _clear_arena(ox, oy, oz, r=10, h=8) + [
        (
            f'summon minecraft:armor_stand {ox - 2.5} {oy} {oz - 3.0} '
            '{NoGravity:1b,Invulnerable:1b,Silent:1b,PersistenceRequired:1b,ShowArms:1b,'
            'equipment:{head:{id:"minecraft:diamond_helmet"},chest:{id:"minecraft:iron_chestplate"},'
            'legs:{id:"minecraft:golden_leggings"},feet:{id:"minecraft:netherite_boots"}}}'
        ),
        f"setblock {ox} {oy} {oz - 3} minecraft:chest[facing=south]",
        f"setblock {ox + 2} {oy} {oz - 3} minecraft:ender_chest[facing=south]",
        f"summon minecraft:oak_boat {ox + 4.5} {oy} {oz - 3.0} {{NoGravity:1b,Invulnerable:1b}}",
    ]
    cln = [f"kill @e[type=!minecraft:player,x={ox},y={oy},z={oz},distance=..80]"]
    return [
        _pose("39_ent_mobs_sunlit", "entities", "Мирные и враждебные мобы на солнце", (ox + 0.5, oy + 2.0, oz + 4.5), (180.0, 6.0), time_ticks=4000, setup=sun_setup, cleanup=cln),
        _pose("41_ent_burning_zombie_torch", "entities", "Горящий зомби рядом с факелом ночью", (ox + 0.5, oy + 1.62, oz + 1.5), (180.0, 8.0), time_ticks=18000, setup=burn_setup, cleanup=cln, wait_ticks=60),
        _pose("40_ent_emissive_mobs_night", "entities", "Светящиеся и особые мобы ночью", (ox + 0.5, oy + 2.2, oz + 5.2), (180.0, 6.0), time_ticks=18000, setup=em_setup, cleanup=cln),
        _pose("42_ent_armor_stand_chest", "entities", "Стойка для брони, сундуки и лодка на солнце", (ox + 0.5, oy + 2.0, oz + 3.5), (180.0, 8.0), time_ticks=3500, setup=armor_setup, cleanup=cln),
    ]


def _build_fog_poses(ox: int, oy: int, oz: int, cave_y: int) -> list[dict[str, Any]]:
    swamp_setup = _mini_forest_setup(ox, oy, oz) + [
        f"fillbiome {ox - 16} {oy - 4} {oz - 16} {ox + 16} {oy + 12} {oz + 16} minecraft:swamp",
        f"fill {ox - 5} {oy} {oz - 3} {ox + 5} {oy} {oz + 2} minecraft:air",
        f"fill {ox - 5} {oy - 2} {oz - 3} {ox + 5} {oy - 1} {oz + 2} minecraft:water",
        f"setblock {ox - 2} {oy} {oz - 1} minecraft:lily_pad",
        f"setblock {ox + 2} {oy} {oz} minecraft:lily_pad",
    ]
    pale_setup = _mini_forest_setup(ox, oy, oz) + [
        f"fillbiome {ox - 16} {oy - 4} {oz - 16} {ox + 16} {oy + 12} {oz + 16} minecraft:pale_garden",
    ]
    desert_setup = _clear_arena(ox, oy, oz, r=12, h=10) + [
        f"fillbiome {ox - 16} {oy - 4} {oz - 16} {ox + 16} {oy + 12} {oz + 16} minecraft:desert",
        f"fill {ox - 12} {oy - 6} {oz - 12} {ox + 12} {oy - 2} {oz + 12} minecraft:sandstone",
        f"fill {ox - 12} {oy - 1} {oz - 12} {ox + 12} {oy - 1} {oz + 12} minecraft:sand",
        f"fill {ox - 3} {oy} {oz - 7} {ox - 2} {oy + 4} {oz - 6} minecraft:sandstone",
        f"fill {ox + 4} {oy} {oz - 8} {ox + 4} {oy + 3} {oz - 8} minecraft:cactus",
    ]
    cave_setup = [
        f"fill {ox - 10} {cave_y - 1} {oz - 10} {ox + 10} {cave_y + 7} {oz + 10} minecraft:deepslate",
        f"fill {ox - 9} {cave_y} {oz - 9} {ox + 9} {cave_y + 5} {oz + 9} minecraft:air",
        f"setblock {ox} {cave_y} {oz - 7} minecraft:torch",
        f"setblock {ox - 5} {cave_y} {oz - 4} minecraft:stone_bricks",
        f"setblock {ox + 5} {cave_y} {oz - 4} minecraft:stone_bricks",
    ]
    return [
        _pose("43_fog_swamp_morning", "fog_effects", "Утренний болотный туман и оттенок воды/листвы", (ox + 0.5, oy + 2.6, oz + 6.5), (180.0, 5.0), time_ticks=1500, setup=swamp_setup, cleanup=_cleanup_biome(ox, oy, oz), frames=36, wait_ticks=85, setup_wait_ticks=18, reset_smooth=True),
        _pose("44_fog_pale_garden", "fog_effects", "Туман биома Бледный сад", (ox + 0.5, oy + 2.6, oz + 6.5), (180.0, 4.0), time_ticks=3500, setup=pale_setup, cleanup=_cleanup_biome(ox, oy, oz), frames=36, wait_ticks=85, setup_wait_ticks=18, reset_smooth=True),
        _pose("45_fog_desert_sandstorm", "fog_effects", "Пустынный буран и аридный туман", (ox + 0.5, oy + 2.6, oz + 6.5), (180.0, 4.0), time_ticks=4500, weather="rain", setup=desert_setup, cleanup=_cleanup_biome(ox, oy, oz), frames=40, wait_ticks=90, setup_wait_ticks=18, reset_smooth=True),
        _pose("46_fog_cave_underground", "fog_effects", "Глубокая пещера (biome_cave туман и экспозиция)", (ox + 0.5, cave_y + 1.8, oz + 7.2), (180.0, 4.0), time_ticks=6000, weather="clear", setup=cave_setup, frames=32, wait_ticks=75, setup_wait_ticks=18, reset_smooth=True),
    ]


def _build_dimension_poses() -> list[dict[str, Any]]:
    nether_wastes = [
        "fill -14 70 -14 14 82 12 minecraft:air",
        "fill -14 69 -14 14 69 12 minecraft:netherrack",
        "fill -4 69 -12 4 69 -6 minecraft:lava",
        "fill -6 70 -8 -6 78 -8 minecraft:basalt",
        "fill 6 70 -8 6 78 -8 minecraft:basalt",
        "setblock -2 71 -10 minecraft:glowstone",
        "setblock 2 71 -10 minecraft:glowstone",
    ]
    nether_biomes = [
        "fill -14 70 -14 14 82 12 minecraft:air",
        "fill -14 69 -14 -1 69 12 minecraft:crimson_nylium",
        "fill 1 69 -14 14 69 12 minecraft:warped_nylium",
        "fill -5 70 -8 -5 75 -8 minecraft:crimson_stem[axis=y]",
        "fill 5 70 -8 5 75 -8 minecraft:warped_stem[axis=y]",
        "setblock -5 76 -8 minecraft:shroomlight",
        "setblock 5 76 -8 minecraft:shroomlight",
        "setblock -2 69 -5 minecraft:magma_block",
        "setblock 2 69 -5 minecraft:soul_soil",
        "setblock 2 70 -5 minecraft:soul_fire",
    ]
    end_sky = [
        "kill @e[type=minecraft:ender_dragon]",
        "fill -10 80 -10 10 92 10 minecraft:air",
        "fill -6 79 -6 6 79 6 minecraft:end_stone",
    ]
    end_props = [
        "kill @e[type=minecraft:ender_dragon]",
        "kill @e[type=minecraft:end_crystal,x=0,y=80,z=-5,distance=..20]",
        "fill -10 80 -12 10 94 10 minecraft:air",
        "fill -8 79 -10 8 79 6 minecraft:end_stone",
        "fill -4 80 -6 -4 85 -6 minecraft:obsidian",
        "summon minecraft:end_crystal -3.5 86.0 -5.5 {ShowBottom:1b,Invulnerable:1b}",
        "fill 4 80 -6 4 84 -6 minecraft:chorus_plant",
        "setblock 4 85 -6 minecraft:chorus_flower",
        "fill 0 80 -8 1 82 -8 minecraft:purpur_block",
    ]
    return [
        _pose("47_dim_nether_wastes", "dimensions", "Незер: туман пустошей, лава и светокамень", (0.5, 73.0, 6.5), (180.0, 4.0), dimension="the_nether", time_ticks=None, setup=nether_wastes, frames=36, wait_ticks=95, setup_wait_ticks=20, reset_smooth=True),
        _pose("48_dim_nether_crimson_warped", "dimensions", "Незер: багровый и искажённый стенд с грибосветом", (0.5, 73.0, 6.5), (180.0, 8.0), dimension="the_nether", time_ticks=None, setup=nether_biomes, frames=32, wait_ticks=70),
        _pose("49_dim_end_sky_horizon", "dimensions", "Энд: небо, чёрная дыра и объёмный туман", (0.5, 82.0, 3.5), (180.0, -10.0), dimension="the_end", time_ticks=None, setup=end_sky, frames=36, wait_ticks=95, setup_wait_ticks=20, reset_smooth=True),
        _pose("50_dim_end_crystal_chorus", "dimensions", "Энд: кристалл Энда, обсидиан, хорус и пурпур", (0.5, 83.0, 4.5), (180.0, 4.0), dimension="the_end", time_ticks=None, setup=end_props, cleanup=["kill @e[type=minecraft:end_crystal,x=0,y=80,z=-5,distance=..20]"], frames=32, wait_ticks=75),
    ]


def build_parity_poses(
    *,
    origin: tuple[int, int, int] = (0, 180, 0),
    cave_y: int = 44,
    forest_pose: tuple[float, float, float, float, float] | None = None,
) -> list[dict[str, Any]]:
    ox, oy, oz = (int(origin[0]), int(origin[1]), int(origin[2]))
    poses: list[dict[str, Any]] = []
    poses.extend(_build_sky_poses(ox, oy, oz, forest_pose))
    poses.extend(_build_weather_poses(ox, oy, oz, forest_pose))
    poses.extend(_build_light_poses(ox, oy, oz))
    poses.extend(_build_water_poses(ox, oy, oz))
    poses.extend(_build_translucent_poses(ox, oy, oz))
    poses.extend(_build_material_poses(ox, oy, oz))
    poses.extend(_build_entity_poses(ox, oy, oz))
    poses.extend(_build_fog_poses(ox, oy, oz, int(cave_y)))
    poses.extend(_build_dimension_poses())
    return poses


def filter_poses(
    poses: list[dict[str, Any]],
    *,
    categories: list[str] | None = None,
    name_regex: str | None = None,
) -> list[dict[str, Any]]:
    out = list(poses)
    if categories:
        allowed = {c.strip().lower() for c in categories if c.strip()}
        unknown = sorted(allowed - set(CATEGORIES))
        if unknown:
            raise ValueError(f"Unknown parity category(ies): {unknown} (valid: {CATEGORIES})")
        out = [p for p in out if str(p.get("category", "")).lower() in allowed]
    if name_regex:
        pat = re.compile(name_regex)
        out = [p for p in out if pat.search(str(p.get("name", "")))]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate built-in 50-scene RPhoton parity poses JSON.")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path (omit with --list)")
    parser.add_argument("--origin", type=int, nargs=3, default=[0, 180, 0], metavar=("X", "Y", "Z"))
    parser.add_argument("--cave-y", type=int, default=44)
    parser.add_argument("--forest-pose", type=float, nargs=5, default=None, metavar=("X", "Y", "Z", "YAW", "PITCH"))
    parser.add_argument("--categories", default=None, help="Comma-separated category filter")
    parser.add_argument("--filter", default=None, help="Regex filter on scene name")
    parser.add_argument("--list", action="store_true", help="Print selected scenes and exit")
    args = parser.parse_args(argv)

    fp = tuple(args.forest_pose) if args.forest_pose else None
    poses = build_parity_poses(origin=tuple(args.origin), cave_y=args.cave_y, forest_pose=fp)
    cats = [c for c in args.categories.split(",")] if args.categories else None
    poses = filter_poses(poses, categories=cats, name_regex=args.filter)

    if args.list or args.out is None:
        for p in poses:
            print(f"{p['name']:32s} [{p['category']:11s}] {p['dimension']:10s} {p['description']}")
        print(f"Total: {len(poses)} scenes")
        if args.out is None:
            return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(poses, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(poses)} scenes -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
