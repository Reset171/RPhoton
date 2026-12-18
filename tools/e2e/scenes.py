"""Deterministic benchmark scenes & synthetic calibration gallery for RPhoton E2E parity."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.e2e.rphoton_harness import RPhotonHarness

BENCHMARK_SEED = 12345
PLATFORM_Y = 120
PLATFORM_X = 0
PLATFORM_Z = 0


@dataclass(frozen=True)
class SceneSpec:
    name: str
    dimension: str
    time_ticks: int | None
    weather: str | None
    player_pos: tuple[float, float, float]
    camera_pose: tuple[float, float, float, float, float]  # x, y, z, yaw, pitch
    frames: int = 16
    step_ms: float = 50.0
    fast: bool = False


SCENES: list[SceneSpec] = [
    SceneSpec(
        name="day",
        dimension="overworld",
        time_ticks=6000,
        weather="clear",
        player_pos=(0.5, PLATFORM_Y + 2.0, -7.5),
        camera_pose=(0.5, PLATFORM_Y + 4.5, -7.5, 0.0, -4.0),
        frames=192,
        fast=True,
    ),
    SceneSpec(
        name="sunset",
        dimension="overworld",
        time_ticks=12600,
        weather="clear",
        player_pos=(0.5, PLATFORM_Y + 2.0, -7.5),
        camera_pose=(0.5, PLATFORM_Y + 4.5, -7.5, 90.0, -8.0),
        frames=192,
        fast=True,
    ),
    SceneSpec(
        name="night",
        dimension="overworld",
        time_ticks=18000,
        weather="clear",
        player_pos=(0.5, PLATFORM_Y + 2.0, -7.5),
        camera_pose=(0.5, PLATFORM_Y + 4.5, -7.5, 0.0, -18.0),
        frames=192,
        fast=True,
    ),
    SceneSpec(
        name="rain",
        dimension="overworld",
        time_ticks=6000,
        weather="rain",
        player_pos=(0.5, PLATFORM_Y + 2.0, -7.5),
        camera_pose=(0.5, PLATFORM_Y + 4.5, -7.5, 0.0, -4.0),
        frames=192,
        fast=False,
    ),
    SceneSpec(
        name="water",
        dimension="overworld",
        time_ticks=4000,
        weather="clear",
        player_pos=(0.5, PLATFORM_Y + 2.0, 6.5),
        camera_pose=(0.5, PLATFORM_Y + 4.5, 6.5, 0.0, 22.0),
        frames=192,
        fast=True,
    ),
    SceneSpec(
        name="underwater",
        dimension="overworld",
        time_ticks=4000,
        weather="clear",
        player_pos=(0.5, PLATFORM_Y - 1.5, 11.5),
        camera_pose=(0.5, PLATFORM_Y - 1.5, 11.5, 0.0, -4.0),
        frames=32,
        fast=False,
    ),
    SceneSpec(
        name="light_gallery",
        dimension="overworld",
        time_ticks=18000,
        weather="clear",
        player_pos=(0.5, PLATFORM_Y + 2.0, -7.5),
        camera_pose=(0.5, PLATFORM_Y + 3.0, -7.5, 180.0, 6.0),
        frames=32,
        fast=True,
    ),
    SceneSpec(
        name="nether",
        dimension="the_nether",
        time_ticks=None,
        weather=None,
        player_pos=(0.5, 70.0, 0.5),
        camera_pose=(0.5, 72.0, 0.5, 45.0, 2.0),
        frames=32,
        fast=False,
    ),
    SceneSpec(
        name="end",
        dimension="the_end",
        time_ticks=None,
        weather=None,
        player_pos=(0.5, 72.0, 0.5),
        camera_pose=(0.5, 74.0, 0.5, 0.0, -8.0),
        frames=32,
        fast=False,
    ),
]


def build_calibration_gallery(h: RPhotonHarness) -> None:
    """Build a deterministic outdoor + dark-tunnel calibration gallery in the frozen world."""
    y = PLATFORM_Y
    # Base stone platform & clear air volume above
    h.cmd("gamerule advance_time false")
    h.cmd("gamerule advance_weather false")
    h.cmd("gamerule spawn_mobs false")
    h.cmd("kill @e[type=!player]")
    h.raw(f"tp {PLATFORM_X + 0.5} {y + 2.0} {PLATFORM_Z + 0.5}")
    h.wait_settled(timeout=60)

    # Clear air box above platform so terrain never obstructs our gallery
    h.raw(f"fill -16 {y} -20 16 {y + 18} 24 air")
    # Main floor
    h.raw(f"fill -14 {y - 1} -18 14 {y} 22 stone")
    # Grass & foliage & sand & snow calibration strips on the outdoor side (z = -6..6)
    h.raw(f"fill -10 {y} -4 -6 {y} 4 grass_block")
    h.raw(f"fill -5 {y} -4 -1 {y} 4 sand")
    h.raw(f"fill 0 {y} -4 4 {y} 4 snow_block")
    h.raw(f"fill 5 {y} -4 9 {y} 4 oak_planks")
    # Vertical shadow-casting pillars & glass panes (day/sunset shadows & colored shadows)
    h.raw(f"fill -8 {y + 1} 2 -7 {y + 6} 3 stone_bricks")
    h.raw(f"fill -3 {y + 1} 2 -3 {y + 5} 2 oak_leaves")
    h.raw(f"fill 2 {y + 1} 2 2 {y + 5} 2 red_stained_glass")
    h.raw(f"fill 4 {y + 1} 2 4 {y + 5} 2 light_blue_stained_glass")
    h.raw(f"fill 6 {y + 1} 2 6 {y + 5} 2 iron_block")
    h.raw(f"fill 8 {y + 1} 2 8 {y + 5} 2 gold_block")

    # Stepped water pool (z = 10..21) for surface waves, refraction, caustics & underwater view
    h.raw(f"fill -8 {y - 5} 9 8 {y} 22 stone_bricks")
    h.raw(f"fill -7 {y - 4} 10 7 {y} 21 water")
    h.raw(f"fill -7 {y - 4} 10 7 {y - 4} 21 sand")
    h.raw(f"fill -3 {y - 3} 16 3 {y - 2} 19 sea_lantern")

    # Dark light-source calibration gallery (z = -17..-10, facing +Z so camera at z=-6.5 looks -Z)
    h.raw(f"fill -12 {y + 1} -17 12 {y + 6} -10 deepslate_bricks")
    h.raw(f"fill -11 {y + 1} -16 11 {y + 5} -10 air")
    lights = [
        (-9, "torch"),
        (-7, "soul_torch"),
        (-5, "redstone_torch"),
        (-3, "glowstone"),
        (-1, "sea_lantern"),
        (1, "ochre_froglight"),
        (3, "verdant_froglight"),
        (5, "pearlescent_froglight"),
        (7, "lava"),
        (9, "amethyst_cluster"),
    ]
    for lx, block in lights:
        # Partition wall between stalls for clean shadow / colored-light separation
        h.raw(f"fill {lx - 1} {y + 1} -16 {lx - 1} {y + 5} -12 stone_bricks")
        if block == "lava":
            h.raw(f"fill {lx} {y} -15 {lx} {y} -15 stone_bricks")
            h.raw(f"fill {lx} {y + 1} -15 {lx} {y + 1} -15 lava")
        else:
            h.raw(f"fill {lx} {y + 1} -15 {lx} {y + 1} -15 {block}")
    # Stained glass in front of central light stalls to test colored light transmission
    h.raw(f"fill -2 {y + 1} -12 -2 {y + 3} -12 lime_stained_glass")
    h.raw(f"fill 2 {y + 1} -12 2 {y + 3} -12 magenta_stained_glass")
    h.wait_settled(timeout=60)


def _enter_dimension(h: RPhotonHarness, dimension: str, player_pos: tuple[float, float, float]) -> None:
    x, y, z = player_pos
    dim_id = f"minecraft:{dimension}"
    # Enter in spectator mode so Nether fire/lava never ignites the player overlay during teleport
    h.cmd("gamemode spectator @s")
    h.cmd(f"execute in {dim_id} run tp @s {x:.2f} {y:.2f} {z:.2f}")
    time.sleep(0.6)
    h.wait_settled(timeout=90)
    if dimension in ("the_nether", "the_end"):
        # Clear a safe viewing box around camera so we never spawn inside netherrack/lava/obsidian
        bx, by, bz = int(x), int(y), int(z)
        h.raw(f"fill {bx - 5} {by - 2} {bz - 5} {bx + 5} {by + 5} {bz + 5} air")
        floor_block = "netherrack" if dimension == "the_nether" else "end_stone"
        h.raw(f"fill {bx - 2} {by - 2} {bz - 2} {bx + 2} {by - 2} {bz + 2} {floor_block}")
        h.wait_settled(timeout=60)
    h.cmd("gamemode creative @s")
    h.wait_settled(timeout=60)


def capture_scene(
    h: RPhotonHarness,
    scene: SceneSpec,
    out_png: Path,
    *,
    current_dim: str,
) -> tuple[str, dict[str, Any]]:
    """Position camera, apply time/weather, and capture a deterministic screenshot-sequence PNG."""
    if scene.dimension != current_dim:
        _enter_dimension(h, scene.dimension, scene.player_pos)
        current_dim = scene.dimension
    else:
        px, py, pz = scene.player_pos
        h.raw(f"tp {px:.2f} {py:.2f} {pz:.2f}")

    if scene.time_ticks is not None:
        h.raw(f"time {int(scene.time_ticks)}")
    if scene.weather is not None:
        h.cmd(f"weather {scene.weather} 100000")

    cx, cy, cz, yaw, pitch = scene.camera_pose
    h.set_camera_pose(cx, cy, cz, yaw, pitch)
    h.hide_hud()
    time.sleep(0.25)
    h.wait_settled(timeout=60)
    reply = h.screenshot_sequence(out_png, frames=scene.frames, step_ms=scene.step_ms)
    return current_dim, reply
