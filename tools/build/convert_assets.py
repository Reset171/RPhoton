"""Convert upstream Photon Shaders textures and binary LUTs into Horizon Shader API 0.2 PNGs.

Horizon Shader API 0.2 enforces:
- Each non-WGSL file <= 1024 KiB (`MAX_OTHER = 1 << 20`)
- Total pack size <= 8 MiB (`MAX_TOTAL = 8 << 20`)
- 3D textures (`[[textures]] depth = N`) are stacked top-to-bottom RGBA8 PNGs, slice 0 first.

Conversions performed losslessly / bit-exact:
- `image/noise.png` (512x512 RGBA8) -> `pack/textures/noise.png`
- `image/galaxy.png` (2048x1024 RGB) -> lossless halves `galaxy_top.png` & `galaxy_bot.png` (each < 1 MiB)
- `image/worley_bubbly.dat` + `image/worley_swirley.dat` (64^3 R8 each)
  -> `pack/textures/worley_3d.png` (64x4096 RGB/RGBA8, `depth = 64`, R=bubbly, G=swirley)
- `image/atmosphere/scattering.dat` (32x64x32 RGB16F raw IEEE-754 half floats)
  -> `pack/textures/scattering_f16.png` (64x2048 RGBA8, `depth = 32`):
     texel(2*x,   y, z) = (R_lo, R_hi, G_lo, G_hi)
     texel(2*x+1, y, z) = (B_lo, B_hi, 0,    255)
     Unpacked in WGSL via `unpack2x16float` with 0 ULP error.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = ROOT / "pack" / "textures"
MAX_OTHER_BYTES = 1 << 20  # 1024 KiB per texture PNG in Horizon Shader API 0.2


def encode_scattering_f16(raw_f16_bytes: bytes, dims: tuple[int, int, int] = (32, 64, 32)) -> np.ndarray:
    """Pack raw RGB16F 3D LUT bytes (z, y, x, 3) into a (z*y, x*2, 4) uint8 RGBA image."""
    nx, ny, nz = dims
    expected_bytes = nx * ny * nz * 3 * 2
    if len(raw_f16_bytes) != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} bytes for scattering LUT {dims}, got {len(raw_f16_bytes)}")

    raw_u8 = np.frombuffer(raw_f16_bytes, dtype=np.uint8).reshape((nz, ny, nx, 6))
    rgba = np.zeros((nz, ny, nx * 2, 4), dtype=np.uint8)
    # Even texels: R_lo, R_hi, G_lo, G_hi
    rgba[:, :, 0::2, 0:4] = raw_u8[:, :, :, 0:4]
    # Odd texels: B_lo, B_hi, 0, 255
    rgba[:, :, 1::2, 0:2] = raw_u8[:, :, :, 4:6]
    rgba[:, :, 1::2, 2] = 0
    rgba[:, :, 1::2, 3] = 255
    return rgba.reshape((nz * ny, nx * 2, 4))


def decode_scattering_f16(rgba_img: np.ndarray, dims: tuple[int, int, int] = (32, 64, 32)) -> np.ndarray:
    """Inverse of `encode_scattering_f16` matching WGSL `unpack2x16float` bit-for-bit."""
    nx, ny, nz = dims
    grid = rgba_img.reshape((nz, ny, nx * 2, 4))
    out_u8 = np.empty((nz, ny, nx, 6), dtype=np.uint8)
    out_u8[:, :, :, 0:4] = grid[:, :, 0::2, 0:4]
    out_u8[:, :, :, 4:6] = grid[:, :, 1::2, 0:2]
    return np.frombuffer(out_u8.tobytes(), dtype=np.float16).reshape((nz, ny, nx, 3))


def pack_worley_3d(bubbly_bytes: bytes, swirley_bytes: bytes, side: int = 64) -> np.ndarray:
    """Combine two (side^3) R8 3D Worley volumes into a stacked (side*side, side, 3) RGB image."""
    expected = side * side * side
    if len(bubbly_bytes) != expected or len(swirley_bytes) != expected:
        raise ValueError(
            f"Expected {expected} bytes each for Worley volumes, got {len(bubbly_bytes)} and {len(swirley_bytes)}"
        )
    bubbly = np.frombuffer(bubbly_bytes, dtype=np.uint8).reshape((side * side, side))
    swirley = np.frombuffer(swirley_bytes, dtype=np.uint8).reshape((side * side, side))
    rgb = np.zeros((side * side, side, 3), dtype=np.uint8)
    rgb[:, :, 0] = bubbly
    rgb[:, :, 1] = swirley
    return rgb


def _save_png_checked(img: Image.Image, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, format="PNG", optimize=True, compress_level=9)
    size = dst.stat().st_size
    if size > MAX_OTHER_BYTES:
        raise ValueError(
            f"{dst.name} is {size / 1024:.1f} KiB, exceeding Horizon API 0.2 per-file limit of "
            f"{MAX_OTHER_BYTES // 1024} KiB"
        )
    return size


def convert_all(photon_dir: Path, out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, int]:
    """Convert all required Photon image/LUT assets into `out_dir` with lossless verification."""
    img_root = photon_dir / "shaders" / "image"
    if not img_root.is_dir():
        raise FileNotFoundError(f"Photon shaders/image directory not found at {img_root}")

    out_dir.mkdir(parents=True, exist_ok=True)
    sizes: dict[str, int] = {}

    # 1. noise.png (512x512 RGBA8)
    noise_src = Image.open(img_root / "noise.png").convert("RGBA")
    noise_dst = out_dir / "noise.png"
    sizes["noise.png"] = _save_png_checked(noise_src, noise_dst)
    if not np.array_equal(np.asarray(noise_src), np.asarray(Image.open(noise_dst).convert("RGBA"))):
        raise RuntimeError("noise.png lossless round-trip mismatch")

    # 2. galaxy.png (2048x1024 RGB) -> lossless top & bottom halves (< 1 MiB each)
    galaxy_src = Image.open(img_root / "galaxy.png").convert("RGB")
    gw, gh = galaxy_src.size
    if gh % 2 != 0:
        raise ValueError(f"galaxy.png height must be even, got {gh}")
    half_h = gh // 2
    g_top = galaxy_src.crop((0, 0, gw, half_h))
    g_bot = galaxy_src.crop((0, half_h, gw, gh))
    top_dst = out_dir / "galaxy_top.png"
    bot_dst = out_dir / "galaxy_bot.png"
    sizes["galaxy_top.png"] = _save_png_checked(g_top, top_dst)
    sizes["galaxy_bot.png"] = _save_png_checked(g_bot, bot_dst)
    rebuilt = np.vstack([
        np.asarray(Image.open(top_dst).convert("RGB")),
        np.asarray(Image.open(bot_dst).convert("RGB")),
    ])
    if not np.array_equal(np.asarray(galaxy_src), rebuilt):
        raise RuntimeError("galaxy.png lossless split round-trip mismatch")

    # 3. worley_bubbly.dat + worley_swirley.dat -> worley_3d.png (64x4096, depth=64)
    bubbly_bytes = (img_root / "worley_bubbly.dat").read_bytes()
    swirley_bytes = (img_root / "worley_swirley.dat").read_bytes()
    worley_rgb = pack_worley_3d(bubbly_bytes, swirley_bytes, side=64)
    worley_dst = out_dir / "worley_3d.png"
    sizes["worley_3d.png"] = _save_png_checked(Image.fromarray(worley_rgb, mode="RGB"), worley_dst)
    worley_rt = np.asarray(Image.open(worley_dst).convert("RGB"))
    if not np.array_equal(worley_rgb, worley_rt):
        raise RuntimeError("worley_3d.png lossless round-trip mismatch")

    # 4. atmosphere/scattering.dat (32x64x32 RGB16F) -> scattering_f16.png (64x2048 RGBA8, depth=32)
    scat_bytes = (img_root / "atmosphere" / "scattering.dat").read_bytes()
    scat_rgba = encode_scattering_f16(scat_bytes, dims=(32, 64, 32))
    scat_dst = out_dir / "scattering_f16.png"
    sizes["scattering_f16.png"] = _save_png_checked(Image.fromarray(scat_rgba, mode="RGBA"), scat_dst)
    scat_rt_rgba = np.asarray(Image.open(scat_dst).convert("RGBA"))
    orig_u16 = np.frombuffer(scat_bytes, dtype=np.uint16).reshape((32, 64, 32, 3))
    dec_u16 = decode_scattering_f16(scat_rt_rgba, dims=(32, 64, 32)).view(np.uint16)
    if not np.array_equal(orig_u16, dec_u16):
        raise RuntimeError("scattering_f16.png bit-exact IEEE-754 f16 round-trip mismatch")

    return sizes


def _resolve_photon_dir(explicit: str | None) -> Path:
    raw = (explicit or os.environ.get("PHOTON_DIR") or "").strip()
    if not raw:
        raise SystemExit("Pass --photon-dir PATH or set PHOTON_DIR pointing to upstream Photon repository.")
    return Path(raw).expanduser().resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert Photon textures & binary LUTs to Horizon API 0.2 PNGs.")
    parser.add_argument("--photon-dir", default=None, help="Path to upstream Photon repository (or env PHOTON_DIR)")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Destination texture directory")
    args = parser.parse_args(argv)

    photon_dir = _resolve_photon_dir(args.photon_dir)
    out_dir = Path(args.out_dir).resolve()
    sizes = convert_all(photon_dir, out_dir)
    total = sum(sizes.values())
    for name, sz in sorted(sizes.items()):
        print(f"  {name:<22} {sz / 1024:7.1f} KiB  (ok, <= 1024 KiB)")
    print(f"Total textures: {total / (1024 * 1024):.2f} MiB -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
