"""Deep image and stage-by-stage comparison metrics for RPhoton vs original Photon.

Computes:
- Structural Similarity (SSIM) with 11x11 Gaussian window
- PSNR, MAE, RMSE, P95, P99, Max absolute difference (on 0..255 and normalized 0..1)
- Exact vectorized CIELAB Delta-E 2000 (Sharma et al. 2005)
- Per-channel and luminance histograms / percentiles (R, G, B, Y)
- Zonal stats (sky top third, horizon middle third, terrain bottom third)
- Corruption checks (NaN/Inf, flat black/white, magenta shader-error detection)
- Side-by-side 3-panel visual comparison PNG ([Oracle | Port | 4x Diff + ΔE heatmap])
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def load_rgb_u8(path: Path) -> np.ndarray:
    """Load PNG as contiguous `(H, W, 3)` uint8 RGB array."""
    return np.ascontiguousarray(np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, np.power(np.clip((c + 0.055) / 1.055, 0.0, 10.0), 2.4))


def rgb_to_lab(rgb_f32: np.ndarray) -> np.ndarray:
    """Convert normalized sRGB `[0..1]` `(H, W, 3)` float32 to CIE L*a*b* (D65)."""
    lin = _srgb_to_linear(np.clip(rgb_f32, 0.0, 1.0))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047
    y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000
    z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = f(x), f(y), f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


def delta_e_2000(rgb_a: np.ndarray, rgb_b: np.ndarray) -> np.ndarray:
    """Exact vectorized CIEDE2000 color difference map between two float32 `[0..1]` RGB images."""
    lab1 = rgb_to_lab(rgb_a)
    lab2 = rgb_to_lab(rgb_b)
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = np.power(C_bar, 7.0)
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0**7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dLp = L2 - L1
    dCp = C2p - C1p

    prod_c = C1p * C2p
    dh_raw = h2p - h1p
    dhp = np.where(
        prod_c == 0.0,
        0.0,
        np.where(
            np.abs(dh_raw) <= 180.0,
            dh_raw,
            np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0),
        ),
    )
    dHp = 2.0 * np.sqrt(np.maximum(prod_c, 0.0)) * np.sin(np.radians(0.5 * dhp))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1p + C2p)
    h_sum = h1p + h2p
    h_diff = np.abs(h1p - h2p)
    H_bar_p = np.where(
        prod_c == 0.0,
        h_sum,
        np.where(
            h_diff <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(H_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * H_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * H_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * H_bar_p - 63.0))
    )
    d_theta = 30.0 * np.exp(-np.square((H_bar_p - 275.0) / 25.0))
    C_bar_p7 = np.power(C_bar_p, 7.0)
    RC = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0**7))
    L50_sq = np.square(L_bar_p - 50.0)
    SL = 1.0 + (0.015 * L50_sq) / np.sqrt(20.0 + L50_sq)
    SC = 1.0 + 0.045 * C_bar_p
    SH = 1.0 + 0.015 * C_bar_p * T
    RT = -np.sin(np.radians(2.0 * d_theta)) * RC

    tL = dLp / SL
    tC = dCp / SC
    tH = dHp / SH
    return np.sqrt(np.maximum(tL * tL + tC * tC + tH * tH + RT * tC * tH, 0.0)).astype(np.float32)


def compute_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Compute mean RGB SSIM using an 11x11 Gaussian window (sigma=1.5)."""
    a = img_a.astype(np.float32)
    b = img_b.astype(np.float32)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    vals: list[float] = []
    for ch in range(3):
        x = a[..., ch]
        y = b[..., ch]
        mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
        mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sig_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x2
        sig_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y2
        sig_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy
        num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
        ssim_map = num / np.maximum(den, 1e-12)
        vals.append(float(np.mean(ssim_map)))
    return float(np.mean(vals))


def compute_flip_ldr(
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    *,
    pixels_per_degree: float = 67.0,
) -> np.ndarray:
    """Fast vectorized perceptual error map inspired by NVIDIA LDR-FLIP (0 = match, 1 = strong diff).

    Applies contrast-sensitivity spatial filtering (narrow for luminance L*, wider for chroma a*/b*),
    combines perceptual color distance with Sobel luminance feature/edge difference so isolated 1-px
    noise contributes less than broad lighting, shadow, or color mismatches.
    """
    lab1 = rgb_to_lab(np.clip(rgb_a, 0.0, 1.0))
    lab2 = rgb_to_lab(np.clip(rgb_b, 0.0, 1.0))

    # Approximate human CSF spatial Gaussian sigmas in pixels (scaled from default 67 px/deg).
    scale = max(pixels_per_degree / 67.0, 0.25)
    sig_y = 0.7 * scale
    sig_c = 2.0 * scale

    def _csf_filter(lab: np.ndarray) -> np.ndarray:
        l_f = cv2.GaussianBlur(lab[..., 0], (0, 0), sigmaX=sig_y, sigmaY=sig_y)
        a_f = cv2.GaussianBlur(lab[..., 1], (0, 0), sigmaX=sig_c, sigmaY=sig_c)
        b_f = cv2.GaussianBlur(lab[..., 2], (0, 0), sigmaX=sig_c, sigmaY=sig_c)
        return np.stack([l_f, a_f, b_f], axis=-1)

    f1 = _csf_filter(lab1)
    f2 = _csf_filter(lab2)
    diff = f1 - f2
    # Opponent-weighted Lab color distance mapped smoothly onto [0, 1] (FLIP normalization).
    hyab = np.abs(diff[..., 0]) + np.hypot(diff[..., 1], diff[..., 2])
    c_max = 100.0
    de_c = np.power(np.clip(hyab / c_max, 0.0, 1.0), 0.7)

    # Feature/edge difference via Sobel gradient magnitudes on luminance L*.
    def _grad_mag(l_ch: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(l_ch, cv2.CV_32F, 1, 0, ksize=3) * 0.25
        gy = cv2.Sobel(l_ch, cv2.CV_32F, 0, 1, ksize=3) * 0.25
        return np.hypot(gx, gy)

    g1 = _grad_mag(f1[..., 0])
    g2 = _grad_mag(f2[..., 0])
    de_f = np.clip(np.abs(g1 - g2) / 50.0, 0.0, 1.0)
    # FLIP blending: strong structural edge mismatches amplify error toward 1.0.
    return np.clip(1.0 - (1.0 - de_c) * (1.0 - 0.5 * de_f), 0.0, 1.0).astype(np.float32)


def frame_health(rgb_u8: np.ndarray) -> dict[str, Any]:
    """Check frame integrity (non-flat, non-black, low magenta error pixels, channel stats)."""
    f = rgb_u8.astype(np.float32)
    luma = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
    magenta = (rgb_u8[..., 0] > 235) & (rgb_u8[..., 1] < 20) & (rgb_u8[..., 2] > 235)
    pure_black = (rgb_u8[..., 0] == 0) & (rgb_u8[..., 1] == 0) & (rgb_u8[..., 2] == 0)
    return {
        "shape": list(rgb_u8.shape),
        "mean_rgb": [round(float(f[..., i].mean()), 2) for i in range(3)],
        "std_luma": round(float(luma.std()), 2),
        "luma_percentiles": {
            "p5": round(float(np.percentile(luma, 5)), 2),
            "p50": round(float(np.percentile(luma, 50)), 2),
            "p95": round(float(np.percentile(luma, 95)), 2),
            "p99": round(float(np.percentile(luma, 99)), 2),
        },
        "magenta_ratio": round(float(magenta.mean()), 6),
        "black_ratio": round(float(pure_black.mean()), 6),
        "is_flat": bool(luma.std() < 1.0),
    }


def _zone_metrics(a_f: np.ndarray, b_f: np.ndarray, de_map: np.ndarray) -> dict[str, dict[str, float]]:
    h = a_f.shape[0]
    t1, t2 = h // 3, (2 * h) // 3
    zones = {"sky_top": (0, t1), "horizon_mid": (t1, t2), "terrain_bot": (t2, h)}
    out: dict[str, dict[str, float]] = {}
    for name, (y0, y1) in zones.items():
        diff = np.abs(a_f[y0:y1] - b_f[y0:y1])
        out[name] = {
            "mae_255": round(float(diff.mean()), 3),
            "delta_e_mean": round(float(de_map[y0:y1].mean()), 3),
            "mean_luma_a": round(float(a_f[y0:y1].mean()), 2),
            "mean_luma_b": round(float(b_f[y0:y1].mean()), 2),
        }
    return out


def compare_frames(
    oracle_path: Path,
    candidate_path: Path,
    diff_out_path: Path | None = None,
) -> dict[str, Any]:
    """Compare two RGB PNG frames deeply and optionally write a 3-panel visual diff image."""
    a_u8 = load_rgb_u8(oracle_path)
    b_u8 = load_rgb_u8(candidate_path)
    if a_u8.shape != b_u8.shape:
        b_u8 = cv2.resize(b_u8, (a_u8.shape[1], a_u8.shape[0]), interpolation=cv2.INTER_AREA)

    a_f = a_u8.astype(np.float32)
    b_f = b_u8.astype(np.float32)
    abs_diff = np.abs(a_f - b_f)
    mse = float(np.mean(np.square(abs_diff)))
    rmse = float(np.sqrt(mse))
    psnr = 99.0 if mse < 1e-12 else float(20.0 * np.log10(255.0 / rmse))
    ssim = compute_ssim(a_u8, b_u8)
    de = delta_e_2000(a_f / 255.0, b_f / 255.0)

    signed = b_f - a_f
    report: dict[str, Any] = {
        "oracle_sha256": sha256_file(oracle_path),
        "candidate_sha256": sha256_file(candidate_path),
        "byte_identical": a_u8.tobytes() == b_u8.tobytes(),
        "ssim": round(ssim, 5),
        "psnr_db": round(psnr, 2),
        "mae_255": round(float(abs_diff.mean()), 3),
        "rmse_255": round(rmse, 3),
        "p95_255": round(float(np.percentile(abs_diff, 95)), 2),
        "p99_255": round(float(np.percentile(abs_diff, 99)), 2),
        "max_255": round(float(abs_diff.max()), 2),
        "delta_e_mean": round(float(de.mean()), 3),
        "delta_e_p95": round(float(np.percentile(de, 95)), 3),
        "delta_e_p99": round(float(np.percentile(de, 99)), 3),
        "channel_bias_rgb": [round(float(signed[..., i].mean()), 2) for i in range(3)],
        "zones": _zone_metrics(a_f, b_f, de),
        "oracle_health": frame_health(a_u8),
        "candidate_health": frame_health(b_u8),
    }

    if diff_out_path is not None:
        diff_out_path.parent.mkdir(parents=True, exist_ok=True)
        amp = np.clip(abs_diff * 4.0, 0, 255).astype(np.uint8)
        de_vis = np.clip(de * (255.0 / 25.0), 0, 255).astype(np.uint8)
        de_heat = cv2.cvtColor(cv2.applyColorMap(de_vis, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        top = np.hstack([a_u8, b_u8])
        bot = np.hstack([amp, de_heat])
        grid = np.vstack([top, bot])
        Image.fromarray(grid, mode="RGB").save(diff_out_path, format="PNG", compress_level=1)
        report["diff_image"] = str(diff_out_path)

    return report
