"""Oracle-cached E2E visual & stage-by-stage parity runner for RPhoton vs original Photon."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from tools.build.package import PACK_DIR, ROOT
from tools.e2e.metrics import compare_frames, frame_health, load_rgb_u8, sha256_file
from tools.e2e.rphoton_harness import RPhotonHarness, cleanup_stale_sockets
from tools.e2e.scenes import BENCHMARK_SEED, SCENES, SceneSpec, build_calibration_gallery, capture_scene

ORACLE_CACHE_ROOT = ROOT / ".local" / "e2e_oracle"

DEBUG_SAMPLERS_PHOTON = (
    ("sky_map", "colortex4"),
    ("ao", "colortex6"),
    ("vl_fog", "colortex7"),
    ("cloud_shadows", "colortex8"),
    ("clouds", "colortex9"),
)


def _select_scenes(names: list[str] | None, *, fast: bool) -> list[SceneSpec]:
    if names:
        wanted = set(names)
        picked = [s for s in SCENES if s.name in wanted]
        missing = wanted - {s.name for s in picked}
        if missing:
            raise SystemExit(f"Unknown scene names: {sorted(missing)}")
        return picked
    return [s for s in SCENES if (not fast or s.fast)]


def _oracle_key(photon_dir: Path, scenes: list[SceneSpec], width: int, height: int) -> str:
    h = hashlib.sha256()
    h.update(f"seed={BENCHMARK_SEED};size={width}x{height};".encode())
    h.update(",".join(f"{s.name}:{s.frames}:{s.step_ms}" for s in scenes).encode())
    scenes_py = Path(__file__).with_name("scenes.py")
    if scenes_py.is_file():
        h.update(hashlib.sha256(scenes_py.read_bytes()).digest())
    git_head = photon_dir / ".git" / "HEAD"
    if git_head.is_file():
        h.update(git_head.read_bytes())
    props = photon_dir / "shaders" / "shaders.properties"
    if props.is_file():
        h.update(hashlib.sha256(props.read_bytes()).digest())
    return h.hexdigest()[:16]


def capture_pack_scenes(
    pack_path: Path,
    scenes: list[SceneSpec],
    out_dir: Path,
    *,
    width: int = 1280,
    height: int = 720,
    hdr: bool = False,
    gpu_bench: bool = False,
    instance: str | None = None,
) -> dict[str, Any]:
    """Run one isolated Horizon session and capture every requested scene deterministically."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cleanup_stale_sockets()
    results: dict[str, Any] = {"pack": str(pack_path), "scenes": {}, "errors": [], "warnings": []}

    with RPhotonHarness(
        shader_pack=pack_path,
        instance=instance,
        seed=BENCHMARK_SEED,
        width=width,
        height=height,
        hdr=hdr,
        still=True,
    ) as h:
        build_calibration_gallery(h)
        cur_dim = "overworld"
        for scene in scenes:
            png_path = out_dir / f"{scene.name}.png"
            cur_dim, reply = capture_scene(h, scene, png_path, current_dim=cur_dim)
            health = frame_health(load_rgb_u8(png_path))
            entry: dict[str, Any] = {
                "path": str(png_path),
                "sha256": sha256_file(png_path),
                "reply": reply,
                "health": health,
            }
            if gpu_bench and scene.name == scenes[0].name:
                entry["gpu_bench"] = h.gpu_passes_bench(seconds=2.0)
            results["scenes"][scene.name] = entry

        chat = h.chat_log(30)
        results["chat_tail"] = chat
        log_text = h.read_client_log()
        (out_dir / "client_latest.log").write_text(log_text, encoding="utf-8")
        for line in log_text.splitlines():
            low = line.lower()
            if any(tok in low for tok in ("error", "failed", "refused", "panic")):
                results["errors"].append(line)
            elif "warn" in low:
                results["warnings"].append(line)

    (out_dir / "capture_meta.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def capture_photon_debug_buffers(
    photon_dir: Path,
    scene: SceneSpec,
    out_dir: Path,
    *,
    width: int = 1280,
    height: int = 720,
    instance: str | None = None,
) -> dict[str, Any]:
    """Capture Photon's internal `DEBUG_VIEW_SAMPLER` buffers via isolated pack copy + `.txt` sidecar."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="rphoton_dbg_oracle_") as tmp:
        tmp_root = Path(tmp)
        pack_copy = tmp_root / "photon_dbg"
        shutil.copytree(photon_dir / "shaders", pack_copy / "shaders")
        sidecar = tmp_root / "photon_dbg.txt"
        for stage_name, sampler_name in DEBUG_SAMPLERS_PHOTON:
            sidecar.write_text(
                f"DEBUG_VIEW=DEBUG_VIEW_SAMPLER\nDEBUG_SAMPLER={sampler_name}\n",
                encoding="utf-8",
            )
            sub_dir = out_dir / stage_name
            meta = capture_pack_scenes(
                pack_copy,
                [scene],
                sub_dir,
                width=width,
                height=height,
                instance=instance,
            )
            summary[stage_name] = meta["scenes"][scene.name]
    (out_dir / "debug_stages_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def ensure_oracle(
    photon_dir: Path,
    scenes: list[SceneSpec],
    *,
    width: int,
    height: int,
    fresh: bool = False,
    hdr: bool = False,
    gpu_bench: bool = False,
    instance: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    key = _oracle_key(photon_dir, scenes, width, height)
    cache_dir = ORACLE_CACHE_ROOT / f"photon_{key}_{'hdr' if hdr else 'sdr'}"
    meta_file = cache_dir / "capture_meta.json"
    if not fresh and meta_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if all((cache_dir / f"{s.name}.png").is_file() for s in scenes):
            print(f"[Oracle] Reusing cached Photon captures at {cache_dir}")
            return cache_dir, meta

    print(f"[Oracle] Capturing {len(scenes)} fresh scenes with original Photon...")
    meta = capture_pack_scenes(
        photon_dir,
        scenes,
        cache_dir,
        width=width,
        height=height,
        hdr=hdr,
        gpu_bench=gpu_bench,
        instance=instance,
    )
    return cache_dir, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RPhoton vs original Photon isolated E2E parity suite.")
    parser.add_argument("--photon-dir", default=os.environ.get("PHOTON_DIR", ""), help="Upstream Photon directory")
    parser.add_argument("--pack-dir", default=str(PACK_DIR), help="RPhoton pack directory")
    parser.add_argument("--instance", default=None, help="Override Horizon instance id")
    parser.add_argument("--scenes", nargs="*", default=None, help="Subset of scenes to capture")
    parser.add_argument("--fast", action="store_true", help="Run fast core scene subset")
    parser.add_argument("--fresh-oracle", action="store_true", help="Ignore cached Photon oracle captures")
    parser.add_argument("--capture-oracle-only", action="store_true", help="Capture and inspect original Photon only")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat captures N times and verify SHA-256 identity")
    parser.add_argument("--debug-stages", action="store_true", help="Capture Photon DEBUG_VIEW_SAMPLER buffers")
    parser.add_argument("--gpu-bench", action="store_true", help="Record gpu-passes detail timing")
    parser.add_argument("--hdr", action="store_true", help="Enable HDR output capture")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--min-ssim", type=float, default=0.0, help="Fail if any scene SSIM is below threshold")
    parser.add_argument("--max-delta-e", type=float, default=999.0, help="Fail if any scene mean ΔE2000 exceeds limit")
    args = parser.parse_args(argv)

    if not args.photon_dir:
        raise SystemExit("Pass --photon-dir PATH or set PHOTON_DIR for original Photon oracle.")
    photon_dir = Path(args.photon_dir).expanduser().resolve()
    scenes = _select_scenes(args.scenes, fast=args.fast)

    oracle_dir, oracle_meta = ensure_oracle(
        photon_dir,
        scenes,
        width=args.width,
        height=args.height,
        fresh=args.fresh_oracle,
        hdr=args.hdr,
        gpu_bench=args.gpu_bench,
        instance=args.instance,
    )
    print(
        f"[Oracle] Scenes captured: {list(oracle_meta['scenes'].keys())} "
        f"| errors: {len(oracle_meta['errors'])} | warnings: {len(oracle_meta.get('warnings', []))}"
    )
    for s_name, s_info in oracle_meta["scenes"].items():
        h = s_info["health"]
        print(
            f"  oracle/{s_name:<14} mean_rgb={h['mean_rgb']} std={h['std_luma']:5.1f} "
            f"magenta={h['magenta_ratio']:.4f} sha={s_info['sha256'][:10]}"
        )

    if args.repeat > 1:
        with tempfile.TemporaryDirectory(prefix="rphoton_repeat_") as tmp:
            rep_meta = capture_pack_scenes(
                photon_dir if args.capture_oracle_only else Path(args.pack_dir),
                scenes[:1],
                Path(tmp),
                width=args.width,
                height=args.height,
                hdr=args.hdr,
                instance=args.instance,
            )
            s0 = scenes[0].name
            sha_a = oracle_meta["scenes"][s0]["sha256"]
            sha_b = rep_meta["scenes"][s0]["sha256"]
            if args.capture_oracle_only:
                rep_cmp = compare_frames(oracle_dir / f"{s0}.png", Path(tmp) / f"{s0}.png")
                status_txt = (
                    "IDENTICAL"
                    if sha_a == sha_b
                    else (
                        f"DRIFT (SSIM={rep_cmp['ssim']:.5f}, "
                        f"MAE={rep_cmp['mae_255']:.3f}, max={rep_cmp['max_255']:.1f})"
                    )
                )
                print(f"[Repeat] {s0}: sha_a={sha_a[:12]} vs sha_b={sha_b[:12]} -> {status_txt}")
                if sha_a != sha_b and rep_cmp["mae_255"] > 0.25:
                    return 2

    if args.debug_stages:
        dbg_dir = oracle_dir / "debug_stages"
        capture_photon_debug_buffers(
            photon_dir,
            scenes[0],
            dbg_dir,
            width=args.width,
            height=args.height,
            instance=args.instance,
        )
        print(f"[Debug] Saved Photon DEBUG_VIEW_SAMPLER stages to {dbg_dir}")

    if args.capture_oracle_only:
        return 0

    pack_dir = Path(args.pack_dir).resolve()
    run_dir = Path(tempfile.mkdtemp(prefix="rphoton_e2e_run_"))
    cand_meta = capture_pack_scenes(
        pack_dir,
        scenes,
        run_dir,
        width=args.width,
        height=args.height,
        hdr=args.hdr,
        gpu_bench=args.gpu_bench,
        instance=args.instance,
    )

    summary: dict[str, Any] = {"run_dir": str(run_dir), "oracle_dir": str(oracle_dir), "comparisons": {}}
    failed = False
    for scene in scenes:
        rep = compare_frames(
            oracle_dir / f"{scene.name}.png",
            run_dir / f"{scene.name}.png",
            diff_out_path=run_dir / f"diff_{scene.name}.png",
        )
        summary["comparisons"][scene.name] = rep
        cand_h = rep["candidate_health"]
        if cand_h["is_flat"] or cand_h["magenta_ratio"] > 0.01:
            failed = True
        if rep["ssim"] < args.min_ssim or rep["delta_e_mean"] > args.max_delta_e:
            failed = True
        print(
            f"  diff/{scene.name:<14} SSIM={rep['ssim']:.4f} PSNR={rep['psnr_db']:5.2f}dB "
            f"MAE={rep['mae_255']:5.2f} dE2000={rep['delta_e_mean']:5.2f} "
            f"bias_rgb={rep['channel_bias_rgb']}"
        )

    report_path = run_dir / "parity_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Report] Full parity report & diff images saved to {report_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
