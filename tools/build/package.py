"""Package and deploy RPhoton (.hshader) and resolve the dedicated Horizon instance."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACK_DIR = ROOT / "pack"
DIST_DIR = ROOT / "dist"
DEFAULT_PACK_ID = "rphoton"
MAX_WGSL_BYTES = 256 << 10
MAX_OTHER_BYTES = 1 << 20
MAX_TOTAL_BYTES = 8 << 20

LAUNCHER_BIN = shutil.which("horizon-launcher") or "/usr/lib/horizon-launcher/horizon-launcher"
SHADER_BIN = shutil.which("horizon-shader") or str(Path.home() / ".cargo/bin/horizon-shader")


def _normalize_id(name: str) -> str:
    return re.sub(r"[\s_-]+", "", name).lower()


def _query_launcher_instances() -> list[dict]:
    try:
        out = subprocess.check_output(
            [LAUNCHER_BIN, "--json", "instance", "list"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        data = json.loads(out)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def resolve_target_instance(
    pack_id: str = DEFAULT_PACK_ID,
    instance: str | None = None,
    *,
    instances: list[dict] | None = None,
    data_home: Path | None = None,
) -> tuple[str | None, Path]:
    """Resolve `(instance_id, instance_home)` via `horizon-launcher --json instance list`.

    Resolution order:
    1. Explicit `instance` argument or `HORIZON_INSTANCE` environment variable.
    2. Launcher instance matching `pack_id` by `id` or `name` (case/separator-insensitive),
       even if another instance is currently selected in the launcher.
    3. Currently selected launcher instance whose home directory exists.
    4. Default Horizon home directory (`$XDG_DATA_HOME/horizon`).
    """
    base_data = data_home or Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    explicit = (instance or os.environ.get("HORIZON_INSTANCE") or "").strip() or None
    entries = _query_launcher_instances() if instances is None else instances

    if explicit:
        exp_norm = _normalize_id(explicit)
        for item in entries:
            if not item.get("home"):
                continue
            iid = str(item.get("id") or "")
            iname = str(item.get("name") or "")
            if iid == explicit or _normalize_id(iid) == exp_norm or _normalize_id(iname) == exp_norm:
                return (iid or explicit), Path(item["home"])
        if explicit == "horizon":
            return explicit, base_data / "horizon"
        return explicit, base_data / "horizon" / "instances" / explicit

    target_norm = _normalize_id(pack_id)
    for item in entries:
        if not item.get("home"):
            continue
        iid = str(item.get("id") or "")
        iname = str(item.get("name") or "")
        if _normalize_id(iid) == target_norm or _normalize_id(iname) == target_norm:
            home = Path(item["home"])
            if home.is_dir():
                return (iid or None), home

    for item in entries:
        if item.get("selected") and item.get("home"):
            home = Path(item["home"])
            if home.is_dir():
                return (str(item["id"]) if item.get("id") else None), home

    return None, base_data / "horizon"


def resolve_instance_dir(
    instance: str | None = None,
    pack_id: str = DEFAULT_PACK_ID,
) -> Path:
    """Return the resolved Horizon instance home directory."""
    _, home = resolve_target_instance(pack_id=pack_id, instance=instance)
    return home


def read_manifest(pack_dir: Path = PACK_DIR) -> dict:
    manifest_path = pack_dir / "horizon-shaders.toml"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Shader manifest missing at {manifest_path}")
    return tomllib.loads(manifest_path.read_text(encoding="utf-8"))


def check_pack(pack_dir: Path = PACK_DIR) -> dict:
    """Run `horizon-shader check --json` and return parsed report."""
    proc = subprocess.run(
        [SHADER_BIN, "check", "--json", str(pack_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    output = proc.stdout.strip() or proc.stderr.strip()
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"horizon-shader check failed (rc={proc.returncode}): {output}") from exc
    report = parsed[0] if isinstance(parsed, list) and parsed else parsed
    if not isinstance(report, dict) or proc.returncode != 0 or not report.get("ok"):
        problems = report.get("problems") if isinstance(report, dict) else [output]
        raise RuntimeError(f"horizon-shader check failed: {problems}")
    return report


def verify_hshader_archive(archive_path: Path) -> dict[str, int]:
    """Validate `.hshader` archive entries and Horizon Shader API 0.2 size bounds."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")
    total = 0
    file_count = 0
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            file_count += 1
            size = info.file_size
            total += size
            limit = MAX_WGSL_BYTES if info.filename.endswith(".wgsl") else MAX_OTHER_BYTES
            if size > limit:
                raise ValueError(f"{info.filename} is {size} bytes (limit {limit})")
    if total > MAX_TOTAL_BYTES:
        raise ValueError(f"Archive uncompressed total {total} bytes exceeds {MAX_TOTAL_BYTES}")
    return {"files": file_count, "uncompressed_bytes": total, "compressed_bytes": archive_path.stat().st_size}


def build_hshader(pack_dir: Path = PACK_DIR, out_dir: Path = DIST_DIR) -> tuple[Path, dict]:
    """Check and build `rphoton-<version>.hshader` into `out_dir`."""
    manifest = read_manifest(pack_dir)
    pack_id = str(manifest["id"])
    version = str(manifest["version"])
    report = check_pack(pack_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{pack_id}-{version}.hshader"
    proc = subprocess.run(
        [SHADER_BIN, "pack", str(pack_dir), "--out", str(out_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"horizon-shader pack failed: {proc.stdout}\n{proc.stderr}")
    stats = verify_hshader_archive(out_path)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return out_path, {"report": report, "stats": stats, "sha256": sha, "id": pack_id, "version": version}


def deploy_to_instance(
    archive_path: Path,
    pack_id: str = DEFAULT_PACK_ID,
    instance: str | None = None,
) -> tuple[str | None, Path]:
    """Install strictly one `rphoton-*.hshader` bundle into `<instance_home>/shaderpacks/`."""
    inst_id, inst_dir = resolve_target_instance(pack_id=pack_id, instance=instance)
    shaderpacks_dir = inst_dir / "shaderpacks"
    shaderpacks_dir.mkdir(parents=True, exist_ok=True)
    dst = shaderpacks_dir / archive_path.name
    for stale in shaderpacks_dir.glob(f"{pack_id}-*.hshader"):
        if stale.name != archive_path.name:
            stale.unlink(missing_ok=True)
    shutil.copy2(archive_path, dst)
    return inst_id, dst


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and optionally deploy RPhoton .hshader bundle.")
    parser.add_argument("--pack-dir", default=str(PACK_DIR), help="Shader pack folder")
    parser.add_argument("--out-dir", default=str(DIST_DIR), help="Output directory for .hshader")
    parser.add_argument("--install", action="store_true", help="Deploy to resolved Horizon instance shaderpacks/")
    parser.add_argument("--instance", default=None, help="Explicit Horizon instance id/name")
    parser.add_argument("--show-instance", action="store_true", help="Print resolved target instance and exit")
    args = parser.parse_args(argv)

    if args.show_instance:
        inst_id, inst_dir = resolve_target_instance(pack_id=DEFAULT_PACK_ID, instance=args.instance)
        print(json.dumps({"instance_id": inst_id, "home": str(inst_dir)}, ensure_ascii=False))
        return 0

    out_path, meta = build_hshader(Path(args.pack_dir), Path(args.out_dir))
    print(
        f"Built {out_path.name}: {meta['stats']['files']} files, "
        f"{meta['stats']['compressed_bytes'] / 1024:.1f} KiB zip, sha256={meta['sha256'][:12]}..."
    )
    if args.install:
        inst_id, dst = deploy_to_instance(out_path, pack_id=meta["id"], instance=args.instance)
        print(f"Installed to instance {inst_id!r}: {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
