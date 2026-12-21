#!/usr/bin/env python3
"""Headless Java Minecraft 26.3 (Fabric + Sodium + Iris + Photon) oracle capturer.

Builds `tools/java_capture_mod/` on demand with JDK 25+, launches Java Minecraft
in an isolated temporary gameDir with `SDL_WINDOW_HIDDEN` (no desktop window),
captures exact-pose PNG screenshots matching `poses.json`, and cleans up all
temporary state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
MOD_SRC_DIR = REPO_ROOT / "tools" / "java_capture_mod"
MOD_CACHE_DIR = REPO_ROOT / ".local" / "java_capture"

DEFAULT_MOD_PREFIXES = ("fabric-api", "sodium", "iris")
PROFILE_TO_INFO = {"low": "0", "medium": "1", "high": "2", "ultra": "3"}


def _parse_java_major(version_output: str) -> int:
    """Extract major version integer from `java -version` or `javac -version` output."""
    m = re.search(r'"?(\d+)(?:\.\d+)?', version_output)
    return int(m.group(1)) if m else 0


def _probe_tool_major(exe: Path, flag: str = "-version") -> int:
    if not exe.is_file() or not os.access(exe, os.X_OK):
        return 0
    try:
        r = subprocess.run([str(exe), flag], capture_output=True, text=True, timeout=10)
        return _parse_java_major((r.stdout or "") + "\n" + (r.stderr or ""))
    except Exception:
        return 0


def find_jdk25(
    *,
    java_override: str | Path | None = None,
    javac_override: str | Path | None = None,
) -> tuple[Path, Path]:
    """Locate executable `(java, javac)` pair of major version >= 25."""
    if java_override and javac_override:
        j, jc = Path(java_override).expanduser().resolve(), Path(javac_override).expanduser().resolve()
        if _probe_tool_major(j) >= 25 and _probe_tool_major(jc) >= 25:
            return j, jc
        raise RuntimeError(f"Provided java/javac must be executable JDK 25+: {j}, {jc}")

    candidates: list[Path] = []
    for env_key in ("RPHOTON_JAVA_HOME", "JAVA_HOME"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(Path(val))
    jvm_root = Path("/usr/lib/jvm")
    if jvm_root.is_dir():
        for entry in sorted(jvm_root.iterdir(), reverse=True):
            if entry.is_dir():
                candidates.append(entry)
    for exe_name in ("javac", "java"):
        found = shutil.which(exe_name)
        if found:
            candidates.append(Path(found).resolve().parent.parent)

    best: tuple[int, Path, Path] | None = None
    seen: set[Path] = set()
    for home in candidates:
        try:
            home = home.resolve()
        except OSError:
            continue
        if home in seen:
            continue
        seen.add(home)
        j = Path(java_override).expanduser().resolve() if java_override else home / "bin" / "java"
        jc = Path(javac_override).expanduser().resolve() if javac_override else home / "bin" / "javac"
        mj = _probe_tool_major(j)
        mjc = _probe_tool_major(jc)
        if mj >= 25 and mjc >= 25:
            score = min(mj, mjc)
            if best is None or score > best[0]:
                best = (score, j, jc)

    if best is None:
        raise RuntimeError(
            "JDK 25+ (java + javac) not found. Install OpenJDK 25/27 or pass --java / --javac / RPHOTON_JAVA_HOME."
        )
    return best[1], best[2]


def infer_mc_dir(instance_dir: Path, mc_dir: Path | None = None) -> Path:
    """Resolve Minecraft root directory containing `versions/` and `libraries/`."""
    if mc_dir is not None:
        return mc_dir.expanduser().resolve()
    env_mc = os.environ.get("RPHOTON_MC_DIR")
    if env_mc:
        return Path(env_mc).expanduser().resolve()
    inst = instance_dir.expanduser().resolve()
    ancestors = (inst, inst.parent, inst.parent.parent)
    for anc in ancestors:
        vdir, ldir = anc / "versions", anc / "libraries"
        if vdir.is_dir() and ldir.is_dir() and any("fabric" in p.name.lower() for p in vdir.iterdir()):
            return anc
    for anc in ancestors:
        vdir, ldir = anc / "versions", anc / "libraries"
        if vdir.is_dir() and ldir.is_dir() and any(vdir.iterdir()) and any(ldir.iterdir()):
            return anc
    raise RuntimeError(f"Could not infer Minecraft root (versions/ + libraries/) from {inst}; pass --mc-dir.")


def _maven_to_path(libraries_dir: Path, name: str) -> Path | None:
    parts = name.split(":")
    if len(parts) < 3:
        return None
    group, artifact, version = parts[0], parts[1], parts[2]
    classifier = f"-{parts[3]}" if len(parts) >= 4 else ""
    rel = Path(*group.split(".")) / artifact / version / f"{artifact}-{version}{classifier}.jar"
    cand = libraries_dir / rel
    return cand if cand.is_file() else None


def _lib_matches_linux(lib: dict[str, Any]) -> bool:
    rules = lib.get("rules")
    if not rules:
        return True
    allowed = False
    for rule in rules:
        os_rule = rule.get("os")
        if os_rule is None or os_rule.get("name") == "linux":
            allowed = rule.get("action") == "allow"
    return allowed


def resolve_fabric_version(mc_dir: Path, version_id: str | None = None) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Find Fabric 26.3 version JSON and its parent vanilla JSON."""
    versions_dir = mc_dir / "versions"
    if version_id:
        vid = version_id
    else:
        cands = sorted(
            [p.name for p in versions_dir.iterdir() if p.is_dir() and "fabric" in p.name.lower() and "26.3" in p.name],
            reverse=True,
        )
        if not cands:
            raise RuntimeError(f"No Fabric 26.3 version found in {versions_dir}; pass --version-id.")
        vid = cands[0]

    v_json_path = versions_dir / vid / f"{vid}.json"
    if not v_json_path.is_file():
        raise RuntimeError(f"Version JSON missing: {v_json_path}")
    v_json = json.loads(v_json_path.read_text(encoding="utf-8"))
    parent_id = v_json.get("inheritsFrom")
    if not parent_id:
        raise RuntimeError(f"Fabric version {vid} missing inheritsFrom field")
    p_json_path = versions_dir / parent_id / f"{parent_id}.json"
    p_json = json.loads(p_json_path.read_text(encoding="utf-8"))
    return vid, v_json, p_json


def collect_classpath(mc_dir: Path, v_json: dict[str, Any], p_json: dict[str, Any]) -> list[Path]:
    """Assemble ordered deduplicated classpath jars for Fabric + vanilla Minecraft."""
    libs_dir = mc_dir / "libraries"
    jars: list[Path] = []
    seen_artifacts: set[str] = set()

    for src in (v_json.get("libraries", []), p_json.get("libraries", [])):
        for lib in src:
            if not _lib_matches_linux(lib):
                continue
            name = lib.get("name", "")
            parts = name.split(":")
            key = ":".join(parts[:2]) + (":" + parts[3] if len(parts) >= 4 else "")
            if key in seen_artifacts:
                continue
            jar_path: Path | None = None
            dl_art = (lib.get("downloads") or {}).get("artifact")
            if dl_art and dl_art.get("path"):
                cand = libs_dir / dl_art["path"]
                if cand.is_file():
                    jar_path = cand
            if jar_path is None:
                jar_path = _maven_to_path(libs_dir, name)
            if jar_path is not None:
                seen_artifacts.add(key)
                jars.append(jar_path)

    parent_id = v_json["inheritsFrom"]
    client_jar = mc_dir / "versions" / parent_id / f"{parent_id}.jar"
    if not client_jar.is_file():
        raise RuntimeError(f"Minecraft client jar missing: {client_jar}")
    jars.append(client_jar)
    return jars


def _mod_source_digest(src_dir: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(src_dir.rglob("*")):
        if p.is_file() and p.suffix in (".java", ".json"):
            h.update(str(p.relative_to(src_dir)).encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def ensure_capture_mod_jar(javac_bin: Path, classpath: list[Path], cache_dir: Path = MOD_CACHE_DIR) -> Path:
    """Compile `tools/java_capture_mod/` into a cached Fabric jar when sources change."""
    digest = _mod_source_digest(MOD_SRC_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    jar_path = cache_dir / f"rphoton-java-capture-{digest}.jar"
    if jar_path.is_file():
        return jar_path

    java_files = sorted((MOD_SRC_DIR / "src").rglob("*.java"))
    if not java_files:
        raise RuntimeError(f"No .java sources found under {MOD_SRC_DIR / 'src'}")

    with tempfile.TemporaryDirectory(prefix="rphoton_mod_build_") as tmp:
        classes_dir = Path(tmp) / "classes"
        classes_dir.mkdir()
        cp_str = os.pathsep.join(str(p) for p in classpath)
        cmd = [
            str(javac_bin),
            "-proc:none",
            "--release",
            "25",
            "-cp",
            cp_str,
            "-d",
            str(classes_dir),
            *(str(f) for f in java_files),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to compile java_capture_mod:\n{res.stdout}\n{res.stderr}")

        tmp_jar = cache_dir / f".tmp_{os.getpid()}_{digest}.jar"
        with zipfile.ZipFile(tmp_jar, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for meta in ("fabric.mod.json", "rphotoncap.mixins.json"):
                zf.write(MOD_SRC_DIR / meta, meta)
            for cls in sorted(classes_dir.rglob("*.class")):
                zf.write(cls, str(cls.relative_to(classes_dir)))
        tmp_jar.replace(jar_path)
    return jar_path


def _write_java_options(
    game_dir: Path,
    *,
    width: int,
    height: int,
    render_distance: int,
) -> None:
    opts = [
        f"renderDistance:{int(render_distance)}",
        f"simulationDistance:{max(5, min(int(render_distance), 12))}",
        "fov:0.0",
        "fovEffectScale:0.0",
        "gamma:0.5",
        "bobView:false",
        "fullscreen:false",
        f"overrideWidth:{int(width)}",
        f"overrideHeight:{int(height)}",
        "enableVsync:false",
        "maxFps:260",
        "ao:true",
        "vignette:false",
        "chunkSectionFadeInTime:0.0",
        'cloudStatus:"off"',
        "maxAnisotropyBit:1",
        "biomeBlendRadius:2",
        "entityShadows:true",
        "particles:2",
        "pauseOnLostFocus:false",
        "tutorialStep:none",
        "skipMultiplayerWarning:true",
        "onboardAccessibility:false",
        "narrator:0",
        "soundCategory_master:0.0",
    ]
    (game_dir / "options.txt").write_text("\n".join(opts) + "\n", encoding="utf-8")


def _stage_mods_and_shaders(
    instance_dir: Path,
    game_dir: Path,
    capture_jar: Path,
    *,
    all_mods: bool = False,
    shader_profile: str | None = None,
) -> None:
    mods_out = game_dir / "mods"
    mods_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(capture_jar, mods_out / capture_jar.name)

    src_mods = instance_dir / "mods"
    if src_mods.is_dir():
        jars = sorted(src_mods.glob("*.jar"))
        selected = [
            j
            for j in jars
            if all_mods or any(j.name.lower().startswith(pref) for pref in DEFAULT_MOD_PREFIXES)
        ]
        if not selected:
            selected = jars
        for j in selected:
            if j.name.lower().startswith("rphoton"):
                continue
            (mods_out / j.name).symlink_to(j)

    src_cfg = instance_dir / "config"
    dst_cfg = game_dir / "config"
    dst_cfg.mkdir(parents=True, exist_ok=True)
    if src_cfg.is_dir():
        for name in ("iris.properties", "sodium-options.json"):
            src_f = src_cfg / name
            if src_f.is_file():
                shutil.copy2(src_f, dst_cfg / name)

    src_packs = instance_dir / "shaderpacks"
    dst_packs = game_dir / "shaderpacks"
    dst_packs.mkdir(parents=True, exist_ok=True)
    if src_packs.is_dir():
        for entry in src_packs.iterdir():
            if shader_profile and entry.name.endswith(".txt") and entry.is_file():
                lines = entry.read_text(encoding="utf-8").splitlines()
                info_val = PROFILE_TO_INFO[shader_profile.lower()]
                updated = [ln for ln in lines if not ln.startswith("INFO=")]
                updated.append(f"INFO={info_val}")
                (dst_packs / entry.name).write_text("\n".join(updated) + "\n", encoding="utf-8")
            else:
                (dst_packs / entry.name).symlink_to(entry)


def capture_java_poses(
    *,
    instance_dir: Path,
    world_dir: Path,
    poses_path: Path,
    out_dir: Path,
    mc_dir: Path | None = None,
    version_id: str | None = None,
    java_bin: str | Path | None = None,
    javac_bin: str | Path | None = None,
    width: int = 1280,
    height: int = 720,
    render_distance: int = 16,
    shader_profile: str | None = None,
    hidden: bool = True,
    all_mods: bool = False,
    timeout_sec: int | None = None,
) -> dict[str, Path]:
    """Run Java Minecraft 26.3 invisibly in an isolated temp gameDir and capture all poses."""
    inst = instance_dir.expanduser().resolve()
    world_src = world_dir.expanduser().resolve()
    poses_file = poses_path.expanduser().resolve()
    out = out_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    if not world_src.is_dir():
        raise RuntimeError(f"World directory not found: {world_src}")
    if not poses_file.is_file():
        raise RuntimeError(f"Poses JSON not found: {poses_file}")

    poses_raw = json.loads(poses_file.read_text(encoding="utf-8"))
    pose_list = poses_raw if isinstance(poses_raw, list) else poses_raw["poses"]
    expected_names = [str(p["name"]) for p in pose_list]
    eff_timeout = max(300, len(pose_list) * 25) if (timeout_sec is None or timeout_sec <= 0) else int(timeout_sec)

    java_exe, javac_exe = find_jdk25(java_override=java_bin, javac_override=javac_bin)
    mc_root = infer_mc_dir(inst, mc_dir)
    vid, v_json, p_json = resolve_fabric_version(mc_root, version_id)
    classpath = collect_classpath(mc_root, v_json, p_json)
    capture_jar = ensure_capture_mod_jar(javac_exe, classpath)

    assets_dir = mc_root / "assets"
    asset_index = str((p_json.get("assetIndex") or {}).get("id") or p_json.get("assets") or "26.3")
    main_class = str(v_json.get("mainClass") or "net.fabricmc.loader.impl.launch.knot.KnotClient")

    tmp_root = Path(tempfile.mkdtemp(prefix="rphoton_java_oracle_"))
    try:
        game_dir = tmp_root / "game"
        cap_out = tmp_root / "cap_out"
        game_dir.mkdir()
        cap_out.mkdir()

        world_name = "oracle_world"
        shutil.copytree(world_src, game_dir / "saves" / world_name)
        _write_java_options(game_dir, width=width, height=height, render_distance=render_distance)
        _stage_mods_and_shaders(
            inst, game_dir, capture_jar, all_mods=all_mods, shader_profile=shader_profile
        )

        cp_str = os.pathsep.join(str(p) for p in classpath)
        cmd = [
            str(java_exe),
            "-Xms1G",
            "-Xmx4G",
            f"-Drphoton.poses={poses_file}",
            f"-Drphoton.outdir={cap_out}",
            f"-Drphoton.hidden={'true' if hidden else 'false'}",
            "-cp",
            cp_str,
            main_class,
            "--version",
            vid,
            "--gameDir",
            str(game_dir),
            "--assetsDir",
            str(assets_dir),
            "--assetIndex",
            asset_index,
            "--username",
            "OracleBot",
            "--uuid",
            "00000000000000000000000000000000",
            "--accessToken",
            "0",
            "--userType",
            "legacy",
            "--width",
            str(int(width)),
            "--height",
            str(int(height)),
            "--quickPlaySingleplayer",
            world_name,
        ]

        env = dict(os.environ)
        env["ALSOFT_DRIVERS"] = "null"
        if hidden and env.get("DISPLAY"):
            # Force SDL3 X11 backend when hidden so Wayland tiling compositors never map a surface.
            env.pop("WAYLAND_DISPLAY", None)

        log_path = out / "java_oracle.log"
        with open(log_path, "wb") as log_fh:
            proc = subprocess.Popen(cmd, cwd=str(game_dir), env=env, stdout=log_fh, stderr=subprocess.STDOUT)
            try:
                rc = proc.wait(timeout=eff_timeout)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise RuntimeError(f"Java oracle timed out after {eff_timeout}s (see {log_path})")

        shots_dir = cap_out / "screenshots"
        captured: dict[str, Path] = {}
        missing: list[str] = []
        for name in expected_names:
            src_png = shots_dir / f"{name}.png"
            if src_png.is_file():
                dst_png = out / f"{name}.png"
                shutil.copy2(src_png, dst_png)
                captured[name] = dst_png
            else:
                missing.append(name)

        if missing:
            raise RuntimeError(
                f"Java oracle exited (rc={rc}) with missing screenshot(s): {missing} (see {log_path})"
            )
        return captured
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Capture exact-pose Java 26.3 Photon screenshots headlessly.")
    p.add_argument("--instance", required=True, type=Path, help="Fabric 26.3 instance dir (mods/, config/, shaderpacks/)")
    p.add_argument("--world", required=True, type=Path, help="World save directory to copy into isolated temp gameDir")
    p.add_argument("--poses", required=True, type=Path, help="Shared poses.json file")
    p.add_argument("--out-dir", required=True, type=Path, help="Output directory for <pose_name>.png files")
    p.add_argument("--mc-dir", type=Path, default=None, help="Minecraft root (versions/, libraries/, assets/)")
    p.add_argument("--version-id", default=None, help="Explicit Fabric version id (auto-detected if omitted)")
    p.add_argument("--java", type=Path, default=None, help="Path to JDK 25+ java binary")
    p.add_argument("--javac", type=Path, default=None, help="Path to JDK 25+ javac binary")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--render-distance", type=int, default=16)
    p.add_argument("--profile", choices=["Low", "Medium", "High", "Ultra"], default=None)
    p.add_argument("--visible", action="store_true", help="Show the Java window instead of hiding it")
    p.add_argument("--all-mods", action="store_true", help="Symlink all jars from instance/mods instead of core stack")
    p.add_argument("--timeout", type=int, default=0, help="Timeout in seconds (0 = auto: max(300, poses*25))")
    args = p.parse_args(argv)

    captured = capture_java_poses(
        instance_dir=args.instance,
        world_dir=args.world,
        poses_path=args.poses,
        out_dir=args.out_dir,
        mc_dir=args.mc_dir,
        version_id=args.version_id,
        java_bin=args.java,
        javac_bin=args.javac,
        width=args.width,
        height=args.height,
        render_distance=args.render_distance,
        shader_profile=args.profile,
        hidden=not args.visible,
        all_mods=args.all_mods,
        timeout_sec=args.timeout,
    )
    print(f"[JavaOracle] Captured {len(captured)} pose(s) -> {args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
