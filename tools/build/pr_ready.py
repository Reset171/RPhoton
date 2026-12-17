"""Pre-flight validation suite for RPhoton (syntax, hygiene, bounds, shader check, tests)."""

from __future__ import annotations

import argparse
import json
import py_compile
import re
import subprocess
import sys
import tomllib
from pathlib import Path

from tools.build.package import (
    MAX_OTHER_BYTES,
    MAX_TOTAL_BYTES,
    MAX_WGSL_BYTES,
    PACK_DIR,
    ROOT,
    check_pack,
)

MAX_SOURCE_LINES = 700
SOURCE_EXTS = {".py", ".wgsl", ".rs"}
PRIVACY_PATTERNS = [
    re.compile(r"/home/[a-zA-Z0-9._-]+/"),
    re.compile(r"\.gemini/antigravity"),
    re.compile(r"\bhorizon-2\b"),
    re.compile(r"\bJUJ\b"),
    re.compile(r"Новый мир"),
]
FORBIDDEN_TRACKED_PREFIXES = (".agents/", ".opencode/")


def _tracked_or_repo_files() -> list[Path]:
    """Return all non-ignored repository files (preferring `git ls-files` + untracked non-ignored)."""
    try:
        out = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=str(ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return [ROOT / line for line in out.splitlines() if line.strip() and (ROOT / line).is_file()]
    except Exception:
        files: list[Path] = []
        for p in ROOT.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT).as_posix()
            if rel.startswith((".git/", ".agents/", ".opencode/", "dist/", "target/", ".local/")):
                continue
            if "__pycache__/" in rel:
                continue
            files.append(p)
        return sorted(files)


def check_python_syntax(files: list[Path]) -> list[str]:
    errors: list[str] = []
    for p in files:
        if p.suffix != ".py":
            continue
        try:
            py_compile.compile(str(p), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(f"py_compile failed for {p.relative_to(ROOT)}: {exc}")
    return errors


def check_line_limits(files: list[Path]) -> list[str]:
    errors: list[str] = []
    for p in files:
        if p.suffix not in SOURCE_EXTS:
            continue
        count = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
        if count > MAX_SOURCE_LINES:
            errors.append(f"{p.relative_to(ROOT)} has {count} lines (ceiling {MAX_SOURCE_LINES})")
    return errors


def check_privacy_and_hygiene(files: list[Path]) -> list[str]:
    errors: list[str] = []
    try:
        tracked = subprocess.check_output(
            ["git", "ls-files"], cwd=str(ROOT), text=True, stderr=subprocess.DEVNULL
        ).splitlines()
        for rel in tracked:
            if rel.startswith(FORBIDDEN_TRACKED_PREFIXES):
                errors.append(f"Forbidden private directory tracked in git: {rel}")
    except Exception:
        pass

    self_rel = Path(__file__).resolve().relative_to(ROOT).as_posix()
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        if rel == self_rel:
            continue
        if p.suffix not in {".py", ".wgsl", ".rs", ".toml", ".md", ".txt", ".json", ".lang"}:
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for pat in PRIVACY_PATTERNS:
            m = pat.search(text)
            if m:
                errors.append(f"Privacy violation in {rel}: matched {m.group(0)!r}")
    return errors


def check_license_and_attribution() -> list[str]:
    errors: list[str] = []
    for path in (ROOT / "LICENSE", PACK_DIR / "LICENSE"):
        if not path.is_file():
            errors.append(f"Missing required license file: {path.relative_to(ROOT)}")
            continue
        txt = path.read_text(encoding="utf-8", errors="replace")
        if "SixthSurge" not in txt or "Photon Shaders" not in txt:
            errors.append(f"{path.relative_to(ROOT)} missing SixthSurge Photon Shaders license text")
    readme = ROOT / "README.md"
    if not readme.is_file() or "SixthSurge" not in readme.read_text(encoding="utf-8", errors="replace"):
        errors.append("README.md missing SixthSurge attribution")
    return errors


def check_pack_bounds() -> list[str]:
    errors: list[str] = []
    if not PACK_DIR.is_dir():
        return [f"Missing pack directory: {PACK_DIR}"]
    total = 0
    for p in sorted(PACK_DIR.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        sz = p.stat().st_size
        total += sz
        limit = MAX_WGSL_BYTES if p.suffix == ".wgsl" else MAX_OTHER_BYTES
        if sz > limit:
            errors.append(f"{p.relative_to(ROOT)} is {sz} bytes (limit {limit})")
    if total > MAX_TOTAL_BYTES:
        errors.append(f"pack/ uncompressed total {total} bytes exceeds {MAX_TOTAL_BYTES}")
    return errors


def check_lang_parity() -> list[str]:
    lang_dir = ROOT / "lang"
    if not lang_dir.is_dir():
        return []
    en = lang_dir / "en_us.json"
    ru = lang_dir / "ru_ru.json"
    if not en.is_file() and not ru.is_file():
        return []
    if not en.is_file() or not ru.is_file():
        return ["Both lang/en_us.json and lang/ru_ru.json must exist together"]
    en_keys = set(json.loads(en.read_text(encoding="utf-8")).keys())
    ru_keys = set(json.loads(ru.read_text(encoding="utf-8")).keys())
    errors: list[str] = []
    missing_ru = sorted(en_keys - ru_keys)
    missing_en = sorted(ru_keys - en_keys)
    if missing_ru:
        errors.append(f"lang/ru_ru.json missing {len(missing_ru)} keys (first: {missing_ru[:5]})")
    if missing_en:
        errors.append(f"lang/en_us.json missing {len(missing_en)} keys (first: {missing_en[:5]})")
    return errors


def check_shader_manifest() -> list[str]:
    manifest = PACK_DIR / "horizon-shaders.toml"
    if not manifest.is_file():
        return []
    try:
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        if data.get("api") != "0.2":
            return [f"pack/horizon-shaders.toml must target api = '0.2', got {data.get('api')!r}"]
        check_pack(PACK_DIR)
    except Exception as exc:
        return [f"Shader API check failed: {exc}"]
    return []


def run_unit_tests() -> list[str]:
    errors: list[str] = []
    for test_dir in ("tools/build", "tools/e2e"):
        if not (ROOT / test_dir).is_dir():
            continue
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", test_dir, "-p", "test_*.py"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            errors.append(f"Unit tests failed in {test_dir}:\n{proc.stdout}\n{proc.stderr}")
    parity_toml = ROOT / "tools" / "parity" / "Cargo.toml"
    if parity_toml.is_file():
        proc = subprocess.run(
            ["cargo", "test", "--manifest-path", str(parity_toml)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            errors.append(f"GPU parity tests failed:\n{proc.stdout}\n{proc.stderr}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RPhoton pre-flight verification.")
    parser.add_argument("--quick", action="store_true", help="Run static checks + unit tests + shader check (skip E2E)")
    args = parser.parse_args(argv)

    files = _tracked_or_repo_files()
    checks = [
        ("python syntax", check_python_syntax(files)),
        ("line limits (<=700)", check_line_limits(files)),
        ("privacy & hygiene", check_privacy_and_hygiene(files)),
        ("license & attribution", check_license_and_attribution()),
        ("pack bounds", check_pack_bounds()),
        ("lang parity", check_lang_parity()),
        ("horizon-shader check", check_shader_manifest()),
        ("build unit tests", run_unit_tests()),
    ]
    failed = False
    for name, errs in checks:
        if errs:
            failed = True
            print(f"[FAIL] {name}:")
            for err in errs:
                print(f"  - {err}")
        else:
            print(f"[OK]   {name}")

    if not args.quick and not failed:
        e2e = ROOT / "tools" / "e2e" / "rphoton_e2e.py"
        if e2e.is_file():
            proc = subprocess.run([sys.executable, "-m", "tools.e2e.rphoton_e2e", "--fast"], cwd=str(ROOT))
            if proc.returncode != 0:
                print("[FAIL] e2e --fast")
                return 1
            print("[OK]   e2e --fast")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
