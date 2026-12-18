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
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACK_DIR = ROOT / "pack"
DIST_DIR = ROOT / "dist"
LANG_DIR = ROOT / "lang"
LANG_FILES = {"en": LANG_DIR / "en_us.json", "ru": LANG_DIR / "ru_ru.json"}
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


_SECTION_HEADER_RE = re.compile(r"^\s*(\[\[?[^\]]+\]?\])\s*(?:#.*)?$")
_ID_LINE_RE = re.compile(r'^(\s*id\s*=\s*)"([^"]+)"(\s*(?:#.*)?)$')
_NAME_LINE_RE = re.compile(r'^(\s*name\s*=\s*)"((?:[^"\\]|\\.)*)"(\s*(?:#.*)?)$')
_DESC_LINE_RE = re.compile(r'^(\s*description\s*=\s*)"((?:[^"\\]|\\.)*)"(\s*(?:#.*)?)$')
_DEFAULT_LINE_RE = re.compile(r'^(\s*default\s*=\s*)"((?:[^"\\]|\\.)*)"(\s*(?:#.*)?)$')
_VALUES_LINE_RE = re.compile(r'^(\s*values\s*=\s*)(\[[^\n]*\])(\s*(?:#.*)?)$')


def _replace_toml_str_line(line: str, regex: re.Pattern[str], value: str) -> str:
    nl = "\n" if line.endswith("\n") else ""
    body = line[:-1] if nl else line
    m = regex.match(body)
    if not m:
        return line
    return f"{m.group(1)}{json.dumps(value, ensure_ascii=False)}{m.group(3)}{nl}"


def load_lang_map(lang: str, lang_dir: Path = LANG_DIR) -> dict[str, str]:
    """Load `en` (`en_us.json`) or `ru` (`ru_ru.json`) translation dictionary."""
    if lang == "en":
        path = lang_dir / "en_us.json"
    elif lang == "ru":
        path = lang_dir / "ru_ru.json"
    else:
        raise ValueError(f"Unsupported lang {lang!r}; expected 'en' or 'ru'")
    if not path.is_file():
        raise FileNotFoundError(f"Localization file missing at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def localize_manifest_text(
    toml_text: str,
    lang_map: dict[str, str],
    *,
    pack_name_suffix: str | None = None,
) -> str:
    """Replace display `name`, `description`, and translated choice `values` labels.

    Choice options are saved by numeric index in Horizon, so translating non-numeric
    display labels (with `default` remapped to the same index) preserves option contracts.
    Numeric choices (such as `shadow_resolution` / `shadow_distance`) remain untouched.
    """
    orig = tomllib.loads(toml_text)
    orig_opts = {o["id"]: o for o in orig.get("options", [])}
    lines = toml_text.splitlines(keepends=True)
    header_idxs = [i for i, line in enumerate(lines) if _SECTION_HEADER_RE.match(line)]
    bounds = [0, *header_idxs, len(lines)]

    for b_idx in range(len(bounds) - 1):
        start, end = bounds[b_idx], bounds[b_idx + 1]
        if start >= end:
            continue
        if b_idx == 0:
            section = "top"
            body_start = start
        else:
            m = _SECTION_HEADER_RE.match(lines[start])
            section = m.group(1) if m else ""
            body_start = start + 1

        if section == "top":
            for i in range(body_start, end):
                body = lines[i].rstrip("\r\n")
                nm = _NAME_LINE_RE.match(body)
                if nm and pack_name_suffix:
                    base_name = json.loads(f'"{nm.group(2)}"')
                    lines[i] = _replace_toml_str_line(lines[i], _NAME_LINE_RE, f"{base_name} ({pack_name_suffix})")
                elif _DESC_LINE_RE.match(body) and lang_map.get("desc.pack"):
                    lines[i] = _replace_toml_str_line(lines[i], _DESC_LINE_RE, lang_map["desc.pack"])
            continue

        if section not in ("[[options]]", "[[pages]]"):
            continue
        prefix = "option" if section == "[[options]]" else "page"
        entry_id: str | None = None
        name_idx: int | None = None
        desc_idx: int | None = None
        values_idx: int | None = None
        default_idx: int | None = None
        for i in range(body_start, end):
            body = lines[i].rstrip("\r\n")
            im = _ID_LINE_RE.match(body)
            if im and entry_id is None:
                entry_id = im.group(2)
            if name_idx is None and _NAME_LINE_RE.match(body):
                name_idx = i
            if desc_idx is None and _DESC_LINE_RE.match(body):
                desc_idx = i
            if values_idx is None and _VALUES_LINE_RE.match(body):
                values_idx = i
            if default_idx is None and _DEFAULT_LINE_RE.match(body):
                default_idx = i
        if entry_id is None:
            continue
        translated = lang_map.get(f"{prefix}.{entry_id}")
        if name_idx is not None and translated:
            lines[name_idx] = _replace_toml_str_line(lines[name_idx], _NAME_LINE_RE, translated)
        desc_key = f"desc.{prefix}.{entry_id}"
        if desc_idx is not None and lang_map.get(desc_key):
            lines[desc_idx] = _replace_toml_str_line(lines[desc_idx], _DESC_LINE_RE, lang_map[desc_key])
        if prefix == "option" and values_idx is not None and entry_id in orig_opts:
            orig_values = orig_opts[entry_id].get("values")
            if isinstance(orig_values, list) and orig_values:
                keys = [f"value.{entry_id}.{idx}" for idx in range(len(orig_values))]
                if all(lang_map.get(k) for k in keys):
                    new_values = [lang_map[k] for k in keys]
                    if len(set(new_values)) != len(new_values):
                        raise ValueError(f"Duplicate localized values for option {entry_id}: {new_values}")
                    nl = "\n" if lines[values_idx].endswith("\n") else ""
                    vm = _VALUES_LINE_RE.match(lines[values_idx].rstrip("\r\n"))
                    if vm:
                        arr_text = json.dumps(new_values, ensure_ascii=False)
                        lines[values_idx] = f"{vm.group(1)}{arr_text}{vm.group(3)}{nl}"
                    orig_default = orig_opts[entry_id].get("default")
                    if default_idx is not None and orig_default in orig_values:
                        def_pos = orig_values.index(orig_default)
                        lines[default_idx] = _replace_toml_str_line(
                            lines[default_idx], _DEFAULT_LINE_RE, new_values[def_pos]
                        )

    result = "".join(lines)
    parsed = tomllib.loads(result)
    if lang_map.get("desc.pack") and parsed.get("description") != lang_map["desc.pack"]:
        raise ValueError(f"Failed to localize desc.pack: got {parsed.get('description')!r}")
    for opt_o, opt_p in zip(orig.get("options", []), parsed.get("options", [])):
        oid = opt_o["id"]
        expected = lang_map.get(f"option.{oid}", opt_o["name"])
        if opt_p["name"] != expected:
            raise ValueError(f"Failed to localize option.{oid}: got {opt_p['name']!r}, expected {expected!r}")
        if opt_o.get("description"):
            exp_desc = lang_map.get(f"desc.option.{oid}", opt_o["description"])
            if opt_p.get("description") != exp_desc:
                raise ValueError(f"Failed to localize desc.option.{oid}: got {opt_p.get('description')!r}")
        orig_vals = opt_o.get("values")
        if isinstance(orig_vals, list) and orig_vals:
            val_keys = [f"value.{oid}.{idx}" for idx in range(len(orig_vals))]
            exp_vals = [lang_map[k] for k in val_keys] if all(lang_map.get(k) for k in val_keys) else orig_vals
            if opt_p.get("values") != exp_vals:
                raise ValueError(f"Localized values mismatch for {oid}: {opt_p.get('values')!r} != {exp_vals!r}")
            exp_default = exp_vals[orig_vals.index(opt_o["default"])]
            if opt_p.get("default") != exp_default:
                raise ValueError(f"Localized default mismatch for {oid}: {opt_p.get('default')!r} != {exp_default!r}")
        elif opt_p.get("default") != opt_o.get("default"):
            raise ValueError(f"Localization unexpectedly altered default for {oid}")
    for pg_o, pg_p in zip(orig.get("pages", []), parsed.get("pages", [])):
        pid = pg_o["id"]
        expected = lang_map.get(f"page.{pid}", pg_o["name"])
        if pg_p["name"] != expected:
            raise ValueError(f"Failed to localize page.{pid}: got {pg_p['name']!r}, expected {expected!r}")
        if pg_o.get("description"):
            exp_desc = lang_map.get(f"desc.page.{pid}", pg_o["description"])
            if pg_p.get("description") != exp_desc:
                raise ValueError(f"Failed to localize desc.page.{pid}: got {pg_p.get('description')!r}")
    return result


def build_hshader(
    pack_dir: Path = PACK_DIR,
    out_dir: Path = DIST_DIR,
    *,
    lang: str = "en",
) -> tuple[Path, dict]:
    """Check and build `rphoton-<version>-<lang>.hshader` into `out_dir`."""
    if lang not in LANG_FILES:
        raise ValueError(f"Unsupported lang {lang!r}; expected one of {sorted(LANG_FILES)}")
    manifest = read_manifest(pack_dir)
    pack_id = str(manifest["id"])
    version = str(manifest["version"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{pack_id}-{version}-{lang}.hshader"

    def _pack_from(src_dir: Path) -> dict:
        report = check_pack(src_dir)
        proc = subprocess.run(
            [SHADER_BIN, "pack", str(src_dir), "--out", str(out_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"horizon-shader pack failed: {proc.stdout}\n{proc.stderr}")
        stats = verify_hshader_archive(out_path)
        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
        return {"report": report, "stats": stats, "sha256": sha, "id": pack_id, "version": version, "lang": lang}

    if lang == "en":
        return out_path, _pack_from(pack_dir)

    lang_map = load_lang_map(lang)
    with tempfile.TemporaryDirectory(prefix=f"rphoton_{lang}_") as tmp:
        staged = Path(tmp) / "pack"
        shutil.copytree(pack_dir, staged)
        manifest_path = staged / "horizon-shaders.toml"
        localized = localize_manifest_text(
            manifest_path.read_text(encoding="utf-8"),
            lang_map,
            pack_name_suffix=lang.upper(),
        )
        manifest_path.write_text(localized, encoding="utf-8")
        return out_path, _pack_from(staged)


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
    parser.add_argument(
        "--lang",
        choices=["en", "ru", "all"],
        default="all",
        help="Language variant(s) to build (default: all -> en + ru)",
    )
    parser.add_argument(
        "--install-lang",
        choices=["en", "ru"],
        default=None,
        help="Which built variant to install when --lang all --install is used (default: ru)",
    )
    parser.add_argument("--install", action="store_true", help="Deploy to resolved Horizon instance shaderpacks/")
    parser.add_argument("--instance", default=None, help="Explicit Horizon instance id/name")
    parser.add_argument("--show-instance", action="store_true", help="Print resolved target instance and exit")
    args = parser.parse_args(argv)

    if args.show_instance:
        inst_id, inst_dir = resolve_target_instance(pack_id=DEFAULT_PACK_ID, instance=args.instance)
        print(json.dumps({"instance_id": inst_id, "home": str(inst_dir)}, ensure_ascii=False))
        return 0

    langs = ["en", "ru"] if args.lang == "all" else [args.lang]
    built: dict[str, tuple[Path, dict]] = {}
    for lang in langs:
        out_path, meta = build_hshader(Path(args.pack_dir), Path(args.out_dir), lang=lang)
        built[lang] = (out_path, meta)
        print(
            f"Built {out_path.name}: {meta['stats']['files']} files, "
            f"{meta['stats']['compressed_bytes'] / 1024:.1f} KiB zip, sha256={meta['sha256'][:12]}..."
        )
    if args.install:
        chosen = args.install_lang or (langs[0] if len(langs) == 1 else "ru")
        if chosen not in built:
            raise ValueError(f"--install-lang {chosen!r} was not built (built: {sorted(built)})")
        out_path, meta = built[chosen]
        inst_id, dst = deploy_to_instance(out_path, pack_id=meta["id"], instance=args.instance)
        print(f"Installed to instance {inst_id!r}: {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
