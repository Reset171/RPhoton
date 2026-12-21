"""Strictly isolated Horizon control harness for RPhoton E2E tests.

Isolation guarantees:
- Resolves the dedicated `rphoton` instance via `resolve_target_instance("rphoton")`
- Never attaches to `$XDG_RUNTIME_DIR/horizon-control.sock` or personal user worlds
- Uses a unique UNIX socket and temporary `--player-dir` inside `tempfile.gettempdir()`
- Configures deterministic `HORIZON_STILL=1` capture defaults (LOD 0, chunk fade 0, TAA/shadow cache off)
- Polls `proc.poll()` while waiting for startup so crashes fail immediately with client log tail
- Shuts down cleanly via `quit` with `terminate()` fallback only on timeout
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from tools.build.package import DEFAULT_PACK_ID, LAUNCHER_BIN, resolve_target_instance

DEFAULT_CONNECT_TIMEOUT = int(os.environ.get("HORIZON_CONNECT_TIMEOUT", "60"))
DEFAULT_READY_TIMEOUT = int(os.environ.get("HORIZON_READY_TIMEOUT", "120"))


def _tail_log(log_path: Path | None, max_lines: int = 60) -> str:
    if not log_path or not log_path.is_file():
        return "(no client log)"
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:]) if lines else "(empty client log)"


def make_isolated_socket(prefix: str = "rphoton_iso") -> Path:
    return Path(tempfile.gettempdir()) / f"{prefix}_{os.getpid()}_{int(time.time() * 1000)}.sock"


def cleanup_stale_sockets(prefix: str = "rphoton_iso_") -> int:
    """Safely close and remove stale temporary RPhoton control sockets."""
    tmp = Path(tempfile.gettempdir())
    removed = 0
    for sock_path in tmp.glob(f"{prefix}*.sock"):
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(2.0)
                s.connect(str(sock_path))
                s.sendall(b"quit\n")
        except OSError:
            pass
        try:
            sock_path.unlink(missing_ok=True)
            removed += 1
        except OSError:
            pass
    return removed


def _write_still_configs(
    player_dir: Path,
    *,
    render_distance: int = 10,
    hdr: bool = False,
    uncapped: bool = False,
) -> None:
    """Write deterministic options.txt and horizon-graphics.txt inside the temp player dir."""
    opts = [
        "version:4900",
        "chunkSectionFadeInTime:0.0",
        f"renderDistance:{int(render_distance)}",
        "fov:0.0",
        "fovEffectScale:0.0",
        "gamma:0.5",
        "bobView:false",
        "enableVsync:false",
        'graphicsPreset:"custom"',
        "entityShadows:true",
        "ao:true",
        "vignette:false",
        "particles:2",
        'cloudStatus:"off"',
        "biomeBlendRadius:2",
        "tutorialStep:none",
        "autoJump:false",
    ]
    if uncapped:
        opts.extend(["maxFps:260", 'inactivityFpsLimit:"minimized"'])
    (player_dir / "options.txt").write_text("\n".join(opts) + "\n", encoding="utf-8")

    gfx = [
        "preset:custom",
        "lodDistance:0",
        "shadowCache:false",
        "taa:false",
        "fxaa:false",
        "upscaling:native",
        "frameGeneration:off",
        "resolutionScale:100",
        "dynamicResolution:false",
        f"workers:{0 if uncapped else 1}",
        "sky:true",
        "fog:true",
        "weather:true",
        "animatedTextures:true",
        f"hdr:{'on' if hdr else 'off'}",
    ]
    if uncapped:
        gfx.append("batteryMode:false")
    (player_dir / "horizon-graphics.txt").write_text("\n".join(gfx) + "\n", encoding="utf-8")


class RPhotonHarness:
    """Context-managed isolated Horizon session for deterministic shader captures."""

    def __init__(
        self,
        shader_pack: Path | str | None = None,
        *,
        instance: str | None = None,
        world: str | None = None,
        seed: int = 12345,
        width: int = 1280,
        height: int = 720,
        render_distance: int = 10,
        hdr: bool = False,
        still: bool = True,
        ray_tracing: bool | None = None,
        keep_world: bool = False,
        uncapped: bool = False,
    ) -> None:
        self.inst_id, self.inst_home = resolve_target_instance(
            pack_id=DEFAULT_PACK_ID, instance=instance
        )
        self.shader_pack = Path(shader_pack).resolve() if shader_pack else None
        self.world = world or f"rphoton_e2e_{os.getpid()}_{int(time.time())}"
        self.seed = int(seed)
        self.width = int(width)
        self.height = int(height)
        self.render_distance = int(render_distance)
        self.hdr = bool(hdr)
        self.still = bool(still)
        self.ray_tracing = ray_tracing
        self.keep_world = bool(keep_world)
        self.uncapped = bool(uncapped)

        self.socket_path = make_isolated_socket()
        self.player_dir: Path | None = None
        self.log_path: Path | None = None
        self.proc: subprocess.Popen[bytes] | None = None
        self.sock: socket.socket | None = None
        self._rx_buf = b""
        self._hud_hidden = False
        self._last_client_log = ""
        self._saved_inst_gfx: str | None = "__unset__"
        self.created_worlds: set[str] = {self.world}

    def _restore_inst_gfx(self) -> None:
        saved = getattr(self, "_saved_inst_gfx", "__unset__")
        if saved == "__unset__":
            return
        self._saved_inst_gfx = "__unset__"
        inst_gfx = self.inst_home / "horizon-graphics.txt"
        try:
            if saved is not None:
                inst_gfx.write_text(saved, encoding="utf-8")
            elif inst_gfx.is_file():
                inst_gfx.unlink(missing_ok=True)
        except OSError:
            pass

    def __enter__(self) -> RPhotonHarness:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.stop()
        return False

    def start(self, timeout: int = DEFAULT_CONNECT_TIMEOUT) -> None:
        self.player_dir = Path(tempfile.mkdtemp(prefix="rphoton_player_"))
        _write_still_configs(
            self.player_dir,
            render_distance=self.render_distance,
            hdr=self.hdr,
            uncapped=self.uncapped,
        )
        # Also ensure the instance-level graphics config satisfies screenshot-sequence preconditions
        # without touching user worlds or unrelated instances.
        inst_gfx = self.inst_home / "horizon-graphics.txt"
        self._saved_inst_gfx = inst_gfx.read_text(encoding="utf-8") if inst_gfx.is_file() else None
        atexit.register(self._restore_inst_gfx)
        inst_gfx.write_text(
            (self.player_dir / "horizon-graphics.txt").read_text(encoding="utf-8"),
            encoding="utf-8",
        )

        self.log_path = self.socket_path.with_suffix(".log")
        cmd = [LAUNCHER_BIN, "play"]
        if self.inst_id:
            cmd += ["--instance", self.inst_id]
        cmd += [
            "--world",
            self.world,
            "--creative",
            "--arg",
            "--seed",
            "--arg",
            str(self.seed),
            "--arg",
            "--width",
            "--arg",
            str(self.width),
            "--arg",
            "--height",
            "--arg",
            str(self.height),
            "--arg",
            "--render-distance",
            "--arg",
            str(self.render_distance),
            "--arg",
            "--offscreen",
            "--arg",
            "--control-socket",
            "--arg",
            str(self.socket_path),
            "--arg",
            "--player-dir",
            "--arg",
            str(self.player_dir),
        ]

        env = dict(os.environ)
        env["HORIZON_NO_AUDIO"] = "1"
        env["HORIZON_TELEMETRY_URL"] = "off"
        env["HORIZON_CONTROL"] = str(self.socket_path)
        env.setdefault("WGPU_BACKEND", "vulkan")
        env.setdefault("RUST_BACKTRACE", "1")
        if self.still:
            env["HORIZON_STILL"] = "1"
        if self.shader_pack is not None:
            env["HORIZON_SHADER_PACK"] = str(self.shader_pack)
        else:
            env.pop("HORIZON_SHADER_PACK", None)
        if self.ray_tracing is True:
            env["HORIZON_RAY_TRACING"] = "1"
        elif self.ray_tracing is False:
            env["HORIZON_RAY_TRACING"] = "0"

        with open(self.log_path, "wb") as log_fh:
            self.proc = subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT)

        self._connect(timeout=timeout)
        self.wait_ready()

    def _connect(self, timeout: int = DEFAULT_CONNECT_TIMEOUT) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc is not None:
                rc = self.proc.poll()
                if rc is not None:
                    raise RuntimeError(
                        f"Horizon exited early (rc={rc}) before opening {self.socket_path}:\n"
                        f"{_tail_log(self.log_path)}"
                    )
            if self.socket_path.exists():
                try:
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.connect(str(self.socket_path))
                    s.settimeout(120.0)
                    self.sock = s
                    return
                except OSError:
                    pass
            time.sleep(0.3)
        raise TimeoutError(
            f"Control socket {self.socket_path} did not open within {timeout}s:\n"
            f"{_tail_log(self.log_path)}"
        )

    def raw(self, line: str) -> dict[str, Any]:
        if self.sock is None:
            raise RuntimeError("Not connected to Horizon control socket")
        self.sock.sendall((line.strip() + "\n").encode("utf-8"))
        while True:
            nl = self._rx_buf.find(b"\n")
            if nl != -1:
                raw_line = self._rx_buf[:nl]
                self._rx_buf = self._rx_buf[nl + 1 :]
                return json.loads(raw_line.decode("utf-8"))
            chunk = self.sock.recv(16384)
            if not chunk:
                raise ConnectionResetError(
                    f"Horizon control socket closed while running {line!r}:\n{_tail_log(self.log_path)}"
                )
            self._rx_buf += chunk

    def cmd(self, slash_cmd: str) -> dict[str, Any]:
        c = slash_cmd.strip()
        if not c.startswith("/"):
            c = "/" + c
        return self.raw(f"chat {c}")

    def state(self) -> dict[str, Any]:
        return self.raw("state")

    def status(self) -> dict[str, Any]:
        return self.raw("status")

    def chat_log(self, count: int = 20) -> dict[str, Any]:
        return self.raw(f"chat-log {int(count)}")

    def wait_ticks(self, ticks: int = 5) -> dict[str, Any]:
        return self.raw(f"wait {int(ticks)}")

    def wait_ready(self, timeout: int = DEFAULT_READY_TIMEOUT) -> dict[str, Any]:
        deadline = time.time() + timeout
        last_state: Any = None
        while time.time() < deadline:
            if self.proc is not None:
                rc = self.proc.poll()
                if rc is not None:
                    raise RuntimeError(
                        f"Horizon exited (rc={rc}) during wait_ready:\n{_tail_log(self.log_path)}"
                    )
            try:
                st = self.state()
                last_state = st
                scr = st.get("screen")
                if scr == "playing" and st.get("player"):
                    self.raw("lod-distance 0")
                    self.raw("options-set chunkSectionFadeInTime 0.0")
                    self.raw("options-set vignette false")
                    self.wait_settled(timeout=60)
                    return st
                if scr == "paused":
                    self.raw("resume")
            except Exception:
                pass
            time.sleep(0.4)
        raise TimeoutError(f"World not ready in {timeout}s (last={last_state}):\n{_tail_log(self.log_path)}")

    def wait_settled(self, timeout: int = 60) -> None:
        """Wait until terrain loading and chunk/mesh uploads finish."""
        deadline = time.time() + timeout
        stable_checks = 0
        while time.time() < deadline:
            st = self.status()
            loading = bool(st.get("terrain_loading", False)) or int(st.get("pending_chunks", 0)) > 0
            if not loading:
                stable_checks += 1
                if stable_checks >= 2:
                    return
            else:
                stable_checks = 0
            time.sleep(0.25)

    def set_camera_pose(self, x: float, y: float, z: float, yaw: float, pitch: float) -> dict[str, Any]:
        return self.raw(f"camera pose {x:.3f} {y:.3f} {z:.3f} {yaw:.3f} {pitch:.3f}")

    def clear_camera_pose(self) -> dict[str, Any]:
        return self.raw("camera off")

    def hide_hud(self) -> None:
        if not self._hud_hidden:
            self.raw("key f1 tap")
            self._hud_hidden = True
            time.sleep(0.15)

    def screenshot_sequence(
        self,
        path: Path,
        *,
        frames: int = 24,
        step_ms: float = 50.0,
        settle_timeout: int = 90,
    ) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.wait_settled(timeout=settle_timeout)
        deadline = time.time() + settle_timeout
        last_res: dict[str, Any] = {}
        while time.time() < deadline:
            res = self.raw(f"screenshot-sequence {int(frames)} {step_ms:.6f} {path}")
            last_res = res
            err = str(res.get("error") or "")
            if not err and res.get("ok") is not False:
                if not path.is_file():
                    raise RuntimeError(f"screenshot-sequence returned ok but file missing: {path}")
                return res
            low = err.lower()
            if "nothing left to load" in low or "still loading" in low or "already pending" in low:
                time.sleep(0.4)
                continue
            raise RuntimeError(f"screenshot-sequence failed for {path.name}: {res}")
        chat_tail: Any = None
        try:
            chat_tail = self.chat_log(20)
        except Exception:
            pass
        raise RuntimeError(
            f"screenshot-sequence timed out waiting for settled world ({path.name}): "
            f"{last_res} | chat={chat_tail}"
        )

    def gpu_passes_bench(self, seconds: float = 2.0, *, mode: str = "detail") -> dict[str, Any]:
        self.raw(f"gpu-passes {mode}")
        res = self.raw(f"bench {seconds:.2f}")
        self.raw("gpu-passes off")
        return res

    def read_client_log(self) -> str:
        parts: list[str] = []
        if self.log_path and self.log_path.is_file():
            parts.append(self.log_path.read_text(encoding="utf-8", errors="replace"))
        if self.player_dir:
            latest = self.player_dir / "logs" / "latest.log"
            if latest.is_file():
                parts.append("=== player_dir/logs/latest.log ===\n" + latest.read_text(encoding="utf-8", errors="replace"))
        if parts:
            self._last_client_log = "\n".join(parts)
        return self._last_client_log

    def stop(self) -> None:
        if self.sock is not None:
            try:
                self.raw("quit")
            except Exception:
                pass
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None

        if self.proc is not None:
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            self.proc = None

        # Restore instance graphics file if modified and unregister atexit hook
        atexit.unregister(self._restore_inst_gfx)
        self._restore_inst_gfx()

        if self.socket_path.exists():
            self.socket_path.unlink(missing_ok=True)
        if not self.keep_world:
            saves_dir = self.inst_home / "saves"
            for w in self.created_worlds:
                if w.startswith("rphoton_e2e_"):
                    shutil.rmtree(saves_dir / w, ignore_errors=True)
        self.read_client_log()
        if self.player_dir and self.player_dir.exists():
            shutil.rmtree(self.player_dir, ignore_errors=True)
            self.player_dir = None
