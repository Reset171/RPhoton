# RPhoton Java Oracle Capture Mod (Fabric 26.3)

Minimal Fabric client mod used by `tools/e2e/java_oracle.py` and `tools/e2e/visual_diff.py`
to capture deterministic Java Minecraft 26.3 (`Iris + Sodium + Photon`) reference frames:

- `HiddenWindowMixin`: adds `SDL_WINDOW_HIDDEN` (`8L`) to `Window.createWindow` so Java runs
  with full GPU hardware acceleration without opening any visible desktop window.
- `CameraLockMixin`: locks `net.minecraft.client.Camera` to the exact 64-bit eye pose
  `(x, y, z, yaw, pitch)` and optional FOV before frustum culling, matching Horizon `camera pose`.
- `CaptureState` + `AutoCaptureMixin`: reads a shared `poses.json`, runs per-pose `setup`
  commands (e.g. spawning frozen entities), switches dimensions, sets instant rain/thunder
  levels, freezes ticks (`/tick freeze`), waits for chunk compilation, captures PNG screenshots,
  and exits cleanly.

Built automatically on demand by `python3 -m tools.e2e.java_oracle` using JDK 25+.
