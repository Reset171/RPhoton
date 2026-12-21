package rphotoncap;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.File;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Screenshot;
import net.minecraft.server.level.ServerLevel;

/**
 * Deterministic pose-driven screenshot capture controller for Java Minecraft 26.3.
 * Driven by a shared poses.json passed via -Drphoton.poses=... and -Drphoton.outdir=...
 */
public final class CaptureState {
    public static volatile boolean cameraLocked = false;
    public static volatile double camX = 0.0;
    public static volatile double camY = 64.0;
    public static volatile double camZ = 0.0;
    public static volatile float camYaw = 0.0f;
    public static volatile float camPitch = 0.0f;
    public static volatile float camFov = 0.0f;

    private static final class PoseSpec {
        final String name;
        final String dimension;
        final double x;
        final double y;
        final double z;
        final float yaw;
        final float pitch;
        final float fov;
        final Integer timeTicks;
        final String weather;
        final float rain;
        final float thunder;
        final String gamemode;
        final List<String> effects;
        final List<String> setup;
        final List<String> cleanup;
        final int waitTicks;
        final int setupWaitTicks;
        final int frames;
        final double stepMs;
        final boolean freezeTicks;
        final boolean resetSmooth;
        final boolean clearParticles;

        PoseSpec(
            String name,
            String dimension,
            double x,
            double y,
            double z,
            float yaw,
            float pitch,
            float fov,
            Integer timeTicks,
            String weather,
            float rain,
            float thunder,
            String gamemode,
            List<String> effects,
            List<String> setup,
            List<String> cleanup,
            int waitTicks,
            int setupWaitTicks,
            int frames,
            double stepMs,
            boolean freezeTicks,
            boolean resetSmooth,
            boolean clearParticles
        ) {
            this.name = name;
            this.dimension = dimension;
            this.x = x;
            this.y = y;
            this.z = z;
            this.yaw = yaw;
            this.pitch = pitch;
            this.fov = fov;
            this.timeTicks = timeTicks;
            this.weather = weather;
            this.rain = rain;
            this.thunder = thunder;
            this.gamemode = gamemode;
            this.effects = effects;
            this.setup = setup;
            this.cleanup = cleanup;
            this.waitTicks = waitTicks;
            this.setupWaitTicks = setupWaitTicks;
            this.frames = frames;
            this.stepMs = stepMs;
            this.freezeTicks = freezeTicks;
            this.resetSmooth = resetSmooth;
            this.clearParticles = clearParticles;
        }
    }

    private static final int STAGE_ENTER_POSE = 0;
    private static final int STAGE_SERVER_SETTLE = 1;
    private static final int STAGE_WAIT_CHUNKS_AND_GRAB = 2;
    private static final int STAGE_WAIT_FILE = 3;
    private static final int STAGE_WAIT_CLEANUP = 4;
    private static final int STAGE_RUN_SEQUENCE = 5;
    private static final int STAGE_WAIT_DIM_AND_CHUNK = 10;
    private static final int STAGE_RUN_SETUP = 11;

    private static boolean initialized = false;
    private static boolean finished = false;
    private static final List<PoseSpec> poses = new ArrayList<>();
    private static int poseIdx = 0;
    private static int stage = STAGE_ENTER_POSE;
    private static int stageTicks = 0;
    private static int chunkReadyTicks = 0;
    private static String lastGamemode = "spectator";
    private static String lastWeather = "clear";
    private static boolean hadEffects = false;
    private static boolean weatherChangedThisPose = false;
    private static File outDir = null;
    private static Path expectedPng = null;

    // Deterministic frame-sequence state (matches Horizon FrameTiming::nth)
    private static volatile boolean seqActive = false;
    private static volatile boolean seqGrabbed = false;
    private static volatile int seqFrame = 0;
    private static volatile int seqTargetFrames = 32;
    private static volatile double seqStepMs = 50.0;
    private static volatile PoseSpec seqPose = null;

    // Cached reflection handles for Iris SystemTimeUniforms
    private static boolean irisClockProbed = false;
    private static boolean irisClockAvailable = false;
    private static Object irisTimerObj = null;
    private static Object irisCounterObj = null;
    private static Field fFrameTimeCounter = null;
    private static Field fLastFrameTime = null;
    private static Field fCounterCount = null;
    private static boolean irisClockLogged = false;

    private CaptureState() {}

    public static void onClientTick(Minecraft mc) {
        if (finished) return;
        if (mc.level == null || mc.player == null || mc.getConnection() == null) return;

        if (!initialized) {
            initialized = true;
            if (!init(mc)) {
                finished = true;
                return;
            }
            return;
        }

        if (poseIdx >= poses.size()) {
            finished = true;
            cameraLocked = false;
            seqActive = false;
            sendCmd(mc, "tick unfreeze");
            System.out.println("[RPhotonCap] All " + poses.size() + " poses captured, stopping.");
            mc.stop();
            return;
        }

        PoseSpec p = poses.get(poseIdx);
        ensureHudHidden(mc);

        switch (stage) {
            case STAGE_ENTER_POSE -> enterPoseStage(mc, p);
            case STAGE_WAIT_DIM_AND_CHUNK -> stepWaitDimAndChunk(mc, p);
            case STAGE_RUN_SETUP -> stepRunSetup(mc, p);
            case STAGE_SERVER_SETTLE -> stepServerSettle(mc, p);
            case STAGE_WAIT_CHUNKS_AND_GRAB -> stepWaitChunksAndGrab(mc, p);
            case STAGE_RUN_SEQUENCE -> pinPlayerAndWeather(mc, p);
            case STAGE_WAIT_FILE -> stepWaitFile(mc, p);
            case STAGE_WAIT_CLEANUP -> stepWaitCleanup(mc);
            default -> stage = STAGE_ENTER_POSE;
        }
    }

    public static void onBeforeRenderFrame(Minecraft mc) {
        if (!seqActive || seqGrabbed || seqPose == null) return;
        seqFrame++;
        if (seqPose.clearParticles) {
            clearParticlesQuietly(mc);
        }
        float elapsed = (float) ((seqFrame - 1) * seqStepMs / 1000.0);
        float delta = seqFrame <= 1 ? 0.0f : (float) (seqStepMs / 1000.0);
        applyIrisClock(elapsed, delta, seqFrame);
    }

    public static void onAfterRenderFrame(Minecraft mc) {
        if (!seqActive || seqGrabbed || seqPose == null) return;
        if (seqFrame >= seqTargetFrames) {
            seqGrabbed = true;
            seqActive = false;
            String fname = seqPose.name + ".png";
            expectedPng = outDir.toPath().resolve("screenshots").resolve(fname);
            Screenshot.grab(outDir, fname, mc.gameRenderer.mainRenderTarget(), 1, msg -> {
                System.out.println("[RPhotonCap] Saved " + fname + " (frame " + seqFrame + "): " + msg.getString());
            });
            stageTicks = 0;
            stage = STAGE_WAIT_FILE;
        }
    }

    private static boolean init(Minecraft mc) {
        String posesPath = System.getProperty("rphoton.poses", "");
        String outPath = System.getProperty("rphoton.outdir", "");
        if (posesPath.isEmpty() || outPath.isEmpty()) {
            return false;
        }
        try {
            outDir = new File(outPath);
            if (!outDir.exists() && !outDir.mkdirs()) {
                throw new IllegalStateException("Cannot create output directory: " + outPath);
            }
            loadPoses(Path.of(posesPath));
            ensureHudHidden(mc);
            sendCmd(mc, "gamemode spectator @s");
            sendCmd(mc, "gamerule advance_time false");
            sendCmd(mc, "gamerule advance_weather false");
            sendCmd(mc, "gamerule spawn_mobs false");
            sendCmd(mc, "gamerule block_drops false");
            sendCmd(mc, "gamerule mob_drops false");
            sendCmd(mc, "gamerule entity_drops false");
            sendCmd(mc, "gamerule random_tick_speed 0");
            sendCmd(mc, "gamerule fire_spread_radius_around_player 0");
            sendCmd(mc, "weather clear 999999");
            sendCmd(mc, "tick unfreeze");
            lastGamemode = "spectator";
            lastWeather = "clear";
            hadEffects = false;
            System.out.println("[RPhotonCap] Loaded " + poses.size() + " poses from " + posesPath);
            return true;
        } catch (Exception e) {
            e.printStackTrace();
            mc.stop();
            return false;
        }
    }

    private static void enterPoseStage(Minecraft mc, PoseSpec p) {
        camX = p.x;
        camY = p.y;
        camZ = p.z;
        camYaw = p.yaw;
        camPitch = p.pitch;
        camFov = p.fov;
        cameraLocked = true;
        seqActive = false;
        seqGrabbed = false;

        sendCmd(mc, "tick unfreeze");
        if (!p.gamemode.equals(lastGamemode)) {
            sendCmd(mc, "gamemode " + p.gamemode + " @s");
            lastGamemode = p.gamemode;
        }
        if (hadEffects) {
            sendCmd(mc, "effect clear @s");
            hadEffects = false;
        }
        double yFeet = p.y - mc.player.getEyeHeight();
        sendCmd(
            mc,
            String.format(
                Locale.ROOT,
                "execute in minecraft:%s run tp @s %.6f %.6f %.6f %.4f %.4f",
                p.dimension,
                p.x,
                yFeet,
                p.z,
                p.yaw,
                p.pitch
            )
        );
        stageTicks = 0;
        chunkReadyTicks = 0;
        stage = STAGE_WAIT_DIM_AND_CHUNK;
    }

    private static void stepWaitDimAndChunk(Minecraft mc, PoseSpec p) {
        stageTicks++;
        if (mc.level == null) {
            return;
        }
        String curDim = mc.level.dimension().identifier().getPath();
        boolean dimMatches = p.dimension.equals(curDim);
        if (dimMatches) {
            int cx = ((int) Math.floor(p.x)) >> 4;
            int cz = ((int) Math.floor(p.z)) >> 4;
            if (mc.level.getChunkSource().hasChunk(cx, cz)) {
                chunkReadyTicks++;
            } else {
                chunkReadyTicks = 0;
            }
        } else {
            chunkReadyTicks = 0;
        }
        if ((dimMatches && chunkReadyTicks >= 6) || stageTicks >= 240) {
            stageTicks = 0;
            stage = STAGE_RUN_SETUP;
        }
    }

    private static void stepRunSetup(Minecraft mc, PoseSpec p) {
        if (p.timeTicks != null) {
            sendCmd(mc, "time set " + p.timeTicks);
        }
        weatherChangedThisPose = !p.weather.equals(lastWeather);
        sendCmd(mc, "weather " + p.weather + " 999999");
        lastWeather = p.weather;
        applyWeatherImmediate(mc, p.rain, p.thunder);
        if (!p.effects.isEmpty()) {
            for (String eff : p.effects) {
                sendCmd(mc, "effect give @s " + eff);
            }
            hadEffects = true;
        }
        for (String cmd : p.setup) {
            sendCmd(mc, cmd);
        }
        stageTicks = 0;
        stage = STAGE_SERVER_SETTLE;
        System.out.println(
            "[RPhotonCap] Pose " + p.name
                + " dim=" + p.dimension
                + " time=" + p.timeTicks
                + " weather=" + p.weather
                + " gm=" + p.gamemode
                + " frames=" + p.frames
                + " stepMs=" + p.stepMs
                + " resetSmooth=" + p.resetSmooth
                + " setup=" + p.setup.size()
        );
    }

    private static void stepServerSettle(Minecraft mc, PoseSpec p) {
        stageTicks++;
        pinPlayerAndWeather(mc, p);
        if (stageTicks == 8) {
            applyWeatherImmediate(mc, p.rain, p.thunder);
        }
        if (stageTicks >= p.setupWaitTicks) {
            sendCmd(mc, "kill @e[type=minecraft:item]");
            if (p.clearParticles) {
                clearParticlesQuietly(mc);
            }
            if (p.resetSmooth || weatherChangedThisPose) {
                reloadIrisQuietly();
            }
            if (p.freezeTicks) {
                sendCmd(mc, "tick freeze");
            }
            stageTicks = 0;
            stage = STAGE_WAIT_CHUNKS_AND_GRAB;
        }
    }

    private static void stepWaitChunksAndGrab(Minecraft mc, PoseSpec p) {
        stageTicks++;
        pinPlayerAndWeather(mc, p);
        if (p.clearParticles) {
            clearParticlesQuietly(mc);
        }
        boolean allReady = mc.levelRenderer.hasRenderedAllSections();
        if ((stageTicks >= p.waitTicks && allReady) || stageTicks >= p.waitTicks + 200) {
            if (p.clearParticles) {
                clearParticlesQuietly(mc);
            }
            seqTargetFrames = Math.max(1, p.frames);
            seqStepMs = p.stepMs;
            seqFrame = 0;
            seqGrabbed = false;
            seqPose = p;
            seqActive = true;
            stageTicks = 0;
            stage = STAGE_RUN_SEQUENCE;
        }
    }

    private static void stepWaitFile(Minecraft mc, PoseSpec p) {
        stageTicks++;
        pinPlayerAndWeather(mc, p);
        if ((expectedPng != null && Files.isRegularFile(expectedPng)) || stageTicks > 80) {
            if (!p.cleanup.isEmpty()) {
                sendCmd(mc, "tick unfreeze");
                for (String cmd : p.cleanup) {
                    sendCmd(mc, cmd);
                }
                sendCmd(mc, "kill @e[type=minecraft:item]");
                if (p.clearParticles) {
                    clearParticlesQuietly(mc);
                }
                stageTicks = 0;
                stage = STAGE_WAIT_CLEANUP;
            } else {
                poseIdx++;
                stage = STAGE_ENTER_POSE;
                stageTicks = 0;
            }
        }
    }

    private static void stepWaitCleanup(Minecraft mc) {
        stageTicks++;
        if (stageTicks == 2) {
            sendCmd(mc, "kill @e[type=minecraft:item]");
            clearParticlesQuietly(mc);
        }
        if (stageTicks >= 4) {
            poseIdx++;
            stage = STAGE_ENTER_POSE;
            stageTicks = 0;
        }
    }

    private static void clearParticlesQuietly(Minecraft mc) {
        if (mc.particleEngine != null) {
            mc.particleEngine.clearParticles();
        }
    }

    private static void initIrisClockReflection() {
        if (irisClockProbed) return;
        irisClockProbed = true;
        try {
            Class<?> sysCls = Class.forName("net.irisshaders.iris.uniforms.SystemTimeUniforms");
            irisTimerObj = sysCls.getField("TIMER").get(null);
            irisCounterObj = sysCls.getField("COUNTER").get(null);
            fFrameTimeCounter = irisTimerObj.getClass().getDeclaredField("frameTimeCounter");
            fFrameTimeCounter.setAccessible(true);
            fLastFrameTime = irisTimerObj.getClass().getDeclaredField("lastFrameTime");
            fLastFrameTime.setAccessible(true);
            fCounterCount = irisCounterObj.getClass().getDeclaredField("count");
            fCounterCount.setAccessible(true);
            irisClockAvailable = true;
            System.out.println("[RPhotonCap] Iris deterministic clock hook ready.");
        } catch (Throwable t) {
            irisClockAvailable = false;
            System.out.println("[RPhotonCap] Iris clock hook unavailable: " + t.getMessage());
        }
    }

    private static void applyIrisClock(float elapsed, float delta, int counter) {
        initIrisClockReflection();
        if (!irisClockAvailable) return;
        try {
            fFrameTimeCounter.setFloat(irisTimerObj, elapsed % 3600.0f);
            fLastFrameTime.setFloat(irisTimerObj, delta);
            fCounterCount.setInt(irisCounterObj, counter % 720720);
            if (!irisClockLogged) {
                irisClockLogged = true;
                System.out.println(
                    "[RPhotonCap] Applied deterministic Iris clock: t=" + elapsed + " dt=" + delta + " frame=" + counter
                );
            }
        } catch (Throwable t) {
            irisClockAvailable = false;
            System.out.println("[RPhotonCap] Iris clock override failed: " + t.getMessage());
        }
    }

    private static void reloadIrisQuietly() {
        try {
            Class<?> irisCls = Class.forName("net.irisshaders.iris.Iris");
            Method reload = irisCls.getMethod("reload");
            reload.invoke(null);
            System.out.println("[RPhotonCap] Reloaded Iris pipeline to reset smoothed uniforms.");
        } catch (Throwable t) {
            System.out.println("[RPhotonCap] Iris reload skipped: " + t.getMessage());
        }
    }

    private static void pinPlayerAndWeather(Minecraft mc, PoseSpec p) {
        if (mc.player != null) {
            double yFeet = p.y - mc.player.getEyeHeight();
            mc.player.setPos(p.x, yFeet, p.z);
            mc.player.setYRot(p.yaw);
            mc.player.setXRot(p.pitch);
            mc.player.yRotO = p.yaw;
            mc.player.xRotO = p.pitch;
        }
        if (mc.level != null) {
            mc.level.setRainLevel(p.rain);
            mc.level.setThunderLevel(p.thunder);
        }
    }

    private static void applyWeatherImmediate(Minecraft mc, float rain, float thunder) {
        if (mc.level != null) {
            mc.level.setRainLevel(rain);
            mc.level.setThunderLevel(thunder);
        }
        var srv = mc.getSingleplayerServer();
        if (srv != null) {
            srv.execute(() -> {
                for (ServerLevel sl : srv.getAllLevels()) {
                    sl.setRainLevel(rain);
                    sl.setThunderLevel(thunder);
                }
            });
        }
    }

    private static void ensureHudHidden(Minecraft mc) {
        if (!mc.gui.hud.isHidden()) {
            mc.gui.hud.toggle();
        }
    }

    private static void sendCmd(Minecraft mc, String raw) {
        if (mc.getConnection() == null || raw == null) return;
        String c = raw.trim();
        if (c.startsWith("/")) {
            c = c.substring(1).trim();
        }
        if (!c.isEmpty()) {
            mc.getConnection().sendCommand(c);
        }
    }

    private static void loadPoses(Path jsonPath) throws Exception {
        poses.clear();
        String text = Files.readString(jsonPath, StandardCharsets.UTF_8);
        JsonElement root = JsonParser.parseString(text);
        JsonArray arr = root.isJsonArray()
            ? root.getAsJsonArray()
            : root.getAsJsonObject().getAsJsonArray("poses");
        for (JsonElement el : arr) {
            JsonObject o = el.getAsJsonObject();
            String name = o.get("name").getAsString();
            String dim = optString(o, "dimension", "overworld");
            if (dim.startsWith("minecraft:")) {
                dim = dim.substring("minecraft:".length());
            }
            JsonArray pos = o.getAsJsonArray("pos");
            JsonArray rot = o.getAsJsonArray("rot");
            double x = pos.get(0).getAsDouble();
            double y = pos.get(1).getAsDouble();
            double z = pos.get(2).getAsDouble();
            float yaw = rot.get(0).getAsFloat();
            float pitch = rot.get(1).getAsFloat();
            float fov = optFloat(o, "fov", 0.0f);
            Integer timeTicks = o.has("time_ticks") && !o.get("time_ticks").isJsonNull()
                ? o.get("time_ticks").getAsInt()
                : null;
            String weather = optString(o, "weather", "clear").toLowerCase(Locale.ROOT);
            float defaultRain = ("rain".equals(weather) || "thunder".equals(weather)) ? 1.0f : 0.0f;
            float defaultThunder = "thunder".equals(weather) ? 1.0f : 0.0f;
            float rain = optFloat(o, "rain", defaultRain);
            float thunder = optFloat(o, "thunder", defaultThunder);
            String gamemode = optString(o, "gamemode", "spectator").toLowerCase(Locale.ROOT);
            List<String> effects = optStringList(o, "effects");
            List<String> setup = optStringList(o, "setup");
            List<String> cleanup = optStringList(o, "cleanup");
            int waitTicks = optInt(o, "wait_ticks", 80);
            int setupWaitTicks = optInt(o, "setup_wait_ticks", 14);
            int frames = optInt(o, "frames", 32);
            double stepMs = optDouble(o, "step_ms", 50.0);
            boolean freezeTicks = optBool(o, "freeze_ticks", true);
            boolean resetSmooth = optBool(o, "reset_smooth", false);
            boolean clearParticles = optBool(o, "clear_particles", true);
            poses.add(new PoseSpec(
                name, dim, x, y, z, yaw, pitch, fov,
                timeTicks, weather, rain, thunder, gamemode,
                effects, setup, cleanup, waitTicks, setupWaitTicks,
                frames, stepMs, freezeTicks, resetSmooth, clearParticles
            ));
        }
    }

    private static String optString(JsonObject o, String key, String def) {
        return o.has(key) && !o.get(key).isJsonNull() ? o.get(key).getAsString() : def;
    }

    private static float optFloat(JsonObject o, String key, float def) {
        return o.has(key) && !o.get(key).isJsonNull() ? o.get(key).getAsFloat() : def;
    }

    private static double optDouble(JsonObject o, String key, double def) {
        return o.has(key) && !o.get(key).isJsonNull() ? o.get(key).getAsDouble() : def;
    }

    private static int optInt(JsonObject o, String key, int def) {
        return o.has(key) && !o.get(key).isJsonNull() ? o.get(key).getAsInt() : def;
    }

    private static boolean optBool(JsonObject o, String key, boolean def) {
        return o.has(key) && !o.get(key).isJsonNull() ? o.get(key).getAsBoolean() : def;
    }

    private static List<String> optStringList(JsonObject o, String key) {
        List<String> out = new ArrayList<>();
        if (o.has(key) && o.get(key).isJsonArray()) {
            for (JsonElement el : o.getAsJsonArray(key)) {
                out.add(el.getAsString());
            }
        }
        return out;
    }
}
