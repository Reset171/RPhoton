package rphotoncap.mixin;

import com.mojang.blaze3d.platform.Window;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.ModifyArg;

@Mixin(Window.class)
public class HiddenWindowMixin {
    private static final long SDL_WINDOW_HIDDEN = 8L;

    @ModifyArg(
        method = "createWindow",
        at = @At(
            value = "INVOKE",
            target = "Lcom/mojang/renderpearl/api/device/GpuBackend;createWindow(Ljava/lang/String;IIJ)J"
        ),
        index = 3
    )
    private long rphoton_hideWindow(long flags) {
        if (Boolean.parseBoolean(System.getProperty("rphoton.hidden", "true"))) {
            return flags | SDL_WINDOW_HIDDEN;
        }
        return flags;
    }
}
