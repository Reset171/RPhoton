package rphotoncap.mixin;

import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.GameRenderer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import rphotoncap.CaptureState;

/**
 * Synchronizes Iris shader clocks with Horizon's deterministic FrameTiming::nth sequence
 * (runs at priority 2000 so overrides happen after Iris's own HEAD hooks).
 */
@Mixin(value = GameRenderer.class, priority = 2000)
public class DeterministicFrameMixin {
    @Inject(method = "render", at = @At("HEAD"))
    private void rphoton_beforeRender(CallbackInfo ci) {
        CaptureState.onBeforeRenderFrame(Minecraft.getInstance());
    }

    @Inject(method = "render", at = @At("TAIL"))
    private void rphoton_afterRender(CallbackInfo ci) {
        CaptureState.onAfterRenderFrame(Minecraft.getInstance());
    }
}
