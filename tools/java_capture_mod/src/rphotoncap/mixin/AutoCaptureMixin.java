package rphotoncap.mixin;

import net.minecraft.client.Minecraft;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import rphotoncap.CaptureState;

@Mixin(Minecraft.class)
public class AutoCaptureMixin {
    @Inject(method = "tick", at = @At("TAIL"))
    private void rphoton_onClientTick(CallbackInfo ci) {
        CaptureState.onClientTick((Minecraft) (Object) this);
    }
}
