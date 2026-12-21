package rphotoncap.mixin;

import net.minecraft.client.Camera;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;
import rphotoncap.CaptureState;

@Mixin(Camera.class)
public abstract class CameraLockMixin {
    @Shadow
    protected abstract void setPosition(double x, double y, double z);

    @Shadow
    protected abstract void setRotation(float yRot, float xRot);

    @Inject(
        method = "update",
        at = @At(
            value = "INVOKE",
            target = "Lnet/minecraft/client/Camera;alignWithEntity(F)V",
            shift = At.Shift.AFTER
        )
    )
    private void rphoton_lockCameraPose(CallbackInfo ci) {
        if (CaptureState.cameraLocked) {
            setPosition(CaptureState.camX, CaptureState.camY, CaptureState.camZ);
            setRotation(CaptureState.camYaw, CaptureState.camPitch);
        }
    }

    @Inject(method = "calculateFov", at = @At("RETURN"), cancellable = true)
    private void rphoton_lockFov(CallbackInfoReturnable<Float> cir) {
        if (CaptureState.cameraLocked && CaptureState.camFov > 0.0f) {
            cir.setReturnValue(CaptureState.camFov);
        }
    }
}
