// RPhoton [tonemap] stage: display output contract for Horizon Shader API 0.2.
// Photon's exposure, bloom, color grading, 10-operator tonemapping, motion blur,
// FXAA, and CAS have already run in [[post]] passes p6..p22 (in exact Photon order),
// delivering linear BT.709 [0, 1] into this stage.
// Horizon clamps to [0, frame.headroom] and lifts shadows onto frame.black_level.

fn tonemap(input: TonemapInput) -> vec3<f32> {
    let c = max0_3(input.color);
    if (frame.hdr == 0u) {
        return clamp01_3(c);
    }
    return clamp(c, vec3<f32>(0.0), vec3<f32>(frame.headroom));
}
