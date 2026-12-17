// RPhoton [tonemap] stage (Step 3 scaffold; full Photon color grading, CAS, vignette & HDR in Step 8).

fn tonemap(input: TonemapInput) -> vec3<f32> {
    let c = max0_3(input.color);
    return clamp(c, vec3<f32>(0.0), vec3<f32>(frame.headroom));
}
