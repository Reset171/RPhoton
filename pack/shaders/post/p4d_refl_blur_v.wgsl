// RPhoton [[post]] pass 4d (fragment, output = "refl_m4", scale = 0.25):
// Gapless 11-tap vertical bilinear Gaussian completing mip-5 prefiltering.

var<private> REFL_V_GAUSS_W: array<f32, 6> = array<f32, 6>(
    0.100590, 0.186265, 0.136940, 0.078709, 0.035368, 0.012423
);
var<private> REFL_V_GAUSS_OFF: array<f32, 5> = array<f32, 5>(
    1.47657, 3.44552, 5.41491, 7.38490, 9.35578
);

fn post(input: PostInput) -> vec4<f32> {
    let need_env_refl = opt_environment_reflections()
        || (frame.has_ray_tracing == 1u && opt_rt_reflections_mode() != RT_REFL_OFF);
    if (!need_env_refl || !ssr_roughness_support || !specular_mapping || debug_view != 0u) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let dims = vec2<f32>(textureDimensions(refl_tmp, 0));
    let px = vec2<f32>(1.0) / max(dims, vec2<f32>(1.0));
    let pad = 0.5 * px;

    var acc = max0_3(textureSampleLevel(refl_tmp, linear_sampler, clamp(input.uv, pad, vec2<f32>(1.0) - pad), 0.0).rgb) * REFL_V_GAUSS_W[0];
    for (var i: i32 = 0; i < 5; i = i + 1) {
        let off = vec2<f32>(0.0, REFL_V_GAUSS_OFF[i] * px.y);
        let u0 = clamp(input.uv + off, pad, vec2<f32>(1.0) - pad);
        let u1 = clamp(input.uv - off, pad, vec2<f32>(1.0) - pad);
        let w = REFL_V_GAUSS_W[i + 1];
        acc += (max0_3(textureSampleLevel(refl_tmp, linear_sampler, u0, 0.0).rgb)
              + max0_3(textureSampleLevel(refl_tmp, linear_sampler, u1, 0.0).rgb)) * w;
    }
    return vec4<f32>(acc, 1.0);
}
