// RPhoton [[post]] pass 4b (fragment, output = "refl_m2", scale = 0.25):
// Quarter-res CoD AW 13-tap 6x6 prefilter of scene_color (BT.709 linear),
// matching Photon colortex5MipmapEnabled (~mip 2) for rough SSR.

fn post(input: PostInput) -> vec4<f32> {
    let need_env_refl = opt_environment_reflections()
        || (frame.has_ray_tracing == 1u && opt_rt_reflections_mode() != RT_REFL_OFF);
    if (!need_env_refl || !ssr_roughness_support || !specular_mapping || debug_view != 0u) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let dims = vec2<f32>(textureDimensions(scene_color, 0));
    let src_px = vec2<f32>(1.0) / max(dims, vec2<f32>(1.0));
    // Scale = 0.25 downsample needs 2x texel stride so the 13-tap box covers full 4x4 quads without gaps.
    let c = bloom_cod_downsample_full(scene_color, linear_sampler, input.uv, src_px * 2.0);
    return vec4<f32>(c, 1.0);
}
