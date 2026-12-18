// RPhoton [[post]] pass 19 (fragment -> previous):
// Bloom + Bloomy Fog + Exposure + Vignette + Color Grading + 10-Operator Tonemap.
// Ported 1:1 from Photon Shaders program/c19_color_grading.{vsh,fsh}.

fn post(input: PostInput) -> vec4<f32> {
    if (debug_view != 0u) {
        return input.color;
    }

    let dims = vec2<i32>(textureDimensions(taa_history, 0));
    let texel = clamp(vec2<i32>(floor(input.pixel)), vec2<i32>(0), dims - vec2<i32>(1));

    var scene_color = max0_3(textureLoad(taa_history, texel, 0).rgb);

    let exp_raw = frame_state_buf[FS_EXPOSURE].x;
    let exposure = select(exp2(-manual_exposure_value), exp_raw, exp_raw > 0.0 && exp_raw < 1e4);

    if (bloom_on) {
        let t0 = bloom_sample_t0_smooth(bloom_0, linear_sampler, input.uv);
        let t1 = bloom_sample_tile_clamped(bloom_a, linear_sampler, BT1_ORIG, BT1_SIZE, input.uv);
        let bloom = mix(t0, t1, BLOOM_UPSAMPLE_WEIGHT);

        let b_intensity = 0.12 * bloom_intensity;
        scene_color = mix(scene_color, bloom, b_intensity);

        if (bloomy_fog) {
            let fog_trans = clamp01(textureSampleLevel(vl_trans, linear_sampler, input.uv, 0.0).a);
            scene_color = mix(bloom, scene_color, pow(fog_trans, BLOOMY_FOG_INTENSITY));
        }
    }

    scene_color *= exposure;

    if (vignette_on) {
        let biome_cave = frame_state_buf[FS_BIOME_W1].z;
        scene_color *= compute_vignette(
            input.uv,
            frame.time,
            biome_cave,
            frame.blindness,
            frame.darkness_factor
        );
    }

    scene_color = grade_input(scene_color);
    scene_color = apply_tonemap(scene_color, tonemap_mode);
    scene_color = clamp01_3(working_to_rec709(scene_color));
    scene_color = grade_output(scene_color);

    let safe_out = select(vec3<f32>(0.0), clamp01_3(scene_color), all(scene_color >= vec3<f32>(0.0)));
    return vec4<f32>(safe_out, 1.0);
}
