// RPhoton [[post]] pass (Step 5: Overworld sky + current-frame clouds composite,
// Nether/End sky composite, Photon exposure & vignette, and debug_view inspectors).

fn compute_vignette(uv: vec2<f32>, biome_cave: f32) -> f32 {
    const VIGNETTE_SIZE: f32 = 16.0;
    let vig_i = 0.08 * vignette_intensity;
    let darkness_pulse = 1.0 - dampen(abs(cos(2.0 * frame.time)));
    let v = max0(VIGNETTE_SIZE * (uv.x * uv.y - uv.x) * (uv.x * uv.y - uv.y));
    let exponent = vig_i + 0.1 * biome_cave + 0.3 * frame.blindness
                 + 0.2 * darkness_pulse * frame.darkness;
    return pow(v, exponent);
}

fn read_clouds_and_aurora_post(uv: vec2<f32>, apparent_dist: ptr<function, f32>) -> vec4<f32> {
    let cdata = textureSampleLevel(clouds_data, linear_sampler, uv, 0.0);
    let pixel_age = cdata.y;
    let gathered_d = textureGather(0, clouds_data, nearest_sampler, uv);
    *apparent_dist = min(min(gathered_d.x, gathered_d.y), min(gathered_d.z, gathered_d.w));

    var res = textureSampleLevel(clouds_history, linear_sampler, uv, 0.0);
    // Soften newly disoccluded pixels (emulates mip-level softening in Photon sampling.glsl:10)
    if (pixel_age < 6.0) {
        let px = vec2<f32>(1.0) / vec2<f32>(textureDimensions(clouds_history, 0));
        let spread = 1.5 * dampen(max0(1.0 - 0.1 * pixel_age));
        let s0 = textureSampleLevel(clouds_history, linear_sampler, uv + vec2<f32>( spread,  spread) * px, 0.0);
        let s1 = textureSampleLevel(clouds_history, linear_sampler, uv + vec2<f32>(-spread,  spread) * px, 0.0);
        let s2 = textureSampleLevel(clouds_history, linear_sampler, uv + vec2<f32>( spread, -spread) * px, 0.0);
        let s3 = textureSampleLevel(clouds_history, linear_sampler, uv + vec2<f32>(-spread, -spread) * px, 0.0);
        res = (s0 + s1 + s2 + s3) * 0.25;
    }

    let blind_fade = clamp01(1.0 - frame.blindness - frame.darkness_factor);
    return vec4<f32>(max0_3(res.rgb) * blind_fade, clamp01(res.a));
}

fn post(input: PostInput) -> vec4<f32> {
    if (debug_view == DEBUG_SCATTERING_LUT) {
        let sx = clamp(u32(input.uv.x * 32.0), 0u, 31u);
        let sy = clamp(u32(input.uv.y * 64.0), 0u, 63u);
        let sz = 16u;
        let val = scattering_buf[scattering_lut_index(sx, sy, sz)].rgb;
        return vec4<f32>(max0_3(working_to_rec709(val)), 1.0);
    }
    if (debug_view == DEBUG_SKY_MAP) {
        let val = textureSampleLevel(sky_map, linear_sampler, input.uv, 0.0).rgb;
        return vec4<f32>(max0_3(working_to_rec709(val)), 1.0);
    }
    if (debug_view == DEBUG_SURFACE_NORMAL) {
        let surf = surface_at(vec2<i32>(input.pixel));
        if (surf.present) {
            return vec4<f32>(surf.normal * 0.5 + vec3<f32>(0.5), 1.0);
        }
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    if (debug_view == DEBUG_WEATHER) {
        let w = frame_state_buf[FS_WEATHER_STATE];
        return vec4<f32>(clamp01_3(w.xyz), 1.0);
    }
    if (debug_view == DEBUG_CLOUDS) {
        let ch = textureSampleLevel(clouds_history, linear_sampler, input.uv, 0.0);
        return vec4<f32>(max0_3(working_to_rec709(ch.rgb)), 1.0);
    }
    if (debug_view == DEBUG_CLOUD_SHADOWS) {
        let cs = textureSampleLevel(cloud_shadow_map, linear_sampler, input.uv, 0.0).rgb;
        return vec4<f32>(clamp01_3(cs), 1.0);
    }

    var scene_lin709 = max0_3(input.color.rgb);

    // Unobstructed sky pixels: composite current-frame clouds (Overworld) or Nether/End sky
    if (input.depth == 0.0) {
        if (frame.dimension == -1) {
            scene_lin709 = max0_3(working_to_rec709(render_nether_sky()));
        } else if (frame.dimension == 1) {
            let ray_dir = horizon_view_direction(input.uv);
            scene_lin709 = max0_3(working_to_rec709(render_end_sky(ray_dir, true)));
        } else {
            let ray_dir = horizon_view_direction(input.uv);
            let sun_col = frame_state_buf[FS_LIGHT_SUN].rgb;
            let moon_col = frame_state_buf[FS_LIGHT_MOON].rgb;
            let time_misc = frame_state_buf[FS_TIME_MISC];
            let atmosphere = atmosphere_scattering_sun_moon(
                ray_dir,
                sun_col,
                frame.sun_direction,
                moon_col,
                frame.moon_direction,
                time_misc.w,
                frame.rain,
                frame.moon_phase
            );
            var app_dist = 1e6;
            let clouds_and_aurora = read_clouds_and_aurora_post(input.uv, &app_dist);
            let sky_working = render_overworld_sky_composed(
                ray_dir,
                atmosphere,
                clouds_and_aurora,
                app_dist,
                true,
                true
            );
            scene_lin709 = max0_3(working_to_rec709(sky_working));
        }
    }

    // Exposure & vignette (1:1 with Photon c4_taa_exposure & c19_color_grading)
    let exposure = exp2(-manual_exposure_value);
    scene_lin709 *= exposure;

    if (vignette_on) {
        let biome_cave = frame_state_buf[FS_BIOME_W1].z;
        scene_lin709 *= compute_vignette(input.uv, biome_cave);
    }

    return vec4<f32>(max0_3(scene_lin709), 1.0);
}
