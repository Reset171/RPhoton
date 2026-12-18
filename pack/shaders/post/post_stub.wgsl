// RPhoton [[post]] composite pass (Step 6):
// - Debug inspectors (Scattering LUT, Sky Map, AO, Surface Normal, Weather, Clouds, Cloud Shadows)
// - Sky pixels: Overworld current-frame clouds + common fog + Purkinje shift; Nether/End sky
// - Terrain & entity pixels: SSR & sky_map reflections (scaled by border & common fog),
//   Overworld clouds & rainbows in front of terrain, Purkinje shift
// - Exposure & vignette

// Quintic smooth bilinear upsampler (1:1 with Photon c1_blend_layers.fsh:194-205)
fn smooth_filter_tex(tex: texture_2d<f32>, samp: sampler, coord_in: vec2<f32>) -> vec4<f32> {
    let res = vec2<f32>(textureDimensions(tex, 0));
    let coord = coord_in * res + vec2<f32>(0.5);
    let i = floor(coord);
    var f = coord - i;
    f = f * f * f * (f * (f * 6.0 - vec2<f32>(15.0)) + vec2<f32>(10.0));
    let uv_s = (i + f - vec2<f32>(0.5)) / res;
    return textureSampleLevel(tex, samp, uv_s, 0.0);
}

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
    if (pixel_age < 6.0) {
        let px = vec2<f32>(1.0) / vec2<f32>(textureDimensions(clouds_history, 0));
        let spread = 1.5 * dampen(max0(1.0 - 0.1 * pixel_age));
        let s0 = textureSampleLevel(clouds_history, linear_sampler, uv + vec2<f32>( spread,  spread) * px, 0.0);
        let s1 = textureSampleLevel(clouds_history, linear_sampler, uv + vec2<f32>(-spread,  spread) * px, 0.0);
        let s2 = textureSampleLevel(clouds_history, linear_sampler, uv + vec2<f32>( spread, -spread) * px, 0.0);
        let s3 = textureSampleLevel(clouds_history, linear_sampler, uv + vec2<f32>(-spread, -spread) * px, 0.0);
        res = (s0 + s1 + s2 + s3) * 0.25;
    }

    let blind_fade = clamp01(1.0 - frame.blindness - frame.darkness);
    return vec4<f32>(max0_3(res.rgb) * blind_fade, clamp01(res.a));
}

fn post(input: PostInput) -> vec4<f32> {
    if (debug_view == DEBUG_SCATTERING_LUT) {
        let sx = clamp(u32(input.uv.x * 32.0), 0u, 31u);
        let sy = clamp(u32(input.uv.y * 64.0), 0u, 63u);
        let val = scattering_buf[scattering_lut_index(sx, sy, 16u)].rgb;
        return vec4<f32>(max0_3(working_to_rec709(val)), 1.0);
    }
    if (debug_view == DEBUG_SKY_MAP) {
        let val = textureSampleLevel(sky_map, linear_sampler, input.uv, 0.0).rgb;
        return vec4<f32>(max0_3(working_to_rec709(val)), 1.0);
    }
    if (debug_view == DEBUG_AO) {
        let ao_val = textureSampleLevel(ao_history, linear_sampler, input.uv, 0.0).x;
        return vec4<f32>(vec3<f32>(clamp01(ao_val)), 1.0);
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
    if (debug_view == DEBUG_VL_FOG) {
        let vs = smooth_filter_tex(vl_scat, linear_sampler, input.uv).rgb;
        let vt = smooth_filter_tex(vl_trans, linear_sampler, input.uv).rgb;
        let vis = max0_3(working_to_rec709(vs * 4.0 + (vec3<f32>(1.0) - vt) * 0.25));
        return vec4<f32>(vis, 1.0);
    }

    let biome_cave = frame_state_buf[FS_BIOME_W1].z;
    let nether_amb = frame_state_buf[FS_LIGHT_AMBIENT].rgb;
    let light_col = frame_state_buf[FS_LIGHT_DIRECT].rgb;
    var ambient_col = nether_amb;
    if (frame.dimension == 0) {
        ambient_col = select(
            textureLoad(sky_map, vec2<i32>(191, 1), 0).rgb,
            sky_sh_buf[9].rgb,
            sh_skylight
        );
    }

    var color_working = rec709_to_working(max0_3(input.color.rgb));
    var front_world_pos = frame.camera_position + horizon_view_direction(input.uv) * frame.render_distance;
    var front_view_dist = frame.render_distance;
    var front_world_dir = horizon_view_direction(input.uv);
    let is_sky_pixel = input.depth <= 0.0;

    if (is_sky_pixel) {
        // Sky pixels
        if (frame.dimension == -1) {
            color_working = render_nether_sky();
        } else if (frame.dimension == 1) {
            let ray_dir = horizon_view_direction(input.uv);
            color_working = render_end_sky(ray_dir, true);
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
            color_working = render_overworld_sky_composed(
                ray_dir,
                atmosphere,
                clouds_and_aurora,
                app_dist,
                true,
                true
            );
        }

        let cf_sky = eval_common_fog(
            frame.render_distance,
            true,
            frame.eye_in,
            frame.blindness,
            frame.darkness,
            biome_cave,
            frame.dimension,
            nether_amb
        );
        color_working = mix(cf_sky.rgb, color_working, cf_sky.a);
        color_working = purkinje_shift(
            color_working,
            vec2<f32>(0.0, 1.0),
            frame.sun_direction.y,
            frame.eye_light_smooth.y,
            frame.dimension == 0
        );
    } else {
        // Terrain & entity pixels
        let view_pos = screen_to_view_pos_mat(
            frame.projection_inverse,
            input.uv,
            input.depth,
            frame.jitter,
            false
        );
        let scene_pos = (frame.view_inverse * vec4<f32>(view_pos, 1.0)).xyz;
        let world_dir = normalize_safe3(scene_pos);
        let view_dist = length(view_pos);
        front_world_pos = scene_pos + frame.camera_position;
        front_view_dist = view_dist;
        front_world_dir = world_dir;

        let surf = surface_at(vec2<i32>(input.pixel));
        var light_levels = vec2<f32>(0.0, 1.0);
        if (!surf.present) {
            let bg_surf = bitcast<vec4<f32>>(textureLoad(scene_surface, vec2<i32>(input.pixel), 0));
            if (bg_surf.w > 0.0) {
                light_levels = unpack_surface_data(bg_surf.w).light_levels;
            }
        }

        if (surf.present) {
            let surf_meta = unpack_surface_data(surf.data);
            light_levels = surf_meta.light_levels;
            let roughness = sqr(1.0 - clamp01(surf.smoothness));

            if (surf_meta.ssr_multiplier > EPS && reflections && (opt_environment_reflections() || sky_reflections)) {
                let ssr_col = get_specular_reflections_post(
                    input.pixel,
                    vec3<f32>(input.uv, input.depth),
                    view_pos,
                    surf.normal,
                    world_dir,
                    roughness,
                    surf_meta.f0,
                    surf_meta.is_metal,
                    surf_meta.ssr_multiplier,
                    surf_meta.light_levels.y,
                    false
                );
                // Scale added SSR by border_fog * common_fog_alpha (exact algebraic parity with Photon d4 order)
                let bf = select(
                    1.0,
                    border_fog_factor(scene_pos, world_dir, frame.render_distance, frame.dimension == -1),
                    border_fog
                );
                let cf_a = eval_common_fog_alpha(
                    view_dist,
                    false,
                    frame.eye_in,
                    frame.blindness,
                    frame.darkness,
                    biome_cave,
                    frame.dimension
                );
                color_working += ssr_col * (bf * cf_a);
            }
        }

        // Overworld clouds & rainbows in front of distant terrain
        if (frame.dimension == 0) {
            var app_dist = 1e6;
            let clouds_and_aurora = read_clouds_and_aurora_post(input.uv, &app_dist);
            if (!blocky_clouds && sqr(app_dist) < length_squared3(view_pos)) {
                color_working = color_working * clouds_and_aurora.w + clouds_and_aurora.xyz;
            }
            if (rainbows_on) {
                let rb_amt = frame_state_buf[FS_LIGHT_AMBIENT].w;
                let rb_dist = min(
                    view_dist,
                    mix(app_dist, 1e6, linear_step(1.0, 0.95, clouds_and_aurora.w))
                );
                color_working = draw_rainbows(
                    color_working,
                    world_dir,
                    rb_dist,
                    frame.sun_direction,
                    frame_state_buf[FS_LIGHT_SUN].rgb,
                    rb_amt
                );
            }
        }

        color_working = purkinje_shift(
            color_working,
            light_levels,
            frame.sun_direction.y,
            frame.eye_light_smooth.y,
            frame.dimension == 0
        );
    }

    // Apply volumetric fog (or exact analytic fallback when VL is disabled)
    // 1:1 with Photon program/c1_blend_layers.fsh:439-500
    if (opt_vl_fog()) {
        let fog_trans = clamp01_3(smooth_filter_tex(vl_trans, linear_sampler, input.uv).rgb);
        let fog_scat = max0_3(smooth_filter_tex(vl_scat, linear_sampler, input.uv).rgb);
        color_working = color_working * fog_trans + fog_scat;
    } else if (frame.eye_in == 1u) {
        let LoV = dot(front_world_dir, frame.light_direction);
        let wf = water_fog_simple(
            light_col,
            ambient_col,
            water_base_absorption_coeff(),
            vec2<f32>(0.0, frame.eye_light_smooth.y),
            front_view_dist,
            LoV,
            15.0 * frame.eye_light_smooth.y,
            blocklight_i
        );
        color_working = color_working * wf.transmittance + wf.scattering;
    } else if (frame.dimension == 0) {
        let fog_params = unpack_fog_parameters(
            frame_state_buf[FS_FOG_RAYLEIGH],
            frame_state_buf[FS_FOG_MIE_SCAT],
            frame_state_buf[FS_FOG_MIE_EXT]
        );
        let af = air_fog_analytic(
            frame.camera_position,
            front_world_pos,
            is_sky_pixel,
            frame.eye_light_smooth.y,
            frame.eye_light_smooth.y,
            1.0,
            frame.render_distance,
            fog_params,
            frame.light_direction,
            frame.sun_direction.y,
            light_col,
            ambient_col,
            frame.rain,
            frame.blindness,
            frame.darkness_factor,
            sea_level,
            overworld_fog_intensity
        );
        color_working = color_working * af.transmittance + af.scattering;
    }

    var scene_lin709 = max0_3(working_to_rec709(color_working));

    let exposure = exp2(-manual_exposure_value);
    scene_lin709 *= exposure;

    if (vignette_on) {
        scene_lin709 *= compute_vignette(input.uv, biome_cave);
    }

    return vec4<f32>(max0_3(scene_lin709), 1.0);
}
