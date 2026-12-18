// RPhoton [sky] stage: full Overworld sky WITH clouds (for opaque_color behind stained glass & water)
// in linear Rec. 2020 -> linear BT.709.
// Unobstructed Overworld sky pixels (depth == 0.0) are refined with current-frame clouds in [[post]];
// translucent terrain (stained glass, water) blends directly over this [sky] output.

fn sky(input: SkyInput) -> vec4<f32> {
    let ray_dir = normalize(input.direction);
    var col_working = vec3<f32>(0.0);

    if (frame.dimension == -1) {
        col_working = render_nether_sky();
    } else if (frame.dimension == 1) {
        col_working = render_end_sky(ray_dir, true);
    } else {
        // Reproject sky ray into previous frame's full-res clouds_history for sharp clouds behind glass/water
        let clip = frame.previous_view_projection * vec4<f32>(ray_dir, 0.0);
        let valid_hist_frame = (clip.w > 1e-5) && (frame.delta_time > 0.0)
            && ((frame.reset_reasons & (REASON_LOAD | REASON_RESET | REASON_WORLD | REASON_TELEPORT | REASON_SIZE)) == 0u);
        var use_hist = false;
        var prev_uv = vec2<f32>(-1.0);
        if (valid_hist_frame) {
            let ndc = clip.xy / clip.w;
            prev_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            if (prev_uv.x >= 0.0 && prev_uv.x <= 1.0 && prev_uv.y >= 0.0 && prev_uv.y <= 1.0) {
                let pdata = textureSampleLevel(clouds_data_previous, galaxy_top_sampler, prev_uv, 0.0);
                use_hist = pdata.y > 0.5;
            }
        }

        if (use_hist) {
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
            var clouds_and_aurora = textureSampleLevel(clouds_history_previous, galaxy_top_sampler, prev_uv, 0.0);
            clouds_and_aurora = vec4<f32>(
                clouds_and_aurora.rgb * clamp01(1.0 - frame.blindness - frame.darkness_factor),
                clamp01(clouds_and_aurora.a)
            );
            let app_dist = textureSampleLevel(clouds_data_previous, galaxy_top_sampler, prev_uv, 0.0).x;
            col_working = render_overworld_sky_composed(
                ray_dir,
                atmosphere,
                clouds_and_aurora,
                app_dist,
                true,
                true
            );
        } else {
            // Frame 0 / disocclusion fallback: sample this frame's sky_map (which already contains clouds)
            let sm_uv = project_sky(ray_dir) * vec2<f32>(191.0 / 192.0, 1.0);
            var sky_col = textureSampleLevel(sky_map, galaxy_top_sampler, sm_uv, 0.0).rgb;
            let biome_cave = frame_state_buf[FS_BIOME_W1].z;
            let underground_fade = biome_cave * smoothstep(-0.1, 0.1, 0.4 - ray_dir.y);
            sky_col = mix(sky_col, vec3<f32>(0.0), underground_fade);
            col_working = purkinje_shift(sky_col, vec2<f32>(0.0, 1.0), frame.sun_direction.y, frame.eye_light_smooth.y, true);
        }
    }

    return vec4<f32>(max0_3(working_to_rec709(col_working)), 1.0);
}
