// RPhoton before_world pass 0:
// 1. Unpacks scattering_f16 (64x64x32 RGBA8) into scattering_buf (32x64x32 vec4<f32>)
//    once per world_epoch with zero race conditions and 0 ULP IEEE-754 float16 fidelity.
// 2. Computes per-frame time, biome, weather, sun/moon/direct/ambient/aurora colors,
//    and CloudsParameters into frame_state_buf for all subsequent passes.

fn compute(input: ComputeInput) {
    if (!input.in_bounds) {
        return;
    }

    let x = input.cell.x;
    let y = input.cell.y;
    let z = input.cell.z;

    // --- 1. Unpack atmospheric scattering LUT once per world_epoch ---
    let idx = scattering_lut_index(x, y, z);
    let stored_epoch = bitcast<u32>(scattering_buf[idx].w);
    if (stored_epoch != frame.world_epoch) {
        let even_t = textureLoad(scattering_f16, vec3<i32>(i32(x * 2u), i32(y), i32(z)), 0);
        let odd_t = textureLoad(scattering_f16, vec3<i32>(i32(x * 2u + 1u), i32(y), i32(z)), 0);
        let rgb = unpack_scattering_f16_pair(even_t, odd_t);
        scattering_buf[idx] = vec4<f32>(rgb, bitcast<f32>(frame.world_epoch));
    }

    // --- 2. Compute per-frame shared state on invocation (0, 0, 0) ---
    if (x == 0u && y == 0u && z == 0u) {
        let prev_world_age = frame_state_buf[FS_TIME_MISC].x;
        let prev_valid = frame_state_buf[FS_WEATHER_MISC2].w > 0.5;

        let ts = compute_time_state(frame.sun_direction, frame.day_count, frame.day_time);
        let age_delta = abs(ts.world_age - prev_world_age);
        let daylight_cycle_on = select(0.0, 1.0, prev_valid && ts.world_age > prev_world_age && age_delta < 1.0);
        let world_age_jumped = select(0.0, 1.0, prev_valid && age_delta > 1.0);

        let bs = compute_biome_state(
            frame.temperature,
            frame.downfall,
            frame.precipitation,
            frame.rain,
            frame.camera_position.y,
            frame.eye_light_smooth.y,
            frame.sky_color,
            sea_level
        );
        let w = compute_weather(
            ts.world_age,
            ts.sunrise,
            ts.midnight,
            frame.wetness,
            bs.temperature_norm,
            bs.humidity_norm,
            random_weather_variation,
            biome_weather_variation,
            WEATHER_TEMPERATURE_BIAS,
            WEATHER_HUMIDITY_BIAS,
            WEATHER_WIND_BIAS
        );
        let moon_br = compute_moon_phase_brightness(frame.moon_phase, moon_phase_brightness_on);

        let sun_exp = get_sun_exposure(frame.sun_direction.y, ts.sunrise, ts.sunset, sun_i);
        let sun_col = sun_exp * get_sun_tint(frame.sun_direction.y, ts.sunrise, ts.sunset);
        let moon_exp = get_moon_exposure(frame.sun_direction.y, moon_br, moon_i);
        let moon_col = moon_exp * get_moon_tint();

        var direct_col = vec3<f32>(0.0);
        var ambient_col = vec3<f32>(0.0);
        var rainbow_amount = 0.0;
        var aurora_bot = vec3<f32>(0.0);
        var aurora_top = vec3<f32>(0.0);
        var aurora_amount = 0.0;

        if (frame.dimension == -1) {
            ambient_col = get_nether_ambient_color(frame.fog_color, nether_use_biome_color, nether_i);
            direct_col = vec3<f32>(0.0);
        } else if (frame.dimension == 1) {
            direct_col = get_end_light_color();
            ambient_col = get_end_ambient_color();
        } else {
            direct_col = get_overworld_light_color(
                frame.light_direction,
                frame.sun_direction,
                frame.day_time,
                ts.sunrise,
                ts.sunset,
                ts.atmosphere_sat_boost_amount,
                frame.rain,
                moon_br,
                sun_i,
                moon_i,
                atmosphere_sat_boost
            );
            rainbow_amount = get_rainbow_amount(frame.wetness, w.humidity, frame.rain);
            aurora_bot = get_aurora_color_bot(frame.day_count);
            aurora_top = get_aurora_color_top(frame.day_count);
            aurora_amount = get_aurora_amount(frame.sun_direction.y, frame.day_count, bs.may_snow);
            // Overworld ambient_color is finalized in bw2_sky_map (needs unpacked scattering_buf)
            ambient_col = get_weather_color(frame.sun_direction.y, bs.may_snow, bs.desert_sandstorm);
        }

        let skylight_boost = get_skylight_boost(frame.sun_direction.y);
        let cp = compute_clouds_parameters(w, frame.sun_direction.y, ts.day_factor, frame.rain, frame.day_count);
        let fp = compute_overworld_fog_parameters(w, bs, ts, frame.sun_direction.y, frame.rain, desert_sandstorm_on);

        frame_state_buf[FS_TIME_WEIGHTS] = vec4<f32>(ts.sunrise, ts.noon, ts.sunset, ts.midnight);
        frame_state_buf[FS_TIME_MISC] = vec4<f32>(ts.world_age, ts.day_factor, ts.blue_hour, ts.atmosphere_sat_boost_amount);
        frame_state_buf[FS_WEATHER_STATE] = vec4<f32>(w.temperature, w.humidity, w.wind, frame.wetness);
        frame_state_buf[FS_BIOME_W0] = vec4<f32>(bs.temperate, bs.arid, bs.snowy, bs.taiga);
        frame_state_buf[FS_BIOME_W1] = vec4<f32>(bs.jungle, bs.swamp, bs.cave, bs.pale_garden);
        frame_state_buf[FS_BIOME_MISC] = vec4<f32>(bs.may_rain, bs.may_snow, bs.desert_sandstorm, moon_br);
        frame_state_buf[FS_BIOME_CLIMATE] = vec4<f32>(bs.temperature_norm, bs.humidity_norm, 0.0, frame.end_flash);
        frame_state_buf[FS_LIGHT_SUN] = vec4<f32>(sun_col, sun_exp);
        frame_state_buf[FS_LIGHT_MOON] = vec4<f32>(moon_col, moon_exp);
        frame_state_buf[FS_LIGHT_DIRECT] = vec4<f32>(direct_col, skylight_boost);
        frame_state_buf[FS_LIGHT_AMBIENT] = vec4<f32>(ambient_col, rainbow_amount);
        frame_state_buf[FS_LIGHT_AURORA] = vec4<f32>(aurora_bot, aurora_amount);
        frame_state_buf[FS_LIGHT_AURORA_TOP] = vec4<f32>(aurora_top, 0.0);
        frame_state_buf[FS_WEATHER_CLOUDS] = vec4<f32>(cp.l0_coverage.y, cp.cumulus_congestus_blend, cp.l1_coverage.y, cp.cirrus_amount);
        frame_state_buf[FS_WEATHER_MISC2] = vec4<f32>(1.0, frame.sun_direction.y, f32(frame.day_count % 128u), 1.0);
        frame_state_buf[FS_CLOUDS_0] = vec4<f32>(cp.l0_coverage, cp.l0_detail_weights);
        frame_state_buf[FS_CLOUDS_1] = vec4<f32>(cp.l0_edge_sharpening, cp.l0_altitude_scale, cp.l0_cumulus_stratus_blend);
        frame_state_buf[FS_CLOUDS_2] = vec4<f32>(cp.l0_extinction_coeff, cp.l0_scattering_coeff, cp.l0_shadow, cp.cumulus_congestus_blend);
        frame_state_buf[FS_CLOUDS_3] = vec4<f32>(cp.l1_coverage, cp.l1_cumulus_stratus_blend, cp.crepuscular_rays_amount);
        frame_state_buf[FS_CLOUDS_4] = vec4<f32>(cp.cirrus_amount, cp.cirrocumulus_amount, cp.noctilucent_amount, 0.0);
        frame_state_buf[FS_TIME_FLAGS] = vec4<f32>(daylight_cycle_on, world_age_jumped, 0.0, 0.0);

        if (prev_valid && frame.delta_time > 0.0 && frame.reset_reasons == 0u) {
            frame_state_buf[FS_PREV_VIEW_0] = frame_state_buf[FS_CUR_VIEW_0];
            frame_state_buf[FS_PREV_VIEW_1] = frame_state_buf[FS_CUR_VIEW_1];
            frame_state_buf[FS_PREV_VIEW_2] = frame_state_buf[FS_CUR_VIEW_2];
        } else {
            frame_state_buf[FS_PREV_VIEW_0] = vec4<f32>(frame.view[0].xyz, 0.0);
            frame_state_buf[FS_PREV_VIEW_1] = vec4<f32>(frame.view[1].xyz, 0.0);
            frame_state_buf[FS_PREV_VIEW_2] = vec4<f32>(frame.view[2].xyz, 0.0);
        }
        frame_state_buf[FS_CUR_VIEW_0] = vec4<f32>(frame.view[0].xyz, 0.0);
        frame_state_buf[FS_CUR_VIEW_1] = vec4<f32>(frame.view[1].xyz, 0.0);
        frame_state_buf[FS_CUR_VIEW_2] = vec4<f32>(frame.view[2].xyz, 0.0);
        frame_state_buf[FS_FOG_RAYLEIGH] = vec4<f32>(fp.rayleigh_scattering_coeff, 0.0);
        frame_state_buf[FS_FOG_MIE_SCAT] = vec4<f32>(fp.mie_scattering_coeff, 0.0);
        frame_state_buf[FS_FOG_MIE_EXT] = vec4<f32>(fp.mie_extinction_coeff, 0.0);
    }
}
