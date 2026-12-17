// RPhoton before_world pass 0:
// 1. Unpacks scattering_f16 (64x64x32 RGBA8) into scattering_buf (32x64x32 vec4<f32>)
//    once per world_epoch with zero race conditions and 0 ULP IEEE-754 float16 fidelity.
// 2. Computes per-frame time, biome, weather, sun/moon/direct/ambient/aurora colors
//    into frame_state_buf for all subsequent passes.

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
        let ts = compute_time_state(frame.sun_direction, frame.day_count, frame.day_time);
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
            // Nether
            ambient_col = get_nether_ambient_color(frame.fog_color, nether_use_biome_color, nether_i);
            direct_col = vec3<f32>(0.0);
        } else if (frame.dimension == 1) {
            // End
            direct_col = get_end_light_color();
            ambient_col = get_end_ambient_color();
        } else {
            // Overworld & custom skylit dimensions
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
            // Overworld ambient_color is finalized in bw1_sky_map (needs unpacked scattering_buf)
            ambient_col = get_weather_color(frame.sun_direction.y, bs.may_snow, bs.desert_sandstorm);
        }

        let skylight_boost = get_skylight_boost(frame.sun_direction.y);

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
        frame_state_buf[FS_WEATHER_MISC2] = vec4<f32>(1.0, frame.sun_direction.y, f32(frame.day_count % 128u), 1.0);
    }
}
