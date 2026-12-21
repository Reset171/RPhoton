// RPhoton before_world pass 0:
// 1. Unpacks scattering_f16 (64x64x32 RGBA8) into scattering_buf (32x64x32 vec4<f32>)
//    once per world_epoch with zero race conditions and 0 ULP IEEE-754 float16 fidelity.
// 2. Computes per-frame time, biome, weather, sun/moon/direct/ambient/aurora colors,
//    and CloudsParameters into frame_state_buf for all subsequent passes.

fn smooth_biome_scalar(prev: f32, goal: f32, dt: f32, hl_up: f32, hl_down: f32) -> f32 {
    let hl = select(hl_down, hl_up, goal > prev);
    let alpha = clamp01(1.0 - exp2(-max0(dt) / max(hl, 1e-4)));
    return mix(prev, goal, alpha);
}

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

        var bs_raw = compute_biome_state(
            frame.temperature,
            frame.downfall,
            frame.precipitation,
            frame.rain,
            frame.camera_position.y,
            frame.eye_light_smooth.y,
            frame.sky_color,
            sea_level
        );
        // Override category weights with exact [[biomes]] keys (Iris CAT_* parity).
        // Unknown/modded biomes (biome_key == 0) fall back to climate rules with pale_garden disabled
        // so regular forests never turn desaturated at dusk or during storms.
        let bk = frame.biome_key;
        if (bk > 0u) {
            bs_raw.pale_garden = select(0.0, 1.0, bk == 1u);
            bs_raw.arid = select(0.0, 1.0, bk == 2u || bk == 3u);
            bs_raw.snowy = select(0.0, 1.0, bk == 4u);
            bs_raw.taiga = select(0.0, 1.0, bk == 5u);
            bs_raw.jungle = select(0.0, 1.0, bk == 6u);
            bs_raw.swamp = select(0.0, 1.0, bk == 7u);
            bs_raw.temperate = clamp01(
                1.0 - bs_raw.arid - bs_raw.snowy - bs_raw.taiga
                    - bs_raw.jungle - bs_raw.swamp - bs_raw.pale_garden
            );
            bs_raw.desert_sandstorm = select(0.0, frame.rain, bk == 2u);
        } else {
            bs_raw.pale_garden = 0.0;
            bs_raw.temperate = clamp01(
                1.0 - bs_raw.arid - bs_raw.snowy - bs_raw.taiga
                    - bs_raw.jungle - bs_raw.swamp
            );
        }
        // Smooth biome weights matching Photon shaders.properties smooth(..., 30, 30) / (5, 2) / (10, 10)
        // Snap immediately on load, reset, teleport, or zero delta_time.
        var bs = bs_raw;
        let can_smooth = prev_valid && frame.delta_time > 0.0 && frame.reset_reasons == 0u;
        if (can_smooth) {
            let dt = frame.delta_time;
            let pw0 = frame_state_buf[FS_BIOME_W0];
            let pw1 = frame_state_buf[FS_BIOME_W1];
            let pm = frame_state_buf[FS_BIOME_MISC];
            let pc = frame_state_buf[FS_BIOME_CLIMATE];
            bs.arid = smooth_biome_scalar(pw0.y, bs_raw.arid, dt, 30.0, 30.0);
            bs.snowy = smooth_biome_scalar(pw0.z, bs_raw.snowy, dt, 30.0, 30.0);
            bs.taiga = smooth_biome_scalar(pw0.w, bs_raw.taiga, dt, 30.0, 30.0);
            bs.jungle = smooth_biome_scalar(pw1.x, bs_raw.jungle, dt, 30.0, 30.0);
            bs.swamp = smooth_biome_scalar(pw1.y, bs_raw.swamp, dt, 30.0, 30.0);
            bs.cave = smooth_biome_scalar(pw1.z, bs_raw.cave, dt, 5.0, 2.0);
            bs.pale_garden = smooth_biome_scalar(pw1.w, bs_raw.pale_garden, dt, 10.0, 10.0);
            bs.temperate = clamp01(1.0 - bs.arid - bs.snowy - bs.taiga - bs.jungle - bs.swamp - bs.pale_garden);
            bs.may_rain = smooth_biome_scalar(pm.x, bs_raw.may_rain, dt, 30.0, 30.0);
            bs.may_snow = smooth_biome_scalar(pm.y, bs_raw.may_snow, dt, 30.0, 30.0);
            bs.desert_sandstorm = smooth_biome_scalar(pm.z, bs_raw.desert_sandstorm, dt, 60.0, 30.0);
            bs.temperature_norm = smooth_biome_scalar(pc.x, bs_raw.temperature_norm, dt, 1000.0, 1000.0);
            bs.humidity_norm = smooth_biome_scalar(pc.y, bs_raw.humidity_norm, dt, 1000.0, 1000.0);
        }
        // Track Photon wetness with exact OptiFine/Iris half-lives:
        // wetnessHalflife = 70.0 (7.0s rising), drynessHalflife = 300.0 (30.0s falling).
        // Snaps immediately to frame.rain on load/reset/teleport (matching Iris SmoothedFloat).
        var wetness_eff = frame.rain;
        if (can_smooth) {
            let prev_wet = frame_state_buf[FS_WEATHER_STATE].w;
            wetness_eff = smooth_biome_scalar(prev_wet, frame.rain, frame.delta_time, 7.0, 30.0);
        }
        let w = compute_weather(
            ts.world_age,
            ts.sunrise,
            ts.midnight,
            wetness_eff,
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
            rainbow_amount = get_rainbow_amount(wetness_eff, w.humidity, frame.rain);
            aurora_bot = get_aurora_color_bot(frame.day_count);
            aurora_top = get_aurora_color_top(frame.day_count);
            aurora_amount = get_aurora_amount(frame.sun_direction.y, frame.day_count, bs.may_snow);
            // Overworld ambient_color is finalized in bw2_sky_map (needs unpacked scattering_buf)
            ambient_col = get_weather_color(frame.sun_direction.y, bs.may_snow, bs.desert_sandstorm);
        }

        let skylight_boost = get_skylight_boost(frame.sun_direction.y);
        let cp = compute_clouds_parameters(w, frame.sun_direction.y, ts.day_factor, frame.rain, frame.day_count);
        let fp = compute_overworld_fog_parameters(w, bs, ts, frame.sun_direction.y, frame.rain, desert_sandstorm_on);

        // Lightning flash detection: prefer Horizon's exact active-bolt field (frame.lightning.w),
        // keeping the Photon sRGB sky-flash check as fallback for distant storm flashes.
        let sky_srgb_lf = pow(clamp01_3(frame.sky_color), vec3<f32>(1.0 / 2.2));
        let sky_flash = frame.thunder > 0.01
            && abs(sky_srgb_lf.r - sky_srgb_lf.g) <= 0.01
            && sky_srgb_lf.r > 0.3;
        let lf_base = select(
            0.0,
            1.0,
            lightning_flash_on && frame.dimension == 0 && (frame.lightning.w > 0.5 || sky_flash)
        );
        var lightning_flash = lf_base;
        if (can_smooth) {
            let prev_lf = frame_state_buf[FS_BIOME_CLIMATE].z;
            lightning_flash = smooth_biome_scalar(prev_lf, lf_base, frame.delta_time, 1e-4, 0.75);
        }

        frame_state_buf[FS_TIME_WEIGHTS] = vec4<f32>(ts.sunrise, ts.noon, ts.sunset, ts.midnight);
        frame_state_buf[FS_TIME_MISC] = vec4<f32>(ts.world_age, ts.day_factor, ts.blue_hour, ts.atmosphere_sat_boost_amount);
        frame_state_buf[FS_WEATHER_STATE] = vec4<f32>(w.temperature, w.humidity, w.wind, wetness_eff);
        frame_state_buf[FS_BIOME_W0] = vec4<f32>(bs.temperate, bs.arid, bs.snowy, bs.taiga);
        frame_state_buf[FS_BIOME_W1] = vec4<f32>(bs.jungle, bs.swamp, bs.cave, bs.pale_garden);
        frame_state_buf[FS_BIOME_MISC] = vec4<f32>(bs.may_rain, bs.may_snow, bs.desert_sandstorm, moon_br);
        frame_state_buf[FS_BIOME_CLIMATE] = vec4<f32>(bs.temperature_norm, bs.humidity_norm, lightning_flash, frame.end_flash);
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
