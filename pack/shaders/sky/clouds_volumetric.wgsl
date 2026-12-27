// RPhoton volumetric cloud layers:
// - Cumulus / Stratocumulus / Stratus (density shaping, direct density, scattering)
// - Altocumulus / Altostratus (density, optical depth, scattering, raymarch)
// - Distant Cumulus Congestus (density, optical depth, scattering, raymarch)
// Note: Does NOT reference `cloud_shadow_map`, so `bw1_cloud_shadows` can include it cleanly.
// Ported 1:1 from Photon Shaders:
//   include/sky/clouds/{cumulus, altocumulus, cumulus_congestus}.glsl

// ============================================================
//   Layer 0: Cumulus / Stratocumulus / Stratus helpers
// ============================================================

fn clouds_cumulus_altitude_shaping(
    density_in: f32,
    altitude_fraction: f32,
    params: CloudsParameters
) -> f32 {
    var density = density_in;
    if (params.l0_cumulus_stratus_blend > EPS) {
        let stratus_profile = dampen(
            clamp01(2.0 * altitude_fraction)
            * linear_step(0.0, 0.1, altitude_fraction)
            * linear_step(0.0, 0.6, 1.0 - altitude_fraction)
        );
        density = mix(density, clamp01(density * stratus_profile), params.l0_cumulus_stratus_blend);
    }
    density -= smoothstep(0.2, 1.0, altitude_fraction)
        * (0.6 - 0.3 * params.l0_cumulus_stratus_blend);
    density *= smoothstep(0.0, 0.2, altitude_fraction);
    return density;
}

fn clouds_cumulus_finish_density(
    pos_in: vec3<f32>,
    r: f32,
    local_cov: f32,
    params: CloudsParameters,
    camera_xz: vec2<f32>,
    world_age: f32,
    use_worley: bool
) -> f32 {
    let altitude_fraction = (r - CLOUDS_CUMULUS_RADIUS) * params.l0_altitude_scale;
    var density = clouds_cumulus_altitude_shaping(local_cov, altitude_fraction, params);
    if (density < EPS) {
        return 0.0;
    }

    var worley_0 = 0.5;
    var worley_1 = 0.5;
    if (use_worley) {
        const wind_angle: f32 = CLOUDS_CUMULUS_WIND_ANGLE * DEGREE;
        const wind_vel: vec2<f32> = CLOUDS_CUMULUS_WIND_SPEED * vec2<f32>(cos(wind_angle), sin(wind_angle));
        let wind = vec3<f32>(wind_vel.x * world_age, 0.0, wind_vel.y * world_age);
        let pos = vec3<f32>(
            pos_in.x + camera_xz.x * clouds_scale + wind.x,
            pos_in.y,
            pos_in.z + camera_xz.y * clouds_scale + wind.z
        );
        worley_0 = textureSampleLevel(worley_3d, worley_3d_sampler, (pos + 0.2 * wind) * 0.0009, 0.0).x;
        worley_1 = textureSampleLevel(worley_3d, worley_3d_sampler, (pos + 0.4 * wind) * 0.005, 0.0).y;
    }

    let detail_fade = 0.20 * smoothstep(0.85, 1.0, 1.0 - altitude_fraction)
        - 0.35 * smoothstep(0.05, 0.5, altitude_fraction) + 0.6;

    density -= params.l0_detail_weights.x * sqr(worley_0) * dampen(clamp01(1.0 - density));
    density -= params.l0_detail_weights.y * sqr(worley_1) * dampen(clamp01(1.0 - density)) * detail_fade;

    density = max0(density);
    density = lift(
        density,
        mix(params.l0_edge_sharpening.x, params.l0_edge_sharpening.y, altitude_fraction)
    );
    density *= 0.1 + 0.9 * smoothstep(0.2, 0.7, altitude_fraction);
    return density;
}

fn clouds_cumulus_density_direct(
    pos: vec3<f32>,
    params: CloudsParameters,
    camera_xz: vec2<f32>,
    world_age: f32,
    use_worley: bool
) -> f32 {
    let r = length(pos);
    if (r < CLOUDS_CUMULUS_RADIUS || r > CLOUDS_CUMULUS_TOP_RADIUS) {
        return 0.0;
    }
    let local_cov = clouds_cumulus_local_coverage(pos.xz, params, camera_xz, world_age);
    return clouds_cumulus_finish_density(pos, r, local_cov, params, camera_xz, world_age, use_worley);
}

fn clouds_cumulus_scattering_pre(
    density: f32,
    light_optical_depth: f32,
    sky_optical_depth: f32,
    ground_optical_depth: f32,
    step_transmittance: f32,
    cos_theta: f32,
    bounced_light: f32,
    phase_single: f32,
    scattering_falloff: f32,
    params: CloudsParameters
) -> vec2<f32> {
    var scattering = vec2<f32>(0.0);
    var scatter_amount = params.l0_scattering_coeff;
    var extinct_amount = params.l0_extinction_coeff;
    let scattering_integral = (1.0 - step_transmittance) / max(params.l0_extinction_coeff, EPS);

    var powder_effect = clouds_powder_effect(
        density + density * params.l0_cumulus_stratus_blend,
        cos_theta
    );

    var phase = phase_single;
    var phase_g = pow(vec3<f32>(0.6, 0.9, 0.3), vec3<f32>(1.0 + light_optical_depth));

    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        scattering.x += scatter_amount
            * exp(-extinct_amount * light_optical_depth) * phase
            * (1.0 - 0.5 * params.l0_shadow);
        scattering.x += scatter_amount
            * exp(-extinct_amount * ground_optical_depth) * ISOTROPIC_PHASE
            * bounced_light;
        scattering.x += scatter_amount
            * exp(-extinct_amount * sky_optical_depth) * ISOTROPIC_PHASE
            * params.l0_shadow * 0.5;
        scattering.y += scatter_amount
            * exp(-extinct_amount * sky_optical_depth) * ISOTROPIC_PHASE;

        if (i < 7u) {
            scatter_amount *= scattering_falloff * powder_effect;
            extinct_amount *= 0.4;
            phase_g *= 0.8;
            powder_effect = mix(powder_effect, sqrt(powder_effect), 0.5);
            phase = clouds_phase_multi(cos_theta, phase_g);
        }
    }

    return scattering * scattering_integral;
}

fn clouds_cumulus_scattering(
    density: f32,
    light_optical_depth: f32,
    sky_optical_depth: f32,
    ground_optical_depth: f32,
    step_transmittance: f32,
    cos_theta: f32,
    bounced_light: f32,
    params: CloudsParameters
) -> vec2<f32> {
    let phase_single = clouds_phase_single(cos_theta);
    let scattering_falloff = 0.55
        * mix(lift(clamp01(params.l0_scattering_coeff / 0.1), 0.33), 1.0, cos_theta * 0.5 + 0.5);
    return clouds_cumulus_scattering_pre(
        density, light_optical_depth, sky_optical_depth, ground_optical_depth,
        step_transmittance, cos_theta, bounced_light, phase_single, scattering_falloff, params
    );
}

// ============================================================
//   Layer 1: Altocumulus / Altostratus
// ============================================================

fn clouds_altocumulus_altitude_shaping(density_in: f32, altitude_fraction: f32) -> f32 {
    var density = density_in - smoothstep(0.2, 1.0, altitude_fraction) * 0.6;
    density *= smoothstep(0.0, 0.2, altitude_fraction);
    return density;
}

fn clouds_altocumulus_density_r(
    pos_in: vec3<f32>,
    r: f32,
    params: CloudsParameters,
    camera_xz: vec2<f32>,
    world_age: f32,
    use_worley: bool
) -> f32 {
    if (r < CLOUDS_ALTOCUMULUS_RADIUS || r > CLOUDS_ALTOCUMULUS_TOP_RADIUS) {
        return 0.0;
    }

    const wind_angle: f32 = CLOUDS_ALTOCUMULUS_WIND_ANGLE * DEGREE;
    const wind_vel: vec2<f32> = CLOUDS_ALTOCUMULUS_WIND_SPEED * vec2<f32>(cos(wind_angle), sin(wind_angle));
    let dynamic_thickness = mix(0.5, 1.0, smoothstep(0.4, 0.6, params.l1_coverage.y));
    let altitude_fraction = 0.8 * (r - CLOUDS_ALTOCUMULUS_RADIUS)
        * rcp(CLOUDS_ALTOCUMULUS_THICKNESS * dynamic_thickness);

    let pxz = pos_in.xz + camera_xz * clouds_scale + wind_vel * world_age;
    let n0 = textureSampleLevel(noise, noise_sampler, (0.000005 / CLOUDS_ALTOCUMULUS_SIZE) * pxz + vec2<f32>(0.01), 0.0).x;
    let n12 = textureSampleLevel(noise, noise_sampler, (0.000047 / CLOUDS_ALTOCUMULUS_SIZE) * pxz + vec2<f32>(0.3), 0.0).wx;

    let blend = params.l1_cumulus_stratus_blend;
    var density = 0.0;
    if (blend < 1.0) {
        let n3 = textureSampleLevel(noise, noise_sampler, (0.0001 / CLOUDS_ALTOCUMULUS_SIZE) * pxz + vec2<f32>(0.6), 0.0).w;
        var density_ac = mix(params.l1_coverage.x, params.l1_coverage.y, dampen(n0));
        density_ac = linear_step(sqr(1.0 - density_ac), 1.0, n12.x);
        density_ac -= 1.9 * sqr(1.0 - n3) * dampen(clamp01(1.0 - density_ac));
        density_ac = clouds_altocumulus_altitude_shaping(density_ac, altitude_fraction);
        density = density_ac * (1.0 - blend);
    }
    if (blend > 0.0) {
        var density_as = cubic_smooth(linear_step(
            0.9 - params.l1_coverage.x,
            1.0,
            2.0 * n0 * params.l1_coverage.y
        ));
        density_as = 0.5 * density_as + density_as * linear_step(0.3, 0.6, n12.x);
        density_as = 0.5 * density_as + density_as * linear_step(0.3, 0.7, n12.y);
        density_as = density_as / (density_as + 1.0);
        density_as *= dampen(
            clamp01(2.0 * altitude_fraction)
            * linear_step(0.0, 0.1, altitude_fraction)
            * linear_step(0.0, 0.6, 1.0 - altitude_fraction)
        );
        density += clamp01(density_as) * blend;
    }

    if (density < EPS) {
        return 0.0;
    }

    var worley = 0.5;
    if (use_worley) {
        let wind = vec3<f32>(wind_vel.x * world_age, 0.0, wind_vel.y * world_age);
        let pos = vec3<f32>(pxz.x, pos_in.y, pxz.y);
        worley = textureSampleLevel(worley_3d, worley_3d_sampler, (pos + 0.2 * wind) * 0.003, 0.0).y;
    }

    density -= (0.2 * CLOUDS_ALTOCUMULUS_DETAIL_STRENGTH) * sqr(worley)
        * dampen(clamp01(1.0 - density))
        * (1.0 - 0.85 * blend);

    let edge_sharpening = mix(vec2<f32>(3.0, 14.0), vec2<f32>(2.0, 7.0), blend);
    density = max0(density);
    density = lift(density, mix(edge_sharpening.x, edge_sharpening.y, altitude_fraction));
    density *= 0.1 + 0.9 * smoothstep(0.2, 0.7, altitude_fraction);
    return density;
}

fn clouds_altocumulus_density(
    pos_in: vec3<f32>,
    params: CloudsParameters,
    camera_xz: vec2<f32>,
    world_age: f32,
    use_worley: bool
) -> f32 {
    return clouds_altocumulus_density_r(pos_in, length(pos_in), params, camera_xz, world_age, use_worley);
}

fn clouds_altocumulus_optical_depth(
    ray_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    dither: f32,
    step_count: u32,
    params: CloudsParameters,
    camera_xz: vec2<f32>,
    world_age: f32,
    time_sunrise_sunset: f32
) -> f32 {
    let step_length = (0.25 + 0.25 * time_sunrise_sunset)
        * CLOUDS_ALTOCUMULUS_THICKNESS / f32(step_count);
    var ray_pos = ray_origin;
    var ray_step = vec4<f32>(ray_dir, 1.0) * step_length;
    var optical_depth = 0.0;

    for (var i: u32 = 0u; i < step_count; i = i + 1u) {
        ray_step *= 2.0;
        optical_depth += clouds_altocumulus_density(
            ray_pos + ray_step.xyz * dither,
            params,
            camera_xz,
            world_age,
            true
        ) * ray_step.w;
        ray_pos += ray_step.xyz;
    }
    return optical_depth;
}

fn clouds_altocumulus_scattering_pre(
    density: f32,
    light_optical_depth: f32,
    sky_optical_depth: f32,
    ground_optical_depth: f32,
    extinction_coeff: f32,
    scattering_coeff: f32,
    step_transmittance: f32,
    cos_theta: f32,
    bounced_light: f32,
    phase_single: f32,
    falloff_base: f32,
    params: CloudsParameters
) -> vec2<f32> {
    var scattering = vec2<f32>(0.0);
    var scatter_amount = scattering_coeff;
    var extinct_amount = extinction_coeff;
    let scattering_integral = (1.0 - step_transmittance) / max(extinction_coeff, EPS);

    var powder_effect = clouds_powder_effect(
        density * (1.5 + 3.5 * params.l1_cumulus_stratus_blend),
        cos_theta
    );
    var phase = phase_single;
    var phase_g = pow(vec3<f32>(0.6, 0.9, 0.3), vec3<f32>(1.0 + light_optical_depth));

    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        scattering.x += scatter_amount * exp(-extinct_amount * light_optical_depth) * phase;
        scattering.x += scatter_amount * exp(-extinct_amount * ground_optical_depth) * ISOTROPIC_PHASE * bounced_light;
        scattering.y += scatter_amount * exp(-extinct_amount * sky_optical_depth) * ISOTROPIC_PHASE;

        if (i < 7u) {
            scatter_amount *= falloff_base * powder_effect;
            extinct_amount *= 0.45;
            phase_g *= 0.7;
            powder_effect = mix(powder_effect, sqrt(powder_effect), 0.5);
            phase = clouds_phase_multi(cos_theta, phase_g);
        }
    }
    return scattering * scattering_integral;
}

fn draw_altocumulus_clouds(
    air_viewer_pos: vec3<f32>,
    ray_dir: vec3<f32>,
    clear_sky: vec3<f32>,
    distance_to_terrain: f32,
    dither: f32,
    is_sky_map: bool,
    sun_color: vec3<f32>,
    moon_color: vec3<f32>,
    sky_color: vec3<f32>,
    params: CloudsParameters
) -> CloudsResult {
    if (params.l1_coverage.y < EPS) {
        return clouds_not_hit();
    }

    let steps_h = select(CLOUDS_ALTOCUMULUS_PRIMARY_STEPS_H, CLOUDS_ALTOCUMULUS_PRIMARY_STEPS_H / 2u, is_sky_map);
    let steps_z = select(CLOUDS_ALTOCUMULUS_PRIMARY_STEPS_Z, CLOUDS_ALTOCUMULUS_PRIMARY_STEPS_Z / 2u, is_sky_map);
    let primary_steps = max(u32(mix(f32(steps_h), f32(steps_z), abs(ray_dir.y))), 1u);

    let r = length(air_viewer_pos);
    let dists = intersect_spherical_shell_ray(
        air_viewer_pos,
        ray_dir,
        CLOUDS_ALTOCUMULUS_RADIUS,
        CLOUDS_ALTOCUMULUS_TOP_RADIUS
    );
    let planet_hit = intersect_sphere_ray(air_viewer_pos, ray_dir, min(r - 10.0, PLANET_RADIUS)).y >= 0.0;
    let terrain_hit = distance_to_terrain >= 0.0 && r < CLOUDS_ALTOCUMULUS_RADIUS && distance_to_terrain < dists.x;
    if (dists.y < 0.0 || (planet_hit && r < CLOUDS_ALTOCUMULUS_RADIUS) || terrain_hit) {
        return clouds_not_hit();
    }

    const MAX_RAY_LENGTH: f32 = 2e4;
    const MIN_TRANSMITTANCE: f32 = 0.075;
    let ray_end_d = select(dists.y, distance_to_terrain, distance_to_terrain >= 0.0);
    let ray_length = clamp(ray_end_d - dists.x, 0.0, MAX_RAY_LENGTH);
    let step_length = ray_length * rcp(f32(primary_steps));
    let ray_step = ray_dir * step_length;
    let ray_origin = air_viewer_pos + ray_dir * (dists.x + step_length * dither);

    let tw = frame_state_buf[FS_TIME_WEIGHTS];
    let tm = frame_state_buf[FS_TIME_MISC];
    let world_age = tm.x;
    let day_factor = tm.y;
    let sat_boost_amt = tm.w;
    let t_sr_ss = tw.x + tw.z;
    let camera_xz = frame.camera_position.xz;

    let high_coverage = linear_step(0.5, 0.6, params.l1_coverage.x);
    let extinction_coeff = mix(0.08, 0.16, day_factor)
        * CLOUDS_ALTOCUMULUS_DENSITY * (2.0 - params.l1_cumulus_stratus_blend);
    let scattering_coeff = extinction_coeff * mix(1.00, 0.75, frame.rain);

    let moonlit = frame.sun_direction.y < -0.045;
    let ldir = select(frame.sun_direction, frame.moon_direction, moonlit);
    let cos_theta = dot(ray_dir, ldir);
    let bounced_light = 0.4 * ldir.y * RCP_PI;

    var scattering = vec2<f32>(0.0);
    var transmittance = 1.0;
    var distance_sum = 0.0;
    var distance_weight_sum = 0.0;
    let phase_single_ac = clouds_phase_single(cos_theta);
    let falloff_base_ac = 0.5 * mix(lift(clamp01(scattering_coeff / 0.05), 0.33), 1.0, cos_theta * 0.5 + 0.5);

    for (var i: u32 = 0u; i < primary_steps; i = i + 1u) {
        if (transmittance < MIN_TRANSMITTANCE) {
            break;
        }
        let ray_pos = ray_origin + ray_step * f32(i);
        let r_pos = length(ray_pos);
        var density = clouds_altocumulus_density_r(ray_pos, r_pos, params, camera_xz, world_age, true);
        if (density < EPS) {
            continue;
        }

        let distance_to_sample = distance(ray_origin, ray_pos);
        density *= 1.0 - smoothstep(0.95, 1.0, distance_to_sample * rcp(MAX_RAY_LENGTH));

        let altitude_fraction = (r_pos - CLOUDS_ALTOCUMULUS_RADIUS) * rcp(CLOUDS_ALTOCUMULUS_THICKNESS);
        let step_optical_depth = density * extinction_coeff * step_length;
        let step_transmittance = exp(-step_optical_depth);
        let h = select(hash2_v3(fract(ray_pos)), vec2<f32>(0.0), is_sky_map);

        let light_od = clouds_altocumulus_optical_depth(
            ray_pos, ldir, h.x, CLOUDS_ALTOCUMULUS_LIGHTING_STEPS, params, camera_xz, world_age, t_sr_ss
        );
        let sky_od = clouds_altocumulus_optical_depth(
            ray_pos, vec3<f32>(0.0, 1.0, 0.0), h.y, CLOUDS_ALTOCUMULUS_AMBIENT_STEPS, params, camera_xz, world_age, t_sr_ss
        );
        let ground_od = mix(density, 1.0, clamp01(altitude_fraction * 2.0 - 1.0))
            * altitude_fraction * CLOUDS_ALTOCUMULUS_THICKNESS;

        scattering += clouds_altocumulus_scattering_pre(
            density, light_od, sky_od, ground_od, extinction_coeff, scattering_coeff,
            step_transmittance, cos_theta, bounced_light, phase_single_ac, falloff_base_ac, params
        ) * transmittance;

        transmittance *= step_transmittance;
        distance_sum += distance_to_sample * density;
        distance_weight_sum += density;
    }

    var lcol = SUNLIGHT_COLOR * atmosphere_transmittance_pos(ray_origin, ldir);
    lcol = atmosphere_post_processing(lcol, sat_boost_amt, frame.rain, atmosphere_sat_boost);
    lcol *= select(sun_color, moon_color, moonlit);
    lcol *= 1.0 + 0.4 * high_coverage * dampen(tw.y);

    let clouds_transmittance = linear_step(MIN_TRANSMITTANCE, 1.0, transmittance);
    var clouds_scat = scattering.x * lcol + scattering.y * sky_color;
    clouds_scat = clouds_aerial_perspective(
        clouds_scat, clouds_transmittance, air_viewer_pos, ray_origin, ray_dir, clear_sky,
        sky_color, frame.rain, t_sr_ss
    );
    let apparent_dist = select(
        (distance_sum / distance_weight_sum) + distance(air_viewer_pos, ray_origin),
        1e6,
        distance_weight_sum == 0.0
    );
    return CloudsResult(vec4<f32>(clouds_scat, scattering.y), clouds_transmittance, apparent_dist);
}

// ============================================================
//   Layer 1b: Distant Cumulus Congestus
// ============================================================

fn clouds_congestus_density_r(
    pos_in: vec3<f32>,
    r: f32,
    params: CloudsParameters,
    camera_xz: vec2<f32>,
    world_age: f32
) -> f32 {
    if (r < CLOUDS_CONGESTUS_RADIUS || r > CLOUDS_CONGESTUS_TOP_RADIUS || params.cumulus_congestus_blend <= 0.0) {
        return 0.0;
    }
    let dist_fraction = linear_step(CLOUDS_CONGESTUS_DISTANCE, CLOUDS_CONGESTUS_END_DISTANCE, length(pos_in.xz));
    if (dist_fraction <= 0.0 || dist_fraction >= 1.0) {
        return 0.0;
    }
    const wind_angle: f32 = CLOUDS_CUMULUS_WIND_ANGLE * DEGREE;
    const wind_vel: vec2<f32> = CLOUDS_CUMULUS_WIND_SPEED * vec2<f32>(cos(wind_angle), sin(wind_angle));
    let altitude_fraction = (r - CLOUDS_CONGESTUS_RADIUS) * rcp(CLOUDS_CONGESTUS_THICKNESS);

    let pxz = pos_in.xz + camera_xz * clouds_scale;
    let n_uv = (0.000003 / CLOUDS_CONGESTUS_SIZE) * (pxz + wind_vel * (world_age + 50.0 * sqr(altitude_fraction)));
    let n_val = textureSampleLevel(noise, noise_sampler, n_uv, 0.0).w;

    var density = 1.5 * sqr(linear_step(
        0.75 - 0.15 * clamp01(params.cumulus_congestus_blend * CLOUDS_CONGESTUS_COVERAGE),
        1.0,
        sqrt(max0(n_val))
    ));
    density -= sqr(linear_step(0.3, 1.0, altitude_fraction)) * clamp01(1.0 - 0.2 * params.cumulus_congestus_blend);
    density *= smoothstep(0.0, 0.1, altitude_fraction) * smoothstep(0.0, 0.1, 1.0 - altitude_fraction);
    density *= 4.0 * dist_fraction * (1.0 - dist_fraction);
    density *= linear_step(0.0, 0.3, params.cumulus_congestus_blend);

    if (density < EPS) {
        return 0.0;
    }

    let wind = vec3<f32>(wind_vel.x * world_age, 0.0, wind_vel.y * world_age);
    let pos = vec3<f32>(pxz.x, pos_in.y, pxz.y);
    let w0 = textureSampleLevel(worley_3d, worley_3d_sampler, (pos + 0.2 * wind) * 0.00005, 0.0).y;
    let w1 = textureSampleLevel(worley_3d, worley_3d_sampler, (pos + 0.4 * wind) * 0.00023, 0.0).y;

    let detail_fade = 0.20 * smoothstep(0.85, 1.0, 1.0 - altitude_fraction)
        - 0.35 * smoothstep(0.05, 0.5, altitude_fraction) + 0.8;

    density -= (7.0 * CLOUDS_CONGESTUS_DETAIL_STRENGTH)
        * sqr(clamp01(1.0 - density)) * cube(w0) * sqr(altitude_fraction);
    density -= (0.2 * CLOUDS_CONGESTUS_DETAIL_STRENGTH) * sqr(w1)
        * dampen(clamp01(1.0 - density))
        * dampen(dampen(clamp01(detail_fade + 0.5 * sqr(altitude_fraction))));

    density = max0(density);
    density = lift(clamp01(density), mix(2.0, 10.0, altitude_fraction));
    density *= sqr(linear_step(0.0, 0.5, altitude_fraction));
    return density;
}

fn clouds_congestus_density(
    pos_in: vec3<f32>,
    params: CloudsParameters,
    camera_xz: vec2<f32>,
    world_age: f32
) -> f32 {
    return clouds_congestus_density_r(pos_in, length(pos_in), params, camera_xz, world_age);
}

fn clouds_congestus_optical_depth(
    ray_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    dither: f32,
    step_count: u32,
    params: CloudsParameters,
    camera_xz: vec2<f32>,
    world_age: f32
) -> f32 {
    let step_length = 0.1 * CLOUDS_CONGESTUS_THICKNESS / f32(step_count);
    var ray_pos = ray_origin;
    var ray_step = vec4<f32>(ray_dir, 1.0) * step_length;
    var optical_depth = 0.0;
    for (var i: u32 = 0u; i < step_count; i = i + 1u) {
        ray_step *= 2.0;
        optical_depth += clouds_congestus_density(ray_pos + ray_step.xyz * dither, params, camera_xz, world_age) * ray_step.w;
        ray_pos += ray_step.xyz;
    }
    return optical_depth;
}

fn draw_cumulus_congestus_clouds(
    air_viewer_pos: vec3<f32>,
    ray_dir: vec3<f32>,
    clear_sky: vec3<f32>,
    distance_to_terrain: f32,
    dither: f32,
    is_sky_map: bool,
    sun_color: vec3<f32>,
    moon_color: vec3<f32>,
    sky_color: vec3<f32>,
    params: CloudsParameters
) -> CloudsResult {
    let sphere_dists = intersect_spherical_shell_ray(
        air_viewer_pos, ray_dir, CLOUDS_CONGESTUS_RADIUS, CLOUDS_CONGESTUS_TOP_RADIUS
    );
    let cyl_dists = intersect_cylindrical_shell(
        air_viewer_pos, ray_dir, CLOUDS_CONGESTUS_DISTANCE, CLOUDS_CONGESTUS_END_DISTANCE
    );
    let dists = vec2<f32>(max(sphere_dists.x, cyl_dists.x), min(sphere_dists.y, cyl_dists.y));
    let r = length(air_viewer_pos);
    let planet_hit = intersect_sphere_ray(air_viewer_pos, ray_dir, min(r - 10.0, PLANET_RADIUS)).y >= 0.0;
    if (dists.y < 0.0 || dists.y <= dists.x || (planet_hit && r < CLOUDS_CONGESTUS_RADIUS) || distance_to_terrain > 0.0) {
        return clouds_not_hit();
    }

    const MIN_TRANSMITTANCE: f32 = 0.075;
    let ray_length = dists.y - dists.x;
    let step_length = ray_length * rcp(f32(CLOUDS_CONGESTUS_PRIMARY_STEPS));
    let ray_step = ray_dir * step_length;
    let ray_origin = air_viewer_pos + ray_dir * (dists.x + step_length * dither);

    let tw = frame_state_buf[FS_TIME_WEIGHTS];
    let tm = frame_state_buf[FS_TIME_MISC];
    let world_age = tm.x;
    let sat_boost_amt = tm.w;
    let t_sr_ss = tw.x + tw.z;
    let camera_xz = frame.camera_position.xz;

    let scat_coeff = CLOUDS_CONGESTUS_EXTINCTION_COEFF * (1.0 - 0.2 * frame.rain);
    let moonlit = frame.sun_direction.y < -0.04;
    let ldir = select(frame.sun_direction, frame.moon_direction, moonlit);
    let cos_theta = dot(ray_dir, ldir);
    let bounced_light = 0.4 * ldir.y * RCP_PI;

    var scattering = vec2<f32>(0.0);
    var transmittance = 1.0;
    var distance_sum = 0.0;
    var distance_weight_sum = 0.0;
    let phase_single_con = clouds_phase_single(cos_theta);
    let fb_con = 0.55 * mix(lift(clamp01(scat_coeff / 0.1), 0.33), 1.0, cos_theta * 0.5 + 0.5);

    for (var i: u32 = 0u; i < CLOUDS_CONGESTUS_PRIMARY_STEPS; i = i + 1u) {
        if (transmittance < MIN_TRANSMITTANCE) {
            break;
        }
        let ray_pos = ray_origin + ray_step * f32(i);
        let r_pos = length(ray_pos);
        let density = clouds_congestus_density_r(ray_pos, r_pos, params, camera_xz, world_age);
        if (density < EPS) {
            continue;
        }
        let alt_frac = (r_pos - CLOUDS_CONGESTUS_RADIUS) * rcp(CLOUDS_CONGESTUS_THICKNESS);
        let step_od = density * CLOUDS_CONGESTUS_EXTINCTION_COEFF * step_length;
        let step_tr = exp(-step_od);
        let h = select(hash2_v3(fract(ray_pos)), vec2<f32>(0.0), is_sky_map);

        let light_od = clouds_congestus_optical_depth(
            ray_pos, ldir, h.x, CLOUDS_CONGESTUS_LIGHTING_STEPS, params, camera_xz, world_age
        );
        let sky_od = clouds_congestus_optical_depth(
            ray_pos, vec3<f32>(0.0, 1.0, 0.0), h.y, CLOUDS_CONGESTUS_AMBIENT_STEPS, params, camera_xz, world_age
        );
        let ground_od = mix(density, 1.0, clamp01(alt_frac * 2.0 - 1.0)) * alt_frac * CLOUDS_CONGESTUS_THICKNESS;

        var sc = vec2<f32>(0.0);
        var sa = scat_coeff;
        var ea = CLOUDS_CONGESTUS_EXTINCTION_COEFF;
        var pe = clouds_powder_effect(2.0 * density, cos_theta);
        var ph = phase_single_con;
        var pg = pow(vec3<f32>(0.6, 0.9, 0.3), vec3<f32>(1.0 + light_od));
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            sc.x += sa * exp(-ea * light_od * 0.33) * ph;
            sc.x += sa * exp(-ea * ground_od * 0.33) * ISOTROPIC_PHASE * bounced_light;
            sc.y += sa * exp(-ea * sky_od * 0.33) * ISOTROPIC_PHASE;
            if (k < 7u) {
                sa *= fb_con * pe;
                ea *= 0.4;
                pg *= 0.5;
                pe = mix(pe, sqrt(pe), 0.5);
                ph = clouds_phase_multi(cos_theta, pg);
            }
        }
        scattering += sc * ((1.0 - step_tr) / CLOUDS_CONGESTUS_EXTINCTION_COEFF) * transmittance;
        transmittance *= step_tr;
        let d_sample = distance(ray_origin, ray_pos);
        distance_sum += d_sample * density;
        distance_weight_sum += density;
    }

    var lcol = SUNLIGHT_COLOR * atmosphere_transmittance_pos(ray_origin, ldir);
    lcol = atmosphere_post_processing(lcol, sat_boost_amt, frame.rain, atmosphere_sat_boost);
    lcol *= select(sun_color, moon_color, moonlit);

    let clouds_tr = linear_step(MIN_TRANSMITTANCE, 1.0, transmittance);
    var clouds_scat = scattering.x * lcol + scattering.y * sky_color;
    clouds_scat = clouds_aerial_perspective(
        clouds_scat, clouds_tr, air_viewer_pos, ray_origin, ray_dir, clear_sky,
        sky_color, frame.rain, t_sr_ss
    );
    let horizon_fade = mix(
        dampen(linear_step(0.0, 0.08, ray_dir.y)),
        1.0,
        smoothstep(
            sqr(CLOUDS_CONGESTUS_RADIUS),
            sqr(CLOUDS_CONGESTUS_RADIUS + 0.1 * CLOUDS_CONGESTUS_THICKNESS),
            length_squared3(air_viewer_pos)
        )
    );
    clouds_scat = mix(clear_sky * (1.0 - clouds_tr), clouds_scat, horizon_fade);

    let apparent_dist = select(
        (distance_sum / distance_weight_sum) + distance(air_viewer_pos, ray_origin),
        1e6,
        distance_weight_sum == 0.0
    );
    return CloudsResult(vec4<f32>(clouds_scat, scattering.y), clouds_tr, apparent_dist);
}
