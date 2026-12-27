// RPhoton cloud raymarching orchestration (reading precomputed cloud_shadow_map)
// and volumetric crepuscular rays.
// Included ONLY by stages with read access to `cloud_shadow_map` (`bw2_sky_map`, `p1_clouds`).
// Ported 1:1 from Photon Shaders:
//   include/sky/clouds.glsl, include/sky/clouds/cumulus.glsl, include/sky/crepuscular_rays.glsl

fn clouds_cumulus_density_mapped_r(
    pos: vec3<f32>,
    r: f32,
    params: CloudsParameters,
    camera_xz: vec2<f32>,
    world_age: f32
) -> f32 {
    if (r < CLOUDS_CUMULUS_RADIUS || r > CLOUDS_CUMULUS_TOP_RADIUS) {
        return 0.0;
    }
    let cov_uv = project_clouds_cumulus_coverage_map(pos);
    if (cov_uv.x < 0.0 || cov_uv.x > 1.0 || cov_uv.y < 0.0 || cov_uv.y > 1.0) {
        return 0.0;
    }
    let local_cov = textureSampleLevel(cloud_shadow_map, linear_sampler, cov_uv, 0.0).z;
    if (local_cov < EPS) {
        return 0.0;
    }
    return clouds_cumulus_finish_density(pos, r, local_cov, params, camera_xz, world_age, true);
}

fn clouds_cumulus_density_mapped(
    pos: vec3<f32>,
    params: CloudsParameters,
    camera_xz: vec2<f32>,
    world_age: f32
) -> f32 {
    return clouds_cumulus_density_mapped_r(pos, length(pos), params, camera_xz, world_age);
}

fn clouds_cumulus_optical_depth_mapped(
    ray_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    dither: f32,
    step_count: u32,
    params: CloudsParameters,
    camera_xz: vec2<f32>,
    world_age: f32
) -> f32 {
    let step_length = 0.1 * CLOUDS_CUMULUS_THICKNESS / f32(step_count);
    var ray_pos = ray_origin;
    var ray_step = vec4<f32>(ray_dir, 1.0) * step_length;
    var optical_depth = 0.0;

    for (var i: u32 = 0u; i < step_count; i = i + 1u) {
        ray_step *= 2.0;
        optical_depth += clouds_cumulus_density_mapped(
            ray_pos + ray_step.xyz * dither, params, camera_xz, world_age
        ) * ray_step.w;
        ray_pos += ray_step.xyz;
    }
    return optical_depth;
}

fn draw_cumulus_clouds(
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
    if (params.l0_coverage.y < EPS) {
        return clouds_not_hit();
    }

    let steps_h = select(CLOUDS_CUMULUS_PRIMARY_STEPS_H, CLOUDS_CUMULUS_PRIMARY_STEPS_H / 2u, is_sky_map);
    let steps_z = select(CLOUDS_CUMULUS_PRIMARY_STEPS_Z, CLOUDS_CUMULUS_PRIMARY_STEPS_Z / 2u, is_sky_map);
    let primary_steps = max(u32(mix(f32(steps_h), f32(steps_z), abs(ray_dir.y))), 1u);

    let r = length(air_viewer_pos);
    let dists = intersect_spherical_shell_ray(
        air_viewer_pos, ray_dir, CLOUDS_CUMULUS_RADIUS, CLOUDS_CUMULUS_TOP_RADIUS
    );
    let planet_hit = intersect_sphere_ray(air_viewer_pos, ray_dir, min(r - 10.0, PLANET_RADIUS)).y >= 0.0;
    let terrain_hit = distance_to_terrain >= 0.0 && r < CLOUDS_CUMULUS_RADIUS && distance_to_terrain < dists.x;
    if (dists.y < 0.0 || (planet_hit && r < CLOUDS_CUMULUS_RADIUS) || terrain_hit) {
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
    let sat_boost_amt = tm.w;
    let t_sr_ss = tw.x + tw.z;
    let camera_xz = frame.camera_position.xz;

    let moonlit = frame.sun_direction.y < -0.04;
    let ldir = select(frame.sun_direction, frame.moon_direction, moonlit);
    let cos_theta = dot(ray_dir, ldir);
    let bounced_light = 0.4 * ldir.y * RCP_PI;

    var scattering = vec2<f32>(0.0);
    var transmittance = 1.0;
    var distance_sum = 0.0;
    var distance_weight_sum = 0.0;
    let phase_single = clouds_phase_single(cos_theta);
    let scattering_falloff = 0.55
        * mix(lift(clamp01(params.l0_scattering_coeff / 0.1), 0.33), 1.0, cos_theta * 0.5 + 0.5);

    for (var i: u32 = 0u; i < primary_steps; i = i + 1u) {
        if (transmittance < MIN_TRANSMITTANCE) {
            break;
        }
        let ray_pos = ray_origin + ray_step * f32(i);
        let r_pos = length(ray_pos);
        var density = clouds_cumulus_density_mapped_r(ray_pos, r_pos, params, camera_xz, world_age);
        if (density < EPS) {
            continue;
        }

        let d_sample = distance(ray_origin, ray_pos);
        density *= smoothstep(1.0, 0.95, d_sample * rcp(MAX_RAY_LENGTH));
        density *= smoothstep(1.0, 0.9, length(ray_pos.xz) * rcp(0.5 * CLOUDS_CUMULUS_COVERAGE_MAP_SCALE));

        let alt_frac = (r_pos - CLOUDS_CUMULUS_RADIUS) * rcp(CLOUDS_CUMULUS_THICKNESS);
        let step_od = density * params.l0_extinction_coeff * step_length;
        let step_tr = exp(-step_od);
        let h = select(hash2_v3(fract(ray_pos)), vec2<f32>(0.0), is_sky_map);

        let light_od = clouds_cumulus_optical_depth_mapped(
            ray_pos, ldir, h.x, CLOUDS_CUMULUS_LIGHTING_STEPS, params, camera_xz, world_age
        );
        let sky_od = clouds_cumulus_optical_depth_mapped(
            ray_pos, vec3<f32>(0.0, 1.0, 0.0), h.y, CLOUDS_CUMULUS_AMBIENT_STEPS, params, camera_xz, world_age
        );
        let ground_od = mix(density, 1.0, clamp01(alt_frac * 2.0 - 1.0)) * alt_frac * CLOUDS_CUMULUS_THICKNESS;

        scattering += clouds_cumulus_scattering_pre(
            density, light_od, sky_od, ground_od, step_tr, cos_theta, bounced_light,
            phase_single, scattering_falloff, params
        ) * transmittance;

        transmittance *= step_tr;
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
    let apparent_dist = select(
        (distance_sum / distance_weight_sum) + distance(air_viewer_pos, ray_origin),
        1e6,
        distance_weight_sum == 0.0
    );
    return CloudsResult(vec4<f32>(clouds_scat, scattering.y), clouds_tr, apparent_dist);
}

fn clouds_early_exit(result: CloudsResult, r: f32, layer_radius: f32, params: CloudsParameters) -> bool {
    let has_congestus = clouds_cumulus_congestus && params.cumulus_congestus_blend > EPS;
    return result.transmittance < 1e-3 && r < layer_radius
        && (result.apparent_distance < CLOUDS_CONGESTUS_DISTANCE || !has_congestus);
}

fn draw_clouds(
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
    var result = clouds_not_hit();
    let r = length(air_viewer_pos);

    if (clouds_cumulus) {
        result = draw_cumulus_clouds(
            air_viewer_pos, ray_dir, clear_sky, distance_to_terrain, dither, is_sky_map,
            sun_color, moon_color, sky_color, params
        );
        if (clouds_early_exit(result, r, CLOUDS_CUMULUS_RADIUS, params)) {
            return result;
        }
    }

    if (clouds_altocumulus) {
        let result_ac = draw_altocumulus_clouds(
            air_viewer_pos, ray_dir, clear_sky, distance_to_terrain, dither, is_sky_map,
            sun_color, moon_color, sky_color, params
        );
        result = blend_cloud_layers(result, result_ac);
        if (clouds_early_exit(result, r, CLOUDS_ALTOCUMULUS_RADIUS, params)) {
            return result;
        }
    }

    if (clouds_cumulus_congestus && params.cumulus_congestus_blend > EPS) {
        let result_con = draw_cumulus_congestus_clouds(
            air_viewer_pos, ray_dir, clear_sky, distance_to_terrain, dither, is_sky_map,
            sun_color, moon_color, sky_color, params
        );
        let distance_fade = mix(
            1.0,
            result_con.transmittance,
            linear_step(0.75, 1.0, result.apparent_distance * rcp(CLOUDS_CONGESTUS_DISTANCE))
        );
        result.scattering *= distance_fade;
        result.transmittance += (1.0 - result.transmittance) * (1.0 - distance_fade);
        result.apparent_distance = mix(result_con.apparent_distance, result.apparent_distance, distance_fade);
        result = blend_cloud_layers(result, result_con);
        if (result.transmittance < 1e-3) {
            return result;
        }
    }

    if (clouds_cirrus) {
        let result_ci = draw_cirrus_clouds(
            air_viewer_pos, ray_dir, clear_sky, distance_to_terrain, dither,
            sun_color, moon_color, sky_color, params
        );
        result = blend_cloud_layers(result, result_ci);
        if (result.transmittance < 1e-3) {
            return result;
        }
    }

    if (clouds_noctilucent) {
        let result_nlc = draw_noctilucent_clouds(air_viewer_pos, ray_dir, clear_sky, sky_color, params);
        result.scattering = vec4<f32>(
            result.scattering.rgb + result_nlc.xyz * result.transmittance,
            result.scattering.w
        );
        result.transmittance *= result_nlc.w;
    }

    return result;
}

// --- Crepuscular Rays (exact 1:1 port of include/sky/crepuscular_rays.glsl) ---

fn draw_crepuscular_rays(
    ray_dir_world: vec3<f32>,
    is_terrain: bool,
    dither: f32,
    sun_color: vec3<f32>,
    moon_color: vec3<f32>,
    params: CloudsParameters
) -> vec4<f32> {
    if (!crepuscular_rays_on || blocky_clouds || params.crepuscular_rays_amount < EPS || is_terrain) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let max_ray_length = 4096.0 / (clouds_scale / 10.0);
    let volume_inner_radius = select(1.0, PLANET_RADIUS, SKY_GROUND);
    let volume_outer_radius = CLOUDS_CUMULUS_RADIUS + CLOUDS_CUMULUS_THICKNESS * 0.5;
    let extinction_coeff = 2.0 * dampen(params.crepuscular_rays_amount)
        * (50.0 * AIR_RAYLEIGH_COEFF + 400.0 * AIR_MIE_COEFF)
        * (clouds_scale / 10.0);

    let step_count = max(u32(mix(
        f32(CREPUSCULAR_RAYS_STEPS_HORIZON),
        f32(CREPUSCULAR_RAYS_STEPS_ZENITH),
        dampen(abs(ray_dir_world.y))
    )), 1u);

    let r = PLANET_RADIUS + frame.camera_position.y * clouds_scale;
    let dists = intersect_spherical_shell_mu(ray_dir_world.y, r, volume_inner_radius, volume_outer_radius)
        * rcp(clouds_scale);
    if (dists.y < 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let ray_length = clamp(dists.y - dists.x, 0.0, max_ray_length);
    let step_length = ray_length * rcp(f32(step_count));

    let ldir = frame.light_direction;
    let ray_dir_shadow = shadow_view_rotate(ray_dir_world, ldir, f32(sun_path_rotation));
    let ray_origin_shadow = ray_dir_shadow * dists.x;
    let ray_step_shadow = ray_dir_shadow * step_length;

    let ray_origin_world = vec3<f32>(0.0, PLANET_RADIUS, 0.0) + ray_dir_world * dists.x;
    let ray_step_planet = ray_dir_world * step_length;

    let step_optical_depth = extinction_coeff * step_length;
    let step_transmittance = exp(-step_optical_depth);

    var scattering = vec3<f32>(0.0);
    var transmittance = vec3<f32>(1.0);
    const UNDERGROUND_FADE_DIST: f32 = 100.0;
    const R_UNDER_SQ: f32 = (PLANET_RADIUS - UNDERGROUND_FADE_DIST) * (PLANET_RADIUS - UNDERGROUND_FADE_DIST);
    const R_PLANET_SQ: f32 = PLANET_RADIUS * PLANET_RADIUS;

    for (var i: u32 = 0u; i < step_count; i = i + 1u) {
        let step_f = f32(i) + dither;
        let ray_pos_planet = ray_origin_world + ray_step_planet * step_f;
        let ray_pos_shadow = ray_origin_shadow + ray_step_shadow * step_f;
        let d = step_length * step_f;

        let cs_uv = shadow_view_to_cloud_shadow_space(ray_pos_shadow);
        let cs_sample = textureSampleLevel(cloud_shadow_map, linear_sampler, cs_uv, 0.0).xy;
        let cloud_shadow = dot(cs_sample, vec2<f32>(0.5));
        let a = linear_step(R_UNDER_SQ, R_PLANET_SQ, length_squared3(ray_pos_planet));
        let b = 1.0 - exp2(-0.002 * d);

        scattering += cube(cloud_shadow) * transmittance * a * b;
        transmittance *= step_transmittance;
    }

    let tw = frame_state_buf[FS_TIME_WEIGHTS];
    let tm = frame_state_buf[FS_TIME_MISC];
    var lcol = SUNLIGHT_COLOR * atmosphere_transmittance(ldir.y, PLANET_RADIUS);
    lcol = atmosphere_post_processing(lcol, tm.w, frame.rain, atmosphere_sat_boost);
    lcol *= select(sun_color, moon_color, is_night_light(frame.light_direction, frame.sun_direction));

    let step_transmitted_fraction = (vec3<f32>(1.0) - step_transmittance) / max(step_optical_depth, vec3<f32>(EPS));
    let LoV = dot(ray_dir_world, ldir);
    let forwards = henyey_greenstein_phase(LoV, 0.5);
    let phase = mix(0.5, 1.5, tw.x + tw.z) * forwards + 0.5 * henyey_greenstein_phase(LoV, -0.2);

    scattering *= extinction_coeff * step_transmitted_fraction * lcol * step_length * params.crepuscular_rays_amount;
    scattering *= (6.0 * CREPUSCULAR_RAYS_INTENSITY) * phase;

    return vec4<f32>(scattering, 1.0);
}
