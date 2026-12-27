// RPhoton planar cloud layers: Cirrus/Cirrocumulus & Noctilucent clouds.
// Note: Does NOT reference `cloud_shadow_map`, so `bw1_cloud_shadows` can include it cleanly.
// Ported 1:1 from Photon Shaders:
//   include/sky/clouds/{cirrus, noctilucent}.glsl

// ============================================================
//   Layer 2: Cirrus / Cirrocumulus
// ============================================================

fn clouds_cirrus_density(
    coord_in: vec2<f32>,
    altitude_fraction: f32,
    params: CloudsParameters,
    camera_xz: vec2<f32>,
    world_age: f32,
    day_factor: f32
) -> f32 {
    const wind_angle: f32 = CLOUDS_CIRRUS_WIND_ANGLE * DEGREE;
    const wind_vel: vec2<f32> = CLOUDS_CIRRUS_WIND_SPEED * vec2<f32>(cos(wind_angle), sin(wind_angle));
    let coord = coord_in + camera_xz * clouds_scale + wind_vel * world_age;

    let curl = curl2D(0.00002 * coord) * 0.5
        + curl2D(0.00004 * coord) * 0.25
        + curl2D(0.00008 * coord) * 0.125;
    let height_shaping = 1.0 - abs(1.0 - 2.0 * altitude_fraction);

    // Cirrus
    var density_cirrus = 0.7 * textureSampleLevel(
            noise,
            noise_sampler,
            (0.000001 / CLOUDS_CIRRUS_SIZE) * coord + (0.004 * CLOUDS_CIRRUS_CURL_STRENGTH) * curl,
            0.0
        ).x
        + 0.3 * textureSampleLevel(
            noise,
            noise_sampler,
            (0.000008 / CLOUDS_CIRRUS_SIZE) * coord + (0.008 * CLOUDS_CIRRUS_CURL_STRENGTH) * curl,
            0.0
        ).x;
    density_cirrus = linear_step(0.7 - params.cirrus_amount, 1.0, density_cirrus);

    if (density_cirrus > 0.0) {
        var detail_coord = coord;
        var detail_amp = 0.2;
        var detail_freq = 0.00002;
        var curl_str = 0.1 * CLOUDS_CIRRUS_CURL_STRENGTH;

        for (var i: i32 = 0; i < 4; i = i + 1) {
            let detail = textureSampleLevel(
                noise,
                noise_sampler,
                detail_coord * detail_freq + curl * curl_str,
                0.0
            ).x;
            density_cirrus -= detail * detail_amp;
            detail_amp *= 0.6;
            detail_freq *= 2.0;
            curl_str *= 4.0;
            detail_coord += 0.3 * wind_vel * world_age;
        }
    }

    density_cirrus = mix(1.0, 0.75, day_factor) * cube(max0(density_cirrus))
        * sqr(height_shaping) * CLOUDS_CIRRUS_DENSITY;

    // Cirrocumulus
    var density_cc = 0.0;
    if (params.cirrocumulus_amount > 0.0) {
        var cov = textureSampleLevel(
            noise,
            noise_sampler,
            (0.0000026 / CLOUDS_CIRROCUMULUS_SIZE) * coord + vec2<f32>(0.25),
            0.0
        ).w;
        cov = 5.0 * linear_step(0.25, 0.9, params.cirrocumulus_amount * cov);

        if (cov > 0.0) {
            density_cc = dampen(textureSampleLevel(
                noise,
                noise_sampler,
                (0.000025 * rcp(CLOUDS_CIRROCUMULUS_SIZE)) * coord
                    + (0.033 * CLOUDS_CIRROCUMULUS_CURL_STRENGTH) * curl,
                0.0
            ).w);
            density_cc = linear_step(1.0 - cov, 1.0, density_cc);

            if (density_cc > 0.0) {
                let curl_cc = curl2D(0.001 * coord);
                density_cc -= sqr(textureSampleLevel(
                    noise,
                    noise_sampler,
                    coord * 0.00005 + (0.003 * CLOUDS_CIRROCUMULUS_CURL_STRENGTH) * curl_cc,
                    0.0
                ).y) * (CLOUDS_CIRROCUMULUS_DETAIL_STRENGTH * 1.0);
                density_cc -= sqr(textureSampleLevel(
                    noise,
                    noise_sampler,
                    coord * 0.0002 + (0.007 * CLOUDS_CIRROCUMULUS_CURL_STRENGTH) * curl_cc,
                    0.0
                ).y) * (CLOUDS_CIRROCUMULUS_DETAIL_STRENGTH * 0.5);
                density_cc -= sqr(textureSampleLevel(
                    noise,
                    noise_sampler,
                    coord * 0.0008 + (0.03 * CLOUDS_CIRROCUMULUS_CURL_STRENGTH) * curl_cc,
                    0.0
                ).y) * (CLOUDS_CIRROCUMULUS_DETAIL_STRENGTH * 0.1);

                density_cc = max0(density_cc);
                density_cc = 0.25 * pow4(density_cc) * height_shaping * CLOUDS_CIRROCUMULUS_DENSITY;
            }
        }
    }

    return density_cirrus + density_cc;
}

fn clouds_cirrus_optical_depth(
    ray_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    dither: f32,
    params: CloudsParameters,
    camera_xz: vec2<f32>,
    world_age: f32,
    day_factor: f32
) -> f32 {
    const STEP_GROWTH: f32 = 1.5;
    const MAX_RAY_LEN: f32 = 1e3;

    let inner_sphere = intersect_sphere_ray(ray_origin, ray_dir, CLOUDS_CIRRUS_RADIUS - 0.5 * CLOUDS_CIRRUS_THICKNESS_OPT);
    let outer_sphere = intersect_sphere_ray(ray_origin, ray_dir, CLOUDS_CIRRUS_RADIUS + 0.5 * CLOUDS_CIRRUS_THICKNESS_OPT);
    let ray_length = min(select(outer_sphere.y, inner_sphere.x, inner_sphere.y >= 0.0), MAX_RAY_LEN);

    let step_coeff = (STEP_GROWTH - 1.0)
        / (pow(STEP_GROWTH, f32(CLOUDS_CIRRUS_LIGHTING_STEPS)) - 1.0) / STEP_GROWTH;
    let step_length = ray_length * step_coeff;

    var ray_pos = ray_origin;
    var ray_step = vec4<f32>(ray_dir, 1.0) * step_length;
    var optical_depth = 0.0;

    for (var i: u32 = 0u; i < CLOUDS_CIRRUS_LIGHTING_STEPS; i = i + 1u) {
        ray_step *= STEP_GROWTH;
        let dithered_pos = ray_pos + ray_step.xyz * dither;
        let r = length(dithered_pos);
        let alt_frac = (r - CLOUDS_CIRRUS_RADIUS) * rcp(CLOUDS_CIRRUS_THICKNESS_OPT) + 0.5;
        if (alt_frac >= 0.0 && alt_frac <= 1.0) {
            let sphere_pos = dithered_pos * (CLOUDS_CIRRUS_RADIUS / r);
            optical_depth += clouds_cirrus_density(
                sphere_pos.xz, alt_frac, params, camera_xz, world_age, day_factor
            ) * ray_step.w;
        }
        ray_pos += ray_step.xyz;
    }
    return optical_depth;
}

fn clouds_cirrus_scattering(
    density: f32,
    view_transmittance: f32,
    light_optical_depth: f32,
    cos_theta: f32,
    sun_dir_y: f32,
    params: CloudsParameters
) -> vec2<f32> {
    var scattering = vec2<f32>(0.0);
    var phase = clouds_phase_single(cos_theta);
    var phase_g = vec3<f32>(0.6, 0.9, 0.3);

    var powder_effect = 8.0 * (1.0 - exp(-40.0 * density));
    powder_effect = mix(powder_effect, 1.0, pow1d5(cos_theta * 0.5 + 0.5));

    var scatter_amount = CLOUDS_CIRRUS_SCATTERING_COEFF;
    var extinct_amount = CLOUDS_CIRRUS_EXTINCTION_COEFF * (
        1.0 + 0.5 * max0(
            smoothstep(0.0, 0.15, abs(sun_dir_y)) - smoothstep(0.5, 0.7, params.cirrus_amount)
        )
    );

    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        scattering.x += scatter_amount * exp(-extinct_amount * light_optical_depth) * phase * powder_effect;
        scattering.y += scatter_amount
            * exp(-0.33 * CLOUDS_CIRRUS_THICKNESS_OPT * extinct_amount * density) * ISOTROPIC_PHASE;
        if (i < 3u) {
            scatter_amount *= 0.5;
            extinct_amount *= 0.25;
            phase_g *= 0.5;
            powder_effect = mix(powder_effect, sqrt(powder_effect), 0.5);
            phase = clouds_phase_multi(cos_theta, phase_g);
        }
    }

    let scattering_integral = (1.0 - view_transmittance) / CLOUDS_CIRRUS_EXTINCTION_COEFF;
    return scattering * scattering_integral;
}

fn draw_cirrus_clouds(
    air_viewer_pos: vec3<f32>,
    ray_dir: vec3<f32>,
    clear_sky: vec3<f32>,
    distance_to_terrain: f32,
    dither: f32,
    sun_color: vec3<f32>,
    moon_color: vec3<f32>,
    sky_color: vec3<f32>,
    params: CloudsParameters
) -> CloudsResult {
    if (params.cirrus_amount < EPS && params.cirrocumulus_amount < EPS) {
        return clouds_not_hit();
    }

    let r = length(air_viewer_pos);
    let dists = intersect_sphere_ray(air_viewer_pos, ray_dir, CLOUDS_CIRRUS_RADIUS);
    let planet_hit = intersect_sphere_ray(air_viewer_pos, ray_dir, min(r - 10.0, PLANET_RADIUS)).y >= 0.0;
    let terrain_hit = distance_to_terrain >= 0.0 && r < CLOUDS_CIRRUS_RADIUS && distance_to_terrain < dists.y;
    if (dists.y < 0.0 || (planet_hit && r < CLOUDS_CIRRUS_RADIUS) || terrain_hit) {
        return clouds_not_hit();
    }

    let dist_to_sphere = select(dists.x, dists.y, r < CLOUDS_CIRRUS_RADIUS);
    let sphere_pos = air_viewer_pos + ray_dir * dist_to_sphere;

    let tw = frame_state_buf[FS_TIME_WEIGHTS];
    let tm = frame_state_buf[FS_TIME_MISC];
    let world_age = tm.x;
    let day_factor = tm.y;
    let sat_boost_amt = tm.w;
    let t_sr_ss = tw.x + tw.z;
    let camera_xz = frame.camera_position.xz;

    let moonlit = frame.sun_direction.y < -0.049;
    let ldir = select(frame.sun_direction, frame.moon_direction, moonlit);
    let cos_theta = dot(ray_dir, ldir);

    let density = clouds_cirrus_density(sphere_pos.xz, 0.5, params, camera_xz, world_age, day_factor);
    if (density < EPS) {
        return clouds_not_hit();
    }

    let light_od = clouds_cirrus_optical_depth(sphere_pos, ldir, dither, params, camera_xz, world_age, day_factor);
    let view_od = 0.5 * density * CLOUDS_CIRRUS_EXTINCTION_COEFF
        * CLOUDS_CIRRUS_THICKNESS_OPT * rcp(abs(ray_dir.y) + EPS);
    let view_tr = exp(-view_od);

    let scattering = clouds_cirrus_scattering(
        density, view_tr, light_od, cos_theta, frame.sun_direction.y, params
    );

    var lcol = SUNLIGHT_COLOR * atmosphere_transmittance_pos(sphere_pos, ldir);
    lcol = atmosphere_post_processing(lcol, sat_boost_amt, frame.rain, atmosphere_sat_boost);
    lcol *= select(sun_color, moon_color, moonlit);

    var clouds_scat = scattering.x * lcol + scattering.y * sky_color * 1.41;
    clouds_scat = clouds_aerial_perspective(
        clouds_scat, view_tr, air_viewer_pos, sphere_pos, ray_dir, clear_sky,
        sky_color, frame.rain, t_sr_ss
    );
    return CloudsResult(vec4<f32>(clouds_scat, scattering.y), view_tr, dist_to_sphere);
}

// ============================================================
//   Layer 3: Noctilucent Clouds
// ============================================================

fn clouds_noctilucent_density(coord_in: vec2<f32>, noctilucent_amount: f32) -> f32 {
    let coord = coord_in * 0.25;
    let curl = curl2D(0.00002 * coord) * 0.5
        + curl2D(0.00004 * coord) * 0.25
        + curl2D(0.00008 * coord) * 0.125;

    var density = dampen(textureSampleLevel(noise, noise_sampler, 0.000001 * coord + 0.02 * curl, 0.0).y);
    var detail_amp = 0.3;
    var detail_freq = 0.00001;
    var curl_str = 0.05;

    for (var i: i32 = 0; i < 4; i = i + 1) {
        let detail = textureSampleLevel(noise, noise_sampler, coord * detail_freq + curl * curl_str, 0.0).y;
        density += detail * detail_amp;
        detail_amp *= 0.5;
        detail_freq *= 1.5;
        curl_str *= 4.0;
    }

    var highlight = dampen(textureSampleLevel(noise, noise_sampler, 0.000004 * coord + 0.02 * curl, 0.0).y);
    highlight -= (1.0 - textureSampleLevel(noise, noise_sampler, 0.000014 * coord + 0.05 * curl, 0.0).y) * 0.15;
    density += 2.0 * pow8(max0(highlight));

    return sqr(max0(density)) * noctilucent_amount;
}

fn draw_noctilucent_clouds(
    air_viewer_pos: vec3<f32>,
    ray_dir: vec3<f32>,
    clear_sky: vec3<f32>,
    sky_color: vec3<f32>,
    params: CloudsParameters
) -> vec4<f32> {
    const NLC_COLOR: vec3<f32> = vec3<f32>(1.5, 2.0, 9.0) * 0.35;
    const PHASE_G: f32 = 0.8;
    const EXT_COEFF: f32 = 0.001;

    let visibility = pulse(frame.sun_direction.y, -0.10, 0.1);
    if (visibility < EPS || params.noctilucent_amount < EPS) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let r = length(air_viewer_pos);
    let dists = intersect_sphere_ray(air_viewer_pos, ray_dir, CLOUDS_NOCTILUCENT_RADIUS);
    let planet_hit = intersect_sphere_ray(air_viewer_pos, ray_dir, min(r - 10.0, PLANET_RADIUS)).y >= 0.0;
    if (dists.y < 0.0 || (planet_hit && r < CLOUDS_NOCTILUCENT_RADIUS)) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    // Matches upstream Photon noctilucent.glsl:82
    let dist_to_sphere = select(dists.x, dists.y, r < CLOUDS_CIRRUS_RADIUS);
    let sphere_pos = air_viewer_pos + ray_dir * dist_to_sphere;

    let density = clouds_noctilucent_density(sphere_pos.xz, params.noctilucent_amount);
    let transmittance = exp(-EXT_COEFF * density);
    let phase = henyey_greenstein_phase(dot(ray_dir, frame.sun_direction), PHASE_G);

    let tw = frame_state_buf[FS_TIME_WEIGHTS];
    var scattering = visibility * NLC_COLOR * density * phase;
    scattering = clouds_aerial_perspective(
        scattering, transmittance, air_viewer_pos, sphere_pos, ray_dir, clear_sky,
        sky_color, frame.rain, tw.x + tw.z
    );
    return vec4<f32>(scattering, transmittance);
}
