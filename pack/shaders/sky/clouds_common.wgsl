// RPhoton volumetric & planar clouds common constants, weather parameter solver,
// curl noise, single/multi-scattering phase functions, aerial perspective,
// local cumulus coverage map, and cloud shadow projection helpers.
// Ported 1:1 from Photon Shaders:
//   include/sky/clouds/{constants, parameters, common, coverage_map}.glsl
//   include/weather/clouds.glsl
//   include/lighting/cloud_shadows.glsl

// --- Cloud constants (1:1 with Photon settings.glsl & constants.glsl) ---

const CLOUDS_TEMPORAL_UPSCALING: i32 = 4;
const CLOUDS_AERIAL_PERSPECTIVE_BOOST_SCALE: f32 = 2.0; // float(1 << 1)
const CLOUDS_ACCUMULATION_LIMIT: f32 = 20.0;

// Layer 0: Cumulus / Stratocumulus / Stratus
const CLOUDS_CUMULUS_PRIMARY_STEPS_H: u32 = 40u;
const CLOUDS_CUMULUS_PRIMARY_STEPS_Z: u32 = 20u;
const CLOUDS_CUMULUS_LIGHTING_STEPS: u32 = 6u;
const CLOUDS_CUMULUS_AMBIENT_STEPS: u32 = 2u;
const CLOUDS_CUMULUS_ALTITUDE: f32 = 1200.0;
const CLOUDS_CUMULUS_THICKNESS_RATIO: f32 = 1.00;
const CLOUDS_CUMULUS_SIZE: f32 = 1.00;
const CLOUDS_CUMULUS_DETAIL_STRENGTH: f32 = 1.00;
const CLOUDS_CUMULUS_WIND_SPEED: f32 = 25.0;
const CLOUDS_CUMULUS_WIND_ANGLE: f32 = 30.0;

const CLOUDS_CUMULUS_RADIUS: f32 = PLANET_RADIUS + CLOUDS_CUMULUS_ALTITUDE;
const CLOUDS_CUMULUS_THICKNESS: f32 = CLOUDS_CUMULUS_ALTITUDE * CLOUDS_CUMULUS_THICKNESS_RATIO;
const CLOUDS_CUMULUS_TOP_RADIUS: f32 = CLOUDS_CUMULUS_RADIUS + CLOUDS_CUMULUS_THICKNESS;

// Layer 1: Altocumulus / Altostratus
const CLOUDS_ALTOCUMULUS_PRIMARY_STEPS_H: u32 = 12u;
const CLOUDS_ALTOCUMULUS_PRIMARY_STEPS_Z: u32 = 6u;
const CLOUDS_ALTOCUMULUS_LIGHTING_STEPS: u32 = 4u;
const CLOUDS_ALTOCUMULUS_AMBIENT_STEPS: u32 = 2u;
const CLOUDS_ALTOCUMULUS_ALTITUDE: f32 = 3200.0;
const CLOUDS_ALTOCUMULUS_THICKNESS_RATIO: f32 = 0.15;
const CLOUDS_ALTOCUMULUS_DENSITY: f32 = 0.10;
const CLOUDS_ALTOCUMULUS_COVERAGE: f32 = 1.00;
const CLOUDS_ALTOCUMULUS_SIZE: f32 = 1.00;
const CLOUDS_ALTOCUMULUS_DETAIL_STRENGTH: f32 = 1.50;
const CLOUDS_ALTOCUMULUS_WIND_SPEED: f32 = 25.0;
const CLOUDS_ALTOCUMULUS_WIND_ANGLE: f32 = 60.0;

const CLOUDS_ALTOCUMULUS_RADIUS: f32 = PLANET_RADIUS + CLOUDS_ALTOCUMULUS_ALTITUDE;
const CLOUDS_ALTOCUMULUS_THICKNESS: f32 = CLOUDS_ALTOCUMULUS_ALTITUDE * CLOUDS_ALTOCUMULUS_THICKNESS_RATIO;
const CLOUDS_ALTOCUMULUS_TOP_RADIUS: f32 = CLOUDS_ALTOCUMULUS_RADIUS + CLOUDS_ALTOCUMULUS_THICKNESS;

// Layer 1b: Distant Cumulus Congestus
const CLOUDS_CONGESTUS_PRIMARY_STEPS: u32 = 20u;
const CLOUDS_CONGESTUS_LIGHTING_STEPS: u32 = 6u;
const CLOUDS_CONGESTUS_AMBIENT_STEPS: u32 = 2u;
const CLOUDS_CONGESTUS_ALTITUDE: f32 = 400.0;
const CLOUDS_CONGESTUS_THICKNESS_RATIO: f32 = 32.00;
const CLOUDS_CONGESTUS_COVERAGE: f32 = 1.00;
const CLOUDS_CONGESTUS_SIZE: f32 = 1.00;
const CLOUDS_CONGESTUS_DETAIL_STRENGTH: f32 = 1.00;
const CLOUDS_CONGESTUS_RADIUS: f32 = PLANET_RADIUS + CLOUDS_CONGESTUS_ALTITUDE;
const CLOUDS_CONGESTUS_THICKNESS: f32 = CLOUDS_CONGESTUS_ALTITUDE * CLOUDS_CONGESTUS_THICKNESS_RATIO;
const CLOUDS_CONGESTUS_TOP_RADIUS: f32 = CLOUDS_CONGESTUS_RADIUS + CLOUDS_CONGESTUS_THICKNESS;
const CLOUDS_CONGESTUS_DISTANCE: f32 = 30000.0;
const CLOUDS_CONGESTUS_END_DISTANCE: f32 = 50000.0;
const CLOUDS_CONGESTUS_EXTINCTION_COEFF: f32 = 0.08;

// Layer 2: Planar Cirrus / Cirrocumulus
const CLOUDS_CIRRUS_LIGHTING_STEPS: u32 = 6u;
const CLOUDS_CIRRUS_ALTITUDE: f32 = 6000.0;
const CLOUDS_CIRRUS_DENSITY: f32 = 0.50;
const CLOUDS_CIRRUS_COVERAGE: f32 = 1.00;
const CLOUDS_CIRRUS_SIZE: f32 = 1.00;
const CLOUDS_CIRRUS_WIND_SPEED: f32 = 40.0;
const CLOUDS_CIRRUS_WIND_ANGLE: f32 = 90.0;
const CLOUDS_CIRRUS_CURL_STRENGTH: f32 = 0.80;
const CLOUDS_CIRRUS_THICKNESS_OPT: f32 = 1500.0;
const CLOUDS_CIRROCUMULUS_DENSITY: f32 = 1.00;
const CLOUDS_CIRROCUMULUS_COVERAGE: f32 = 1.00;
const CLOUDS_CIRROCUMULUS_SIZE: f32 = 1.00;
const CLOUDS_CIRROCUMULUS_DETAIL_STRENGTH: f32 = 1.00;
const CLOUDS_CIRROCUMULUS_CURL_STRENGTH: f32 = 1.00;

const CLOUDS_CIRRUS_RADIUS: f32 = PLANET_RADIUS + CLOUDS_CIRRUS_ALTITUDE;
const CLOUDS_CIRRUS_THICKNESS: f32 = CLOUDS_CIRRUS_ALTITUDE * CLOUDS_ALTOCUMULUS_THICKNESS_RATIO;
const CLOUDS_CIRRUS_EXTINCTION_COEFF: f32 = 0.15;
const CLOUDS_CIRRUS_SCATTERING_COEFF: f32 = CLOUDS_CIRRUS_EXTINCTION_COEFF;

// Layer 3: Noctilucent
const CLOUDS_NOCTILUCENT_ALTITUDE: f32 = 80000.0;
const CLOUDS_NOCTILUCENT_RADIUS: f32 = PLANET_RADIUS + CLOUDS_NOCTILUCENT_ALTITUDE;
const CLOUDS_NOCTILUCENT_INTENSITY: f32 = 1.00;
const CLOUDS_NOCTILUCENT_RARITY: f32 = 0.70;

// Coverage map & Cloud shadow map
const CLOUDS_CUMULUS_COVERAGE_MAP_SCALE: f32 = 1.5e5;
const CLOUDS_COVERAGE_MAP_DISTORTION: f32 = 0.8;
const CREPUSCULAR_RAYS_STEPS_HORIZON: u32 = 20u;
const CREPUSCULAR_RAYS_STEPS_ZENITH: u32 = 4u;

// --- Structs ---

struct CloudsParameters {
    cumulus_congestus_blend: f32,
    l0_coverage: vec2<f32>,
    l0_detail_weights: vec2<f32>,
    l0_edge_sharpening: vec2<f32>,
    l0_altitude_scale: f32,
    l0_cumulus_stratus_blend: f32,
    l0_extinction_coeff: f32,
    l0_scattering_coeff: f32,
    l0_shadow: f32,
    l1_coverage: vec2<f32>,
    l1_cumulus_stratus_blend: f32,
    cirrus_amount: f32,
    cirrocumulus_amount: f32,
    noctilucent_amount: f32,
    crepuscular_rays_amount: f32,
};

struct CloudsResult {
    scattering: vec4<f32>, // xyz = scattering, w = ambient scattering (lightning flash)
    transmittance: f32,
    apparent_distance: f32,
};

fn clouds_not_hit() -> CloudsResult {
    return CloudsResult(vec4<f32>(0.0), 1.0, 1e5);
}

// --- Weather -> CloudsParameters (exact 1:1 port of include/weather/clouds.glsl) ---

fn clouds_cumulus_congestus_blend_fn(weather: Weather, l0_coverage: vec2<f32>) -> f32 {
    let temperature_weight = linear_step(0.5, 1.0, weather.temperature);
    let humidity_weight = linear_step(0.3, 0.9, weather.humidity);
    let wind_weight = sqr(weather.wind);
    let l0_high_coverage = linear_step(0.45, 0.5, dot(l0_coverage, vec2<f32>(0.66, 0.33)));
    return clamp01(
        1.5 * dampen(dampen(temperature_weight * humidity_weight * wind_weight))
        * (1.0 - l0_high_coverage)
    );
}

fn clouds_l0_cumulus_stratus_blend_fn(weather: Weather) -> f32 {
    let temperature_weight = dampen(linear_step(0.5, 1.0, 1.0 - weather.temperature));
    let wind_weight = dampen(1.0 - weather.wind);
    return clamp01(temperature_weight * wind_weight);
}

fn clouds_l0_coverage_fn(weather: Weather) -> vec2<f32> {
    let temperature_weight = 1.0 - 0.15 * linear_step(0.6, 1.0, weather.temperature);
    let humidity_weight = 0.4 * weather.humidity + 0.5 * sqr(weather.humidity);
    let stratus_sheet = sqr(clouds_l0_cumulus_stratus_blend_fn(weather));
    let local_variation = vec2<f32>(-0.1, 1.0) * (0.1 + 0.1 * weather.wind);
    return clamp01_2(
        vec2<f32>(temperature_weight * humidity_weight) + local_variation
        + vec2<f32>(0.3 * stratus_sheet)
    ) * CLOUDS_CUMULUS_COVERAGE;
}

fn clouds_l0_detail_weights_fn(weather: Weather, cs_blend: f32) -> vec2<f32> {
    let wind_torn_factor = linear_step(0.66, 0.9, weather.wind) * (1.0 - cs_blend);
    return mix(
        vec2<f32>(0.33, 0.40) * (1.0 + 0.5 * wind_torn_factor),
        vec2<f32>(0.07, 0.10),
        vec2<f32>(sqr(cs_blend), cs_blend)
    ) * CLOUDS_CUMULUS_DETAIL_STRENGTH;
}

fn clouds_l0_edge_sharpening_fn(cs_blend: f32) -> vec2<f32> {
    return mix(vec2<f32>(3.0, 12.0), vec2<f32>(2.0, 7.0), sqr(cs_blend));
}

fn clouds_l0_altitude_scale_fn(coverage: vec2<f32>) -> f32 {
    let dynamic_thickness = mix(0.5, 1.0, smoothstep(0.4, 0.6, dot(coverage, vec2<f32>(0.25, 0.75))));
    return 0.8 * rcp(dynamic_thickness * CLOUDS_CUMULUS_THICKNESS);
}

fn clouds_l1_cumulus_stratus_blend_fn(weather: Weather) -> f32 {
    let temperature_weight = linear_step(0.5, 0.66, 1.0 - weather.temperature);
    return cubic_smooth(temperature_weight);
}

fn clouds_l1_coverage_fn(weather: Weather, cs_blend: f32) -> vec2<f32> {
    let coverage_ac = (linear_step(0.4, 1.0, weather.humidity) * 0.5 + 0.5)
        * linear_step(0.4, 0.66, weather.wind)
        * linear_step(1.0, 0.8, weather.temperature)
        * vec2<f32>(0.5, 1.5);
    let coverage_as = vec2<f32>(linear_step(0.25, 0.45, weather.wind * weather.humidity));
    return clamp01_2(mix(coverage_ac, coverage_as, cs_blend)) * CLOUDS_ALTOCUMULUS_COVERAGE;
}

fn clouds_cirrus_amount_fn(weather: Weather, rain: f32) -> f32 {
    let temperature_weight = 0.6
        - 0.4 * sqr(linear_step(0.5, 0.9, weather.temperature))
        + 0.4 * (1.0 - linear_step(0.0, 0.2, weather.temperature));
    let humidity_weight = 1.0 - 0.5 * linear_step(0.5, 0.75, weather.humidity);
    return clamp01(0.5 * temperature_weight * humidity_weight + 0.5 * rain) * CLOUDS_CIRRUS_COVERAGE;
}

fn clouds_cirrocumulus_amount_fn(weather: Weather) -> f32 {
    let temperature_weight = 1.0 - 0.3 * linear_step(0.5, 1.0, weather.temperature);
    let humidity_weight = 0.5 + 0.5 * linear_step(0.4, 1.0, weather.humidity);
    let wind_weight = pow1d5(weather.wind);
    return 0.8 * dampen(temperature_weight * humidity_weight * wind_weight)
        * CLOUDS_CIRROCUMULUS_COVERAGE;
}

fn clouds_noctilucent_amount_fn(day_count: u32) -> f32 {
    var intensity = hash1_f(fract(f32(day_count) * GOLDEN_RATIO));
    intensity = linear_step(CLOUDS_NOCTILUCENT_RARITY, 1.0, intensity);
    return dampen(intensity) * CLOUDS_NOCTILUCENT_INTENSITY;
}

fn compute_clouds_parameters(
    weather: Weather,
    sun_dir_y: f32,
    day_factor: f32,
    rain: f32,
    day_count: u32
) -> CloudsParameters {
    var p: CloudsParameters;

    p.l0_cumulus_stratus_blend = clouds_l0_cumulus_stratus_blend_fn(weather);
    p.l0_coverage = clouds_l0_coverage_fn(weather);
    p.l0_detail_weights = clouds_l0_detail_weights_fn(weather, p.l0_cumulus_stratus_blend);
    p.l0_edge_sharpening = clouds_l0_edge_sharpening_fn(p.l0_cumulus_stratus_blend);
    p.l0_altitude_scale = clouds_l0_altitude_scale_fn(p.l0_coverage);

    p.l1_cumulus_stratus_blend = clouds_l1_cumulus_stratus_blend_fn(weather);
    p.l1_coverage = clouds_l1_coverage_fn(weather, p.l1_cumulus_stratus_blend);

    p.cirrus_amount = clouds_cirrus_amount_fn(weather, rain);
    p.cirrocumulus_amount = clouds_cirrocumulus_amount_fn(weather);
    p.noctilucent_amount = clouds_noctilucent_amount_fn(day_count);
    p.cumulus_congestus_blend = clouds_cumulus_congestus_blend_fn(weather, p.l0_coverage);

    p.l0_shadow = linear_step(
        0.7,
        1.0,
        dot(p.l1_coverage, vec2<f32>(0.25, 0.75)) * (1.0 + p.l1_cumulus_stratus_blend)
    ) * dampen(day_factor);

    var ext = mix(0.05, 0.1, smoothstep(0.0, 0.3, abs(sun_dir_y)))
        * (1.0 - 0.33 * rain) * (1.0 - 0.6 * p.l0_shadow) * CLOUDS_CUMULUS_DENSITY;
    ext *= 1.0 - 0.4 * linear_step(
        0.8,
        1.0,
        p.l0_coverage.y - p.l0_coverage.y * p.l0_cumulus_stratus_blend
    );
    ext *= 1.0 - 0.5 * p.l0_cumulus_stratus_blend;
    p.l0_extinction_coeff = ext;
    p.l0_scattering_coeff = ext * mix(1.00, 0.66, rain);

    p.crepuscular_rays_amount = dampen(clamp01(2.0 * weather.humidity))
        * linear_step(
            0.45,
            0.7,
            (1.0 + 0.2 * sqr(p.l0_cumulus_stratus_blend))
                * dot(p.l0_coverage, vec2<f32>(0.66, 0.33))
            + 0.09 * p.l1_coverage.y
        );

    return p;
}

fn unpack_clouds_parameters(
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
    c3: vec4<f32>,
    c4: vec4<f32>
) -> CloudsParameters {
    var p: CloudsParameters;
    p.l0_coverage = c0.xy;
    p.l0_detail_weights = c0.zw;
    p.l0_edge_sharpening = c1.xy;
    p.l0_altitude_scale = c1.z;
    p.l0_cumulus_stratus_blend = c1.w;
    p.l0_extinction_coeff = c2.x;
    p.l0_scattering_coeff = c2.y;
    p.l0_shadow = c2.z;
    p.cumulus_congestus_blend = c2.w;
    p.l1_coverage = c3.xy;
    p.l1_cumulus_stratus_blend = c3.z;
    p.crepuscular_rays_amount = c3.w;
    p.cirrus_amount = c4.x;
    p.cirrocumulus_amount = c4.y;
    p.noctilucent_amount = c4.z;
    return p;
}

// --- Gradient / Curl noise & Phase / Powder / Aerial perspective (clouds/common.glsl) ---

fn perlin_gradient(coord: vec2<f32>) -> vec2<f32> {
    let i = floor(coord);
    let f = fract(coord);
    let u = f * f * f * (f * (f * 6.0 - vec2<f32>(15.0)) + vec2<f32>(10.0));
    let du = 30.0 * f * f * (f * (f - vec2<f32>(2.0)) + vec2<f32>(1.0));

    let g0 = hash2_v2(i + vec2<f32>(0.0, 0.0));
    let g1 = hash2_v2(i + vec2<f32>(1.0, 0.0));
    let g2 = hash2_v2(i + vec2<f32>(0.0, 1.0));
    let g3 = hash2_v2(i + vec2<f32>(1.0, 1.0));

    let v0 = dot(g0, f - vec2<f32>(0.0, 0.0));
    let v1 = dot(g1, f - vec2<f32>(1.0, 0.0));
    let v2 = dot(g2, f - vec2<f32>(0.0, 1.0));
    let v3 = dot(g3, f - vec2<f32>(1.0, 1.0));

    return g0 + u.x * (g1 - g0) + u.y * (g2 - g0) + u.x * u.y * (g0 - g1 - g2 + g3)
        + du * (u.yx * (v0 - v1 - v2 + v3) + vec2<f32>(v1, v2) - vec2<f32>(v0));
}

fn curl2D(coord: vec2<f32>) -> vec2<f32> {
    let g = perlin_gradient(coord);
    return vec2<f32>(g.y, -g.x);
}

fn clouds_phase_single(cos_theta: f32) -> f32 {
    let forwards_a = klein_nishina_phase(cos_theta, 2600.0);
    let forwards_b = henyey_greenstein_phase(cos_theta, 0.8);
    return 0.8 * max(forwards_a, forwards_b)
        + 0.2 * henyey_greenstein_phase(cos_theta, -0.2);
}

fn clouds_phase_multi(cos_theta: f32, g: vec3<f32>) -> f32 {
    return 0.65 * henyey_greenstein_phase(cos_theta, g.x)
        + 0.10 * henyey_greenstein_phase(cos_theta, g.y)
        + 0.25 * henyey_greenstein_phase(cos_theta, -g.z);
}

fn clouds_powder_effect(density: f32, cos_theta: f32) -> f32 {
    var powder = PI * density / (density + 0.15);
    powder = mix(powder, 1.0, 0.8 * sqr(cos_theta * 0.5 + 0.5));
    return powder;
}

fn clouds_aerial_perspective(
    clouds_scattering: vec3<f32>,
    clouds_transmittance: f32,
    ray_origin: vec3<f32>,
    ray_end_in: vec3<f32>,
    ray_dir: vec3<f32>,
    clear_sky_in: vec3<f32>,
    sky_color: vec3<f32>,
    rain: f32,
    time_sunrise_sunset: f32
) -> vec3<f32> {
    let ray_end = mix(ray_origin, ray_end_in, CLOUDS_AERIAL_PERSPECTIVE_BOOST_SCALE);
    var air_transmittance: vec3<f32>;
    if (length_squared3(ray_origin) < length_squared3(ray_end)) {
        let trans_0 = atmosphere_transmittance_pos(ray_origin, ray_dir);
        let trans_1 = atmosphere_transmittance_pos(ray_end, ray_dir);
        air_transmittance = clamp01_3(trans_0 / max(trans_1, vec3<f32>(1e-6)));
    } else {
        let trans_0 = atmosphere_transmittance_pos(ray_origin, -ray_dir);
        let trans_1 = atmosphere_transmittance_pos(ray_end, -ray_dir);
        air_transmittance = clamp01_3(trans_1 / max(trans_0, vec3<f32>(1e-6)));
    }

    let clear_sky = mix(
        clear_sky_in,
        sky_color * rcp(TAU),
        rain * mix(1.0, 0.9, time_sunrise_sunset)
    );
    air_transmittance = mix(air_transmittance, vec3<f32>(air_transmittance.x), 0.8 * rain);

    return mix((1.0 - clouds_transmittance) * clear_sky, clouds_scattering, air_transmittance);
}

fn blend_cloud_layers(old: CloudsResult, new_l: CloudsResult) -> CloudsResult {
    let new_in_front = new_l.apparent_distance < old.apparent_distance;
    let scattering_behind = select(new_l.scattering, old.scattering, new_in_front);
    let scattering_in_front = select(old.scattering, new_l.scattering, new_in_front);
    let transmittance_in_front = select(old.transmittance, new_l.transmittance, new_in_front);
    return CloudsResult(
        scattering_in_front + transmittance_in_front * scattering_behind,
        old.transmittance * new_l.transmittance,
        min(old.apparent_distance, new_l.apparent_distance)
    );
}

// --- Coverage map & Cloud shadow map projection helpers ---

fn clouds_cumulus_local_coverage(
    pos_in: vec2<f32>,
    params: CloudsParameters,
    camera_xz: vec2<f32>,
    world_age: f32
) -> f32 {
    const wind_angle: f32 = CLOUDS_CUMULUS_WIND_ANGLE * DEGREE;
    const wind_velocity: vec2<f32> = CLOUDS_CUMULUS_WIND_SPEED * vec2<f32>(cos(wind_angle), sin(wind_angle));
    let pos = pos_in + camera_xz * clouds_scale + wind_velocity * world_age;

    let p1 = (0.000002 / CLOUDS_CUMULUS_SIZE) * pos;
    let p2 = (0.000027 / CLOUDS_CUMULUS_SIZE) * pos;
    let n1 = textureSampleLevel(noise, noise_sampler, p1, 0.0).x;
    let n2 = textureSampleLevel(noise, noise_sampler, p2, 0.0).w;

    var coverage_cu = 0.0;
    var coverage_st = 0.0;

    if (params.l0_cumulus_stratus_blend < 1.0 - EPS) {
        let cov = mix(params.l0_coverage.x, params.l0_coverage.y, n1);
        coverage_cu = linear_step(1.0 - cov, 1.0, n2);
    }
    if (params.l0_cumulus_stratus_blend > EPS) {
        coverage_st = cubic_smooth(linear_step(
            0.9 - params.l0_coverage.x,
            1.0,
            2.0 * n1 * params.l0_coverage.y
        ));
        coverage_st = 0.5 * coverage_st + coverage_st * linear_step(0.3, 0.6, n2);
        coverage_st = coverage_st / (coverage_st + 1.0);
    }
    return mix(coverage_cu, coverage_st, params.l0_cumulus_stratus_blend);
}

fn project_clouds_cumulus_coverage_map(pos: vec3<f32>) -> vec2<f32> {
    var uv = pos.xz * rcp(0.5 * CLOUDS_CUMULUS_COVERAGE_MAP_SCALE);
    uv /= CLOUDS_COVERAGE_MAP_DISTORTION * length(uv) + (1.0 - CLOUDS_COVERAGE_MAP_DISTORTION);
    return uv * 0.5 + vec2<f32>(0.5);
}

fn render_clouds_cumulus_coverage_map(
    uv: vec2<f32>,
    params: CloudsParameters,
    camera_xz: vec2<f32>,
    world_age: f32
) -> f32 {
    var pos = uv * 2.0 - vec2<f32>(1.0);
    let denom = max(1.0 - length(pos) * CLOUDS_COVERAGE_MAP_DISTORTION, 1e-4);
    pos *= (1.0 - CLOUDS_COVERAGE_MAP_DISTORTION) / denom;
    pos *= 0.5 * CLOUDS_CUMULUS_COVERAGE_MAP_SCALE;
    return clouds_cumulus_local_coverage(pos, params, camera_xz, world_age);
}

fn cloud_shadow_extent() -> f32 {
    return 256.0 / (clouds_scale / 10.0);
}

fn shadow_view_to_cloud_shadow_space(shadow_view_pos: vec3<f32>) -> vec2<f32> {
    var p = shadow_view_pos.xy / cloud_shadow_extent();
    p /= 1.0 + length(p);
    return p * 0.5 + vec2<f32>(0.5);
}

fn project_cloud_shadow_map(scene_pos: vec3<f32>, light_dir: vec3<f32>) -> vec2<f32> {
    let sv = shadow_view_rotate(scene_pos, light_dir, f32(sun_path_rotation));
    return shadow_view_to_cloud_shadow_space(sv);
}

fn unproject_cloud_shadow_map(uv: vec2<f32>, light_dir: vec3<f32>) -> vec3<f32> {
    var p = uv * 2.0 - vec2<f32>(1.0);
    let denom = max(1.0 - length(p), 1e-4);
    p /= denom;
    let sv = vec3<f32>(p * cloud_shadow_extent(), 1.0);
    return shadow_view_rotate_inv(sv, light_dir, f32(sun_path_rotation));
}
