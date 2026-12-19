// RPhoton volumetric blocky clouds (1:1 port of Photon Shaders include/sky/blocky_clouds.glsl).
// Uses Horizon's packed noise.w cloud texture quantized onto a 256-cell Minecraft-scale grid
// with Photon's exact texture_soft edge rounding, 8-octave multiple scattering, and powder term.

const BLOCKY_CLOUDS_ALTITUDE: f32 = 192.0;
const BLOCKY_CLOUDS_THICKNESS: f32 = 13.0;
const BLOCKY_CLOUDS_ROUNDNESS: f32 = 0.28;
const BLOCKY_CLOUDS_SHARPNESS: f32 = 0.20;
const BLOCKY_CLOUDS_SIZE: f32 = 1.00;
const BLOCKY_CLOUDS_BRIGHTNESS: f32 = 1.00;
const BLOCKY_CLOUDS_BOTTOMLIGHT: f32 = 0.00;
const BLOCKY_CLOUDS_DENSITY: f32 = 1.00;
const BLOCKY_CLOUDS_PRIMARY_STEPS: u32 = 12u;
const BLOCKY_CLOUDS_LIGHTING_STEPS: u32 = 4u;
const BLOCKY_CLOUDS_WIND_SPEED: f32 = 0.33;
const BLOCKY_CLOUDS_CELL_SIZE: f32 = 5000.0 / 256.0; // exact Photon 256-texel clouds.png cell width

fn blocky_clouds_phase_single(cos_theta: f32) -> f32 {
    return 0.7 * klein_nishina_phase(cos_theta, 2600.0)
         + 0.3 * henyey_greenstein_phase(cos_theta, -0.2);
}

fn blocky_clouds_phase_multi(cos_theta: f32, g: vec3<f32>) -> f32 {
    return 0.65 * henyey_greenstein_phase(cos_theta, g.x)
         + 0.10 * henyey_greenstein_phase(cos_theta, g.y)
         + 0.25 * henyey_greenstein_phase(cos_theta, -g.z);
}

fn blocky_clouds_cell(cell_i: vec2<i32>) -> f32 {
    let uv = (vec2<f32>(cell_i) + vec2<f32>(0.5)) * (1.0 / 48.0);
    let n = textureSampleLevel(noise, noise_sampler, uv, 0.0).w;
    return step(0.51, n);
}

// 1:1 equivalent of Photon's texture_soft() over the quantized cloud cell grid
fn blocky_clouds_soft_pattern(world_xz: vec2<f32>, softness: f32) -> f32 {
    let grid = world_xz * rcp(BLOCKY_CLOUDS_SIZE * BLOCKY_CLOUDS_CELL_SIZE) - vec2<f32>(0.5);
    let i0 = vec2<i32>(floor(grid));
    let f = smoothstep(vec2<f32>(0.5 - softness), vec2<f32>(0.5 + softness), fract(grid));

    let s00 = blocky_clouds_cell(i0);
    let s10 = blocky_clouds_cell(i0 + vec2<i32>(1, 0));
    let s01 = blocky_clouds_cell(i0 + vec2<i32>(0, 1));
    let s11 = blocky_clouds_cell(i0 + vec2<i32>(1, 1));
    return mix(mix(s00, s10, f.x), mix(s01, s11, f.x), f.y);
}

fn blocky_clouds_density(world_pos: vec3<f32>, altitude_fraction: f32, world_age: f32) -> f32 {
    const ROUNDNESS: f32 = 0.5 * BLOCKY_CLOUDS_ROUNDNESS;
    const SHARPNESS: f32 = 0.5 * BLOCKY_CLOUDS_SHARPNESS;

    var xz = abs(world_pos.xz + vec2<f32>(3000.0));
    xz.x += BLOCKY_CLOUDS_WIND_SPEED * world_age;

    var density = blocky_clouds_soft_pattern(xz, ROUNDNESS);
    density *= linear_step(0.0, ROUNDNESS, altitude_fraction);
    density *= linear_step(0.0, ROUNDNESS, 1.0 - altitude_fraction);
    density = linear_step(SHARPNESS, 1.0 - SHARPNESS, density);
    return clamp01(density) * BLOCKY_CLOUDS_DENSITY;
}

fn blocky_clouds_optical_depth(
    ray_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    layer_altitude: f32,
    world_age: f32,
    dither: f32
) -> f32 {
    const STEP_GROWTH: f32 = 1.2;
    let step_length = BLOCKY_CLOUDS_THICKNESS / f32(BLOCKY_CLOUDS_LIGHTING_STEPS);

    var ray_pos = ray_origin;
    var ray_step = vec4<f32>(ray_dir, 1.0) * step_length;
    var optical_depth = 0.0;

    for (var i: u32 = 0u; i < BLOCKY_CLOUDS_LIGHTING_STEPS; i = i + 1u) {
        ray_step *= STEP_GROWTH;
        let wp = ray_pos + ray_step.xyz * dither;
        let alt_frac = clamp01((wp.y - layer_altitude) * rcp(BLOCKY_CLOUDS_THICKNESS));
        optical_depth += blocky_clouds_density(wp, alt_frac, world_age) * ray_step.w;
        ray_pos += ray_step.xyz;
    }
    return optical_depth;
}

fn blocky_clouds_scattering_terms(
    density: f32,
    ext_coeff: f32,
    light_optical_depth: f32,
    sky_optical_depth: f32,
    ground_optical_depth: f32,
    step_transmittance: f32,
    cos_theta: f32
) -> vec2<f32> {
    var scat = vec2<f32>(0.0);
    var scat_amt = ext_coeff;
    var ext_amt = ext_coeff;

    let powder = 5.0 * (1.0 - exp2(-8.0 * density));
    let scat_int = (1.0 - step_transmittance) * rcp(max(ext_coeff, EPS));

    var phase = blocky_clouds_phase_single(cos_theta);
    var phase_g = pow(vec3<f32>(0.6, 0.9, 0.3), vec3<f32>(1.0 + light_optical_depth));

    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        scat.x += scat_amt * exp(-ext_amt * light_optical_depth) * phase;
        scat.x += scat_amt * exp(-ext_amt * ground_optical_depth) * ISOTROPIC_PHASE * BLOCKY_CLOUDS_BOTTOMLIGHT;
        scat.y += scat_amt * exp(-ext_amt * sky_optical_depth) * ISOTROPIC_PHASE;

        scat_amt *= 0.5;
        ext_amt *= 0.5;
        phase_g *= 0.8;
        phase = blocky_clouds_phase_multi(cos_theta, phase_g);
    }
    return scat * (scat_int * powder);
}

fn raymarch_blocky_clouds(
    world_start_pos: vec3<f32>,
    world_dir: vec3<f32>,
    terrain_dist: f32,
    is_sky: bool,
    atmosphere: vec3<f32>,
    sun_col: vec3<f32>,
    moon_col: vec3<f32>,
    ambient_col: vec3<f32>,
    world_age: f32,
    dither: f32,
    lighting_dither: f32
) -> CloudsResult {
    const MAX_RAY_LENGTH: f32 = 512.0;
    const MIN_TRANSMITTANCE: f32 = 0.075;
    let layer_alt = BLOCKY_CLOUDS_ALTITUDE;
    let eye_y = world_start_pos.y;

    if (abs(world_dir.y) < 1e-5) {
        if (eye_y < layer_alt || eye_y > layer_alt + BLOCKY_CLOUDS_THICKNESS) {
            return clouds_not_hit();
        }
    }

    let safe_dy = select(world_dir.y, select(-1e-5, 1e-5, world_dir.y >= 0.0), abs(world_dir.y) < 1e-5);
    let dist_lower = (layer_alt - eye_y) / safe_dy;
    let dist_upper = (layer_alt + BLOCKY_CLOUDS_THICKNESS - eye_y) / safe_dy;

    var dist_start = 0.0;
    var dist_end = -1.0;
    if (eye_y < layer_alt) {
        dist_start = dist_lower;
        dist_end = select(dist_upper, -1.0, world_dir.y < 0.0);
    } else if (eye_y < layer_alt + BLOCKY_CLOUDS_THICKNESS) {
        dist_start = 0.0;
        dist_end = select(dist_upper, dist_lower, world_dir.y < 0.0);
    } else {
        dist_start = dist_upper;
        dist_end = select(-1.0, dist_lower, world_dir.y < 0.0);
    }

    if (dist_end < 0.0) {
        return clouds_not_hit();
    }

    var ray_length = select(terrain_dist, dist_end, is_sky);
    ray_length = clamp(ray_length - dist_start, 0.0, MAX_RAY_LENGTH);
    if (ray_length <= EPS) {
        return clouds_not_hit();
    }

    let step_length = ray_length * rcp(f32(BLOCKY_CLOUDS_PRIMARY_STEPS));
    let world_step = world_dir * step_length;
    var world_pos = world_start_pos + world_dir * (dist_start + step_length * dither);

    let ext_coeff = mix(0.66, 1.0, smoothstep(0.0, 0.3, abs(frame.sun_direction.y)));
    let moonlit = frame.sun_direction.y < -0.06;
    let light_dir = select(frame.sun_direction, frame.moon_direction, moonlit);
    var light_col = select(sun_col, moon_col, moonlit);
    light_col *= atmosphere_transmittance(light_dir.y, PLANET_RADIUS + 1e3);
    light_col *= 1.5 - 0.5 * smoothstep(0.0, 0.15, abs(frame.sun_direction.y));
    light_col *= 1.0 - frame.rain;

    let cos_theta = dot(world_dir, light_dir);

    var scattering = vec3<f32>(0.0);
    var ambient_scat = 0.0;
    var transmittance = 1.0;
    var dist_sum = 0.0;
    var dist_w_sum = 0.0;

    for (var i: u32 = 0u; i < BLOCKY_CLOUDS_PRIMARY_STEPS; i = i + 1u) {
        if (transmittance < MIN_TRANSMITTANCE) {
            break;
        }
        let alt_frac = (world_pos.y - layer_alt) * rcp(BLOCKY_CLOUDS_THICKNESS);
        let density = blocky_clouds_density(world_pos, alt_frac, world_age);
        if (density >= EPS) {
            let step_od = density * ext_coeff * step_length;
            let step_t = exp(-step_od);
            let light_od = blocky_clouds_optical_depth(world_pos, light_dir, layer_alt, world_age, lighting_dither);
            let ground_od = BLOCKY_CLOUDS_THICKNESS * alt_frac;
            let sky_od = BLOCKY_CLOUDS_THICKNESS * (1.0 - alt_frac);

            let terms = blocky_clouds_scattering_terms(
                density,
                ext_coeff,
                light_od,
                sky_od,
                ground_od,
                step_t,
                cos_theta
            );
            let alt_mul = transmittance * mix(0.8, 1.25, cubic_smooth(clamp01(alt_frac)));
            scattering += (light_col * terms.x + ambient_col * terms.y) * alt_mul;
            ambient_scat += terms.y * alt_mul;
            transmittance *= step_t;

            let d_sample = distance(world_start_pos, world_pos);
            dist_sum += d_sample * density;
            dist_w_sum += density;
        }
        world_pos += world_step;
    }

    if (dist_w_sum <= EPS) {
        return clouds_not_hit();
    }

    let apparent_dist = dist_sum / dist_w_sum;
    let dist_fade = exp(-0.002 * apparent_dist);
    let atmo_tint = mix(vec3<f32>(1.0, 0.66, 0.50), vec3<f32>(1.0), dist_fade);
    scattering *= dist_fade * atmo_tint * BLOCKY_CLOUDS_BRIGHTNESS;
    ambient_scat *= dist_fade * BLOCKY_CLOUDS_BRIGHTNESS;
    transmittance = mix(1.0, transmittance, dist_fade);

    // Exact Photon d4_deferred_shading.fsh:278-281 contrast & aerial blend
    let new_alpha = sqr(sqr(transmittance));
    scattering += atmosphere * (1.0 - new_alpha) * (transmittance - new_alpha);

    return CloudsResult(vec4<f32>(max0_3(scattering), max0(ambient_scat)), clamp01(new_alpha), apparent_dist);
}
