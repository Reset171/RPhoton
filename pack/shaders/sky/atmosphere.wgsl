// RPhoton atmospheric scattering, transmittance, and dimension light/ambient colors.
// Ported 1:1 from Photon Shaders:
// - include/sky/atmosphere.glsl
// - include/lighting/colors/{light_color, weather_color, nether_color, end_color}.glsl

const SUNLIGHT_COLOR: vec3<f32> = vec3<f32>(1.051, 0.985, 0.940);

const SCATTERING_RES_X: i32 = 16;
const SCATTERING_RES_Y: i32 = 64;
const SCATTERING_RES_Z: i32 = 32;
const MIN_MU_S: f32 = -0.35;

// Atmosphere boundaries (meters)
const PLANET_RADIUS: f32 = 6371e3;
const ATMOSPHERE_INNER_RADIUS: f32 = PLANET_RADIUS - 1e3;
const ATMOSPHERE_OUTER_RADIUS: f32 = PLANET_RADIUS + 110e3;
const ATMOSPHERE_THICKNESS: f32 = ATMOSPHERE_OUTER_RADIUS - ATMOSPHERE_INNER_RADIUS;
const ATMOSPHERE_INNER_RADIUS_SQ: f32 = ATMOSPHERE_INNER_RADIUS * ATMOSPHERE_INNER_RADIUS;
const ATMOSPHERE_OUTER_RADIUS_SQ: f32 = ATMOSPHERE_OUTER_RADIUS * ATMOSPHERE_OUTER_RADIUS;

// Atmosphere coefficients (Rec. 709 transformed to Photon working Rec. 2020)
const AIR_MIE_ALBEDO: f32 = 0.9;
const AIR_MIE_ENERGY_PARAM: f32 = 3000.0;
const AIR_MIE_G: f32 = 0.77;
const AIR_SCALE_HEIGHTS: vec2<f32> = vec2<f32>(8.4e3, 1.25e3);

const AIR_RAYLEIGH_COEFF: vec3<f32> = vec3<f32>(8.059375432e-06, 1.671209429e-05, 4.080133294e-05) * REC709_TO_REC2020;
const AIR_MIE_COEFF: vec3<f32> = vec3<f32>(1.666442358e-06, 1.812685127e-06, 1.958927896e-06) * REC709_TO_REC2020;
const AIR_OZONE_COEFF: vec3<f32> = vec3<f32>(8.304280072e-07, 1.314911970e-06, 5.440679729e-08) * REC709_TO_REC2020;

const AIR_EXTINCTION_MAT: mat3x3<f32> = mat3x3<f32>(
    AIR_RAYLEIGH_COEFF,
    AIR_MIE_COEFF,
    AIR_OZONE_COEFF
);

fn cone_angle_to_solid_angle(theta: f32) -> f32 {
    return TAU * (1.0 - cos(theta));
}

fn effective_sun_angular_radius() -> f32 {
    return sun_angular_radius * DEGREE;
}

fn effective_moon_angular_radius() -> f32 {
    return moon_angular_radius * DEGREE;
}

fn atmosphere_mie_phase(nu: f32, use_klein_nishina: bool, moon_rad: f32) -> f32 {
    if (use_klein_nishina) {
        return klein_nishina_phase_area(nu, AIR_MIE_ENERGY_PARAM, moon_rad);
    }
    return henyey_greenstein_phase(nu, AIR_MIE_G);
}

fn atmosphere_mie_phase_sun(nu: f32, sun_rad: f32) -> vec3<f32> {
    let r = nvidia_phase_area(nu, 0.85, 1.0, sun_rad);
    let g = nvidia_phase_area(nu, 0.86, 1.0, sun_rad);
    let b = nvidia_phase_area(nu, 0.87, 1.0, sun_rad);
    return vec3<f32>(r, g, b) * 0.2;
}

fn atmosphere_mie_phase_moon(nu: f32, moon_phase: u32, moon_rad: f32) -> vec3<f32> {
    let moon_intensity = 1.02;
    var t = f32(moon_phase) / 4.0;
    t = select(t, 2.0 - t, t > 1.0);
    t = sqr(1.0 - t) * 0.04 + 0.96;

    let r = nvidia_phase_area(nu, 0.895 * t, 1.0, 2.0 * moon_rad);
    let g = nvidia_phase_area(nu, 0.900 * t, 1.0, 2.0 * moon_rad);
    let b = nvidia_phase_area(nu, 0.905 * t, 1.0, 2.0 * moon_rad);
    return vec3<f32>(r, g, b) * moon_intensity;
}

fn atmosphere_post_processing(
    atmosphere_in: vec3<f32>,
    sat_boost_amount: f32,
    rain_strength: f32,
    sat_boost_enabled: bool
) -> vec3<f32> {
    let boost_i = select(0.0, ATMOSPHERE_SAT_BOOST_INTENSITY, sat_boost_enabled);
    let desat_i = select(0.0, ATMOSPHERE_RAIN_DESAT_INTENSITY, ATMOSPHERE_RAIN_DESAT);
    let sat_factor = (1.0 + boost_i * sat_boost_amount) * (1.0 - rain_strength * desat_i);
    let lum = dot(atmosphere_in, LUMINANCE_REC2020);
    return mix(vec3<f32>(lum), atmosphere_in, sat_factor);
}

fn atmosphere_density(r: f32) -> vec3<f32> {
    const RCP_SH: vec2<f32> = vec2<f32>(1.0 / AIR_SCALE_HEIGHTS.x, 1.0 / AIR_SCALE_HEIGHTS.y);
    const SCALED_R: vec2<f32> = PLANET_RADIUS * RCP_SH;
    let rlh_mie = exp(r * -RCP_SH + SCALED_R);

    let alt_km = r * 1e-3 - (PLANET_RADIUS * 1e-3);
    let o1 = 12.5 * exp(rcp(8.0) * (0.0 - alt_km));
    let o2 = 30.0 * exp(rcp(80.0) * (18.0 - alt_km) * (alt_km - 18.0));
    let o3 = 75.0 * exp(rcp(50.0) * (23.5 - alt_km) * (alt_km - 23.5));
    let o4 = 50.0 * exp(rcp(150.0) * (30.0 - alt_km) * (alt_km - 30.0));
    let ozone = 7.428e-3 * (o1 + o2 + o3 + o4);
    return vec3<f32>(rlh_mie, ozone);
}

// Eric Bruneton / Spectrum-by-Zombye LUT coordinate mapping (exact 1:1)
fn atmosphere_scattering_uv(nu: f32, mu_in: f32, mu_s: f32) -> vec3<f32> {
    var mu = mu_in;
    let half_range_nu = sqrt(max0((1.0 - mu * mu) * (1.0 - mu_s * mu_s)));
    let nu_min = mu * mu_s - half_range_nu;
    let nu_max = mu * mu_s + half_range_nu;

    var u_nu = select((nu - nu_min) / (nu_max - nu_min), nu_min, nu_min == nu_max);
    u_nu = get_uv_from_unit_range(u_nu, SCATTERING_RES_X);

    if (mu > 0.0) {
        mu *= sqrt(sqrt(mu));
    }

    const R_P: f32 = PLANET_RADIUS;
    const H_LIM: f32 = sqrt(ATMOSPHERE_OUTER_RADIUS_SQ - ATMOSPHERE_INNER_RADIUS_SQ);
    const RHO: f32 = sqrt(max(PLANET_RADIUS * PLANET_RADIUS - ATMOSPHERE_INNER_RADIUS_SQ, 0.0));

    let rmu = R_P * mu;
    let disc = rmu * rmu - R_P * R_P + ATMOSPHERE_INNER_RADIUS_SQ;

    var u_mu: f32;
    if (mu < 0.0 && disc >= 0.0) {
        let d = -rmu - sqrt(max0(disc));
        let d_min = R_P - ATMOSPHERE_INNER_RADIUS;
        let d_max = RHO;
        u_mu = select((d - d_min) / (d_max - d_min), 0.0, d_max == d_min);
        u_mu = get_uv_from_unit_range(u_mu, SCATTERING_RES_Y / 2);
        u_mu = 0.5 - 0.5 * u_mu;
    } else {
        let d = -rmu + sqrt(max0(disc + H_LIM * H_LIM));
        let d_min = ATMOSPHERE_OUTER_RADIUS - R_P;
        let d_max = RHO + H_LIM;
        u_mu = (d - d_min) / (d_max - d_min);
        u_mu = get_uv_from_unit_range(u_mu, SCATTERING_RES_Y / 2);
        u_mu = 0.5 + 0.5 * u_mu;
    }

    let d_s = intersect_sphere_mu(mu_s, ATMOSPHERE_INNER_RADIUS, ATMOSPHERE_OUTER_RADIUS).y;
    let d_s_min = ATMOSPHERE_THICKNESS;
    let d_s_max = H_LIM;
    let a = (d_s - d_s_min) / (d_s_max - d_s_min);

    let d_big = intersect_sphere_mu(MIN_MU_S, ATMOSPHERE_INNER_RADIUS, ATMOSPHERE_OUTER_RADIUS).y;
    let a_big = (d_big - d_s_min) / (d_s_max - d_s_min);

    let u_mu_s = get_uv_from_unit_range(max0(1.0 - a / a_big) / (1.0 + a), SCATTERING_RES_Z);
    return vec3<f32>(u_nu, u_mu, u_mu_s);
}

// Chapman function & transmittance approximation (exact 1:1 with atmosphere.glsl)
fn chapman_function_approx(x: f32, cos_theta: f32) -> f32 {
    let c = sqrt(HALF_PI * x);
    if (cos_theta >= 0.0) {
        return c / ((c - 1.0) * cos_theta + 1.0);
    }
    let sin_theta = sqrt(clamp01(1.0 - sqr(cos_theta)));
    return c / ((c - 1.0) * cos_theta - 1.0) + 2.0 * c * exp(x - x * sin_theta) * sqrt(sin_theta);
}

fn atmosphere_transmittance(mu: f32, r: f32) -> vec3<f32> {
    if (intersect_sphere_mu(mu, max(r, PLANET_RADIUS + 10.0), PLANET_RADIUS).x >= 0.0) {
        return vec3<f32>(0.0);
    }
    const RCP_SH: vec2<f32> = vec2<f32>(1.0 / AIR_SCALE_HEIGHTS.x, 1.0 / AIR_SCALE_HEIGHTS.y);
    const SCALED_R: vec2<f32> = PLANET_RADIUS * RCP_SH;
    let density = exp(r * -RCP_SH + SCALED_R);

    var airmass = AIR_SCALE_HEIGHTS * density;
    airmass.x *= chapman_function_approx(r * RCP_SH.x, mu);
    airmass.y *= chapman_function_approx(r * RCP_SH.y, mu);

    return clamp01_3(exp(-(AIR_EXTINCTION_MAT * airmass.xyx)));
}

fn atmosphere_transmittance_pos(pos: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    let r = length(pos);
    let mu = dot(pos, dir) / max(r, 1.0);
    return atmosphere_transmittance(mu, r);
}

// --- Light & weather colors (exact 1:1 with Photon include/lighting/colors/*.glsl) ---

fn get_sun_exposure(sun_dir_y: f32, time_sunrise: f32, time_sunset: f32, sun_i_val: f32) -> f32 {
    let base_scale = 7.0 * sun_i_val;
    let blue_hour = linear_step(0.05, 1.0, exp(-190.0 * sqr(sun_dir_y + 0.09604)));
    let daytime_mul = 1.0 + 0.5 * (time_sunset + time_sunrise) + 40.0 * blue_hour;
    return base_scale * daytime_mul;
}

fn get_sun_tint(sun_dir_y: f32, time_sunrise: f32, time_sunset: f32) -> vec3<f32> {
    let blue_hour = linear_step(0.05, 1.0, exp(-190.0 * sqr(sun_dir_y + 0.09604)));
    var me_tint = vec3<f32>(1.05, 0.84, 0.93) * 1.2;
    me_tint = mix(vec3<f32>(1.0), me_tint, sqr(pulse(sun_dir_y, 0.17, 0.40)));
    var bh_tint = vec3<f32>(0.95, 0.80, 1.0);
    bh_tint = mix(vec3<f32>(1.0), bh_tint, blue_hour);
    let user_tint = from_srgb(vec3<f32>(1.0, 1.0, 1.0));
    return me_tint * bh_tint * user_tint;
}

fn get_moon_exposure(sun_dir_y: f32, moon_phase_br: f32, moon_i_val: f32) -> f32 {
    let base_scale = 0.66 * moon_i_val;
    let time_boost = 1.0 + 0.33 * rcp(clamp01(1.25 * max(-sun_dir_y, 0.1)));
    return base_scale * moon_phase_br * time_boost;
}

fn get_moon_tint() -> vec3<f32> {
    return from_srgb(vec3<f32>(0.75, 0.83, 1.00));
}

fn get_overworld_light_color(
    light_dir: vec3<f32>,
    sun_dir: vec3<f32>,
    day_time: f32,
    time_sunrise: f32,
    time_sunset: f32,
    sat_boost_amount: f32,
    rain_strength: f32,
    moon_phase_br: f32,
    sun_i_val: f32,
    moon_i_val: f32,
    sat_boost_enabled: bool
) -> vec3<f32> {
    var lc = SUNLIGHT_COLOR * atmosphere_transmittance(light_dir.y, PLANET_RADIUS);
    lc = atmosphere_post_processing(lc, sat_boost_amount, rain_strength, sat_boost_enabled);
    let sun_col = get_sun_exposure(sun_dir.y, time_sunrise, time_sunset, sun_i_val)
                * get_sun_tint(sun_dir.y, time_sunrise, time_sunset);
    let moon_col = get_moon_exposure(sun_dir.y, moon_phase_br, moon_i_val) * get_moon_tint();
    let is_night = select(0.0, 1.0, dot(light_dir, sun_dir) < 0.0);
    lc *= mix(sun_col, moon_col, is_night);
    lc *= clamp01(rcp(0.02) * light_dir.y);
    lc *= 1.0 - 0.25 * pulse(abs(light_dir.y), 0.15, 0.11);
    return lc;
}

fn get_skylight_boost(sun_dir_y: f32) -> f32 {
    let early_night = linear_step(0.05, 1.0, exp(-25.0 * sqr(sun_dir_y + 0.3)));
    return 1.0 + 0.5 * early_night;
}

fn get_weather_color(sun_dir_y: f32, may_snow: f32, may_sandstorm: f32) -> vec3<f32> {
    let s = smoothstep(-0.1, 0.5, sun_dir_y);
    let rain_col = mix(0.033, 0.66, s) * SUNLIGHT_COLOR * vec3<f32>(0.49, 0.65, 1.00);
    let snow_col = mix(0.060, 1.60, s) * SUNLIGHT_COLOR * vec3<f32>(0.49, 0.65, 1.00);
    let sand_col = mix(0.033, 0.66, s) * SUNLIGHT_COLOR * vec3<f32>(1.00, 0.83, 0.60);
    return mix(mix(rain_col, snow_col, may_snow), sand_col, may_sandstorm);
}

fn get_nether_ambient_color(fog_color_linear709: vec3<f32>, use_biome: bool, nether_i_val: f32) -> vec3<f32> {
    if (use_biome) {
        // Horizon API 0.2 decodes frame.fog_color with pow(c, 2.2); Photon uses srgb_eotf_inv(fogColor).
        // Recover gamma first so dark Nether fog matches Photon's sRGB linear segment 1:1.
        let fog_srgb = pow(clamp01_3(fog_color_linear709), vec3<f32>(1.0 / 2.2));
        var nc = srgb_eotf_inv(fog_srgb) * REC709_TO_REC2020;
        nc /= max(dot(nc, LUMINANCE_REC2020), EPS);
        nc = mix(vec3<f32>(1.0), nc, NETHER_S);
        return nc * (0.05 * nether_i_val);
    }
    return from_srgb(vec3<f32>(1.00, 0.25, 0.05)) * (0.1 * nether_i_val);
}

fn get_end_light_color() -> vec3<f32> {
    return from_srgb(vec3<f32>(1.00, 0.50, 0.25)) * END_LIGHT_I;
}

fn get_end_ambient_color() -> vec3<f32> {
    return from_srgb(vec3<f32>(0.75, 0.33, 1.00)) * END_AMBIENT_I;
}

// --- Pure aurora palette / amount, rainbow amount & Purkinje shift ---
// Placed here (no texture bindings) so bw0_init and post stages can share them cleanly.

var<private> AURORA_PALETTE_BOT: array<vec3<f32>, 13> = array<vec3<f32>, 13>(
    vec3<f32>(0.00, 1.00, 0.25),
    vec3<f32>(0.00, 1.00, 0.25),
    vec3<f32>(1.00, 0.00, 0.00),
    vec3<f32>(1.00, 0.25, 1.00),
    vec3<f32>(1.00, 0.50, 1.00),
    vec3<f32>(1.00, 0.50, 1.00),
    vec3<f32>(1.00, 0.10, 0.00),
    vec3<f32>(1.00, 1.00, 1.00),
    vec3<f32>(1.00, 1.00, 0.00),
    vec3<f32>(1.00, 0.25, 1.00),
    vec3<f32>(1.20, 0.84, 1.20),
    vec3<f32>(0.00, 1.00, 0.25),
    vec3<f32>(2.00, 0.80, 0.00)
);

var<private> AURORA_PALETTE_TOP: array<vec3<f32>, 13> = array<vec3<f32>, 13>(
    vec3<f32>(0.50, 0.70, 1.00),
    vec3<f32>(0.50, 0.70, 1.00),
    vec3<f32>(1.00, 0.50, 0.70),
    vec3<f32>(0.25, 0.25, 1.00),
    vec3<f32>(0.50, 0.70, 1.00),
    vec3<f32>(0.50, 0.70, 1.00),
    vec3<f32>(1.00, 1.00, 0.25),
    vec3<f32>(1.00, 0.00, 0.00),
    vec3<f32>(0.10, 0.50, 1.00),
    vec3<f32>(0.00, 1.00, 0.25),
    vec3<f32>(0.90, 0.30, 0.90),
    vec3<f32>(0.90, 0.30, 0.90),
    vec3<f32>(1.00, 0.50, 0.00)
);

fn get_aurora_color_bot(day_count: u32) -> vec3<f32> {
    let idx = lowbias32(day_count) % 13u;
    return AURORA_PALETTE_BOT[idx];
}

fn get_aurora_color_top(day_count: u32) -> vec3<f32> {
    let idx = lowbias32(day_count) % 13u;
    return AURORA_PALETTE_TOP[idx];
}

fn eval_aurora_mode(mode: u32, day_count: u32) -> f32 {
    if (mode == AURORA_NEVER) { return 0.0; }
    if (mode == AURORA_ALWAYS) { return 1.0; }
    return select(0.0, 1.0, (lowbias32(day_count) % 5u) == 1u);
}

fn get_aurora_amount(sun_dir_y: f32, day_count: u32, biome_may_snow: f32) -> f32 {
    let night = smoothstep(0.0, 0.2, -sun_dir_y);
    let a_norm = eval_aurora_mode(aurora_normal, day_count);
    let a_snow = eval_aurora_mode(aurora_snow, day_count);
    return night * mix(a_norm, a_snow, biome_may_snow);
}

fn get_rainbow_amount(wetness_val: f32, humidity: f32, rain_strength: f32) -> f32 {
    return max(wetness_val, 0.5 * linear_step(0.6, 1.0, humidity)) * (1.0 - rain_strength);
}

// Purkinje scotopic night shift (exact 1:1 with Photon include/misc/purkinje_shift.glsl)
fn purkinje_shift(
    rgb_in: vec3<f32>,
    light_levels: vec2<f32>,
    sun_dir_y: f32,
    eye_skylight: f32,
    is_overworld: bool
) -> vec3<f32> {
    if (!purkinje_shift_on || !is_overworld) {
        return rgb_in;
    }
    var p_int = 0.05 * PURKINJE_SHIFT_INTENSITY;
    p_int = p_int - p_int * smoothstep(-0.12, -0.06, sun_dir_y) * light_levels.y;
    p_int *= clamp01(1.0 - light_levels.x);
    p_int *= clamp01(0.3 + 0.7 * cube(max(light_levels.y, eye_skylight)));
    if (p_int < EPS) {
        return rgb_in;
    }

    const PURKINJE_TINT: vec3<f32> = vec3<f32>(0.5, 0.7, 1.0) * REC709_TO_REC2020;
    const ROD_RESPONSE: vec3<f32> = vec3<f32>(7.15e-5, 4.81e-1, 3.28e-1) * REC709_TO_REC2020;

    let xyz = rgb_in * REC2020_TO_XYZ;
    let denom = max(xyz.x, EPS);
    let scotopic = xyz * (1.33 * (1.0 + (xyz.y + xyz.z) / denom) - 1.68);
    let purkinje = max0(dot(ROD_RESPONSE, scotopic * XYZ_TO_REC2020));

    let shifted = mix(rgb_in, purkinje * PURKINJE_TINT, exp2(-rcp(p_int) * purkinje));
    return max0_3(shifted);
}
