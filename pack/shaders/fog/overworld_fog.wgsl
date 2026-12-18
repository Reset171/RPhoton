// RPhoton Overworld, Underwater & End fog math (pure functions, zero texture/buffer bindings).
// Ported 1:1 from Photon Shaders: include/weather/fog.glsl, include/fog/simple_fog.glsl,
// include/fog/overworld/{constants,parameters,analytic,raymarched}.glsl,
// include/fog/end_fog_vl.glsl, and program/shadow.fsh.

const AIR_FOG_MIN_STEPS: u32 = 8u;
const AIR_FOG_MAX_STEPS: u32 = 25u;
const AIR_FOG_STEP_GROWTH: f32 = 0.1;
const AIR_FOG_VOLUME_TOP: f32 = 320.0;
const AIR_FOG_RAYLEIGH_FALLOFF_START: f32 = 30.0;
const AIR_FOG_RAYLEIGH_FALLOFF_HALF_LIFE: f32 = 30.0;
const AIR_FOG_MIE_FALLOFF_START: f32 = 7.0;
const AIR_FOG_MIE_FALLOFF_HALF_LIFE: f32 = 7.0;

const WATER_ABSORPTION_RGB: vec3<f32> = vec3<f32>(0.39, 0.14, 0.07);
const WATER_SCATTERING_VAL: f32 = 0.01;
const WATER_ABSORPTION_UW_RGB: vec3<f32> = vec3<f32>(0.20, 0.08, 0.04);
const WATER_SCATTERING_UW_VAL: f32 = 0.03;

struct OverworldFogParameters {
    rayleigh_scattering_coeff: vec3<f32>,
    mie_scattering_coeff: vec3<f32>,
    mie_extinction_coeff: vec3<f32>,
};

struct FogResult {
    scattering: vec3<f32>,
    transmittance: vec3<f32>,
};

fn unpack_fog_parameters(r: vec4<f32>, ms: vec4<f32>, me: vec4<f32>) -> OverworldFogParameters {
    return OverworldFogParameters(r.xyz, ms.xyz, me.xyz);
}

// 1:1 with Photon include/weather/fog.glsl
fn compute_overworld_fog_parameters(
    w: Weather,
    bs: BiomeState,
    ts: TimeState,
    sun_dir_y: f32,
    rain_strength: f32,
    sandstorm_enabled: bool
) -> OverworldFogParameters {
    let rayleigh_normal = from_srgb(vec3<f32>(0.31, 0.67, 1.00)) * 0.0005;
    let rayleigh_rain = from_srgb(vec3<f32>(0.31, 0.67, 1.00)) * 0.0005;
    let rayleigh_arid = from_srgb(vec3<f32>(0.65, 0.80, 1.00)) * 0.0003;
    let rayleigh_snowy = from_srgb(vec3<f32>(0.50, 0.81, 1.00)) * 0.0010;
    let rayleigh_taiga = from_srgb(vec3<f32>(0.31, 0.85, 1.00)) * 0.0006;
    let rayleigh_jungle = from_srgb(vec3<f32>(0.40, 0.95, 1.00)) * 0.0013;
    let rayleigh_swamp = from_srgb(vec3<f32>(0.67, 1.00, 0.94)) * 0.0014;
    let rayleigh_pale_garden = from_srgb(vec3<f32>(0.90, 0.80, 1.00)) * 0.03;

    var rayleigh = rayleigh_normal * bs.temperate
        + rayleigh_arid * bs.arid
        + rayleigh_snowy * bs.snowy
        + rayleigh_taiga * bs.taiga
        + rayleigh_jungle * bs.jungle
        + rayleigh_swamp * bs.swamp
        + rayleigh_pale_garden * bs.pale_garden;

    rayleigh = mix(
        rayleigh * (1.0 + w.humidity * w.temperature),
        rayleigh_rain,
        rain_strength * bs.may_rain
    );

    let bh = linear_step(0.05, 1.0, exp(-190.0 * sqr(sun_dir_y + 0.07283)));
    var mie = 0.0070 * ts.sunrise
        + 0.0001 * ts.noon
        + 0.0050 * ts.sunset
        + 0.0050 * ts.midnight
        + 0.0020 * bh;

    mie = mix(
        mie + 8.0 * 0.0001 * sqr(clamp01(w.humidity * rcp(0.8))),
        0.030,
        rain_strength * bs.may_rain
    );
    mie = mix(mie, 0.015, rain_strength * bs.may_snow);

    let mie_albedo = mix(0.9, 0.5, rain_strength * bs.may_rain);
    var mie_scat = vec3<f32>(mie_albedo * mie);
    var mie_ext = vec3<f32>(mie);

    if (sandstorm_enabled) {
        const DS_DENSITY: f32 = 0.2;
        const DS_SCAT: f32 = 0.1;
        const DS_EXT: vec3<f32> = vec3<f32>(0.04, 0.054, 0.09);
        mie_scat += vec3<f32>(bs.desert_sandstorm * DS_SCAT);
        mie_ext += bs.desert_sandstorm * DS_EXT;
    }

    return OverworldFogParameters(rayleigh, mie_scat, mie_ext);
}

// 1:1 with Photon include/fog/overworld/analytic.glsl:9-29 (NaN-safe for horizontal rays)
fn air_fog_analytic_airmass(
    ray_origin_world: vec3<f32>,
    ray_dir_world: vec3<f32>,
    ray_length: f32,
    sea_level_val: f32,
    fog_intensity: f32
) -> vec2<f32> {
    let falloff_start = vec2<f32>(AIR_FOG_RAYLEIGH_FALLOFF_START, AIR_FOG_MIE_FALLOFF_START)
        + vec2<f32>(sea_level_val);
    let falloff_half_life = vec2<f32>(AIR_FOG_RAYLEIGH_FALLOFF_HALF_LIFE, AIR_FOG_MIE_FALLOFF_HALF_LIFE);

    let mul = -vec2<f32>(1.0) / falloff_half_life;
    let add = -mul * falloff_start;

    let a = ray_origin_world.y * mul + add;
    let dy = ray_dir_world.y;
    var airmass: vec2<f32>;
    if (abs(dy) < 1e-5) {
        airmass = clamp(vec2<f32>(ray_length) * exp2(min(a, vec2<f32>(16.0))), vec2<f32>(0.0), vec2<f32>(ray_length));
    } else {
        let p1 = exp2(clamp(ray_length * dy * mul + a, vec2<f32>(-40.0), vec2<f32>(40.0)));
        let p2 = exp2(clamp(a, vec2<f32>(-40.0), vec2<f32>(40.0)));
        airmass = clamp((p1 - p2) / (log(2.0) * mul * dy), vec2<f32>(0.0), vec2<f32>(ray_length));
    }
    return airmass * (0.5 * fog_intensity);
}

// 1:1 with Photon include/fog/overworld/analytic.glsl:31-109
fn air_fog_analytic(
    ray_origin_world: vec3<f32>,
    ray_end_world: vec3<f32>,
    is_sky: bool,
    skylight: f32,
    eye_skylight_val: f32,
    shadow_val: f32,
    far_dist: f32,
    fog_params: OverworldFogParameters,
    light_dir: vec3<f32>,
    sun_dir_y: f32,
    light_color: vec3<f32>,
    ambient_color: vec3<f32>,
    rain_strength: f32,
    blindness: f32,
    darkness: f32,
    sea_level_val: f32,
    fog_intensity: f32
) -> FogResult {
    let diff = ray_end_world - ray_origin_world;
    let raw_len = length(diff);
    let ray_dir = select(vec3<f32>(0.0, 1.0, 0.0), diff * rcp(raw_len), raw_len > EPS);
    let ray_length = select(raw_len, far_dist, is_sky);

    let airmass = air_fog_analytic_airmass(ray_origin_world, ray_dir, ray_length, sea_level_val, fog_intensity);
    let optical_depth = fog_params.rayleigh_scattering_coeff * airmass.x
        + fog_params.mie_extinction_coeff * airmass.y;
    let transmittance = exp(-optical_depth);
    let scat_int = (vec3<f32>(1.0) - transmittance) / max(optical_depth, vec3<f32>(EPS));

    let rayleigh_scat = scat_int * airmass.x * fog_params.rayleigh_scattering_coeff;
    let mie_scat = scat_int * airmass.y * fog_params.mie_scattering_coeff;

    let LoV = dot(ray_dir, light_dir);
    var scattering = 2.0 * (rayleigh_scat + mie_scat) * ISOTROPIC_PHASE * ambient_color;

    var scatter_amount = 1.0;
    var anisotropy = 1.0;
    let rain_fade = 1.0 - 0.9 * rain_strength;
    for (var i: i32 = 0; i < 4; i = i + 1) {
        let mie_phase = 0.7 * henyey_greenstein_phase(LoV, 0.5 * anisotropy)
            + 0.3 * henyey_greenstein_phase(LoV, -0.2 * anisotropy);
        scattering += scatter_amount
            * (rayleigh_scat * ISOTROPIC_PHASE + mie_scat * mie_phase)
            * light_color * rain_fade * shadow_val;
        scatter_amount *= 0.5;
        anisotropy *= 0.7;
    }

    scattering *= max(skylight, eye_skylight_val);
    scattering *= clamp01(1.0 - blindness - darkness);

    let evening_glow = 0.75 * linear_step(0.05, 1.0, exp(-300.0 * sqr(sun_dir_y + 0.02)));
    scattering += scattering * evening_glow;

    return FogResult(max0_3(scattering), max0_3(transmittance));
}

// 1:1 with Photon include/fog/overworld/raymarched.glsl:14-34
fn air_fog_density_raw(
    world_pos_y: f32,
    sea_level_val: f32,
    fog_intensity: f32,
    cloudy_noise_val: f32,
    use_cloudy_noise: bool
) -> vec2<f32> {
    let falloff_start = vec2<f32>(AIR_FOG_RAYLEIGH_FALLOFF_START, AIR_FOG_MIE_FALLOFF_START)
        + vec2<f32>(sea_level_val);
    let falloff_half_life = vec2<f32>(AIR_FOG_RAYLEIGH_FALLOFF_HALF_LIFE, AIR_FOG_MIE_FALLOFF_HALF_LIFE);

    let mul = -vec2<f32>(1.0) / falloff_half_life;
    let add = -mul * falloff_start;

    var density = exp2(min(world_pos_y * mul + add, vec2<f32>(0.0)));
    density *= linear_step(sea_level_val - 24.0, sea_level_val, world_pos_y);

    if (use_cloudy_noise) {
        density.y *= 4.0 * sqr(cloudy_noise_val);
    }

    return density * (0.5 * fog_intensity);
}

// 1:1 with Photon include/fog/simple_fog.glsl:174-199
fn water_base_absorption_coeff() -> vec3<f32> {
    return WATER_ABSORPTION_RGB * REC709_TO_REC2020;
}

fn water_underwater_absorption_coeff() -> vec3<f32> {
    return WATER_ABSORPTION_UW_RGB * REC709_TO_REC2020;
}

fn biome_water_coeff(biome_water_color_working: vec3<f32>, use_biome_color: bool) -> vec3<f32> {
    const DENSITY_SCALE: f32 = 0.15;
    const BIOME_CONTRIB: f32 = 0.33;
    const FOREST_ABS: vec3<f32> = vec3<f32>(0.3125161, 0.2574744, 0.0512020); // -0.15 * log(vec3(0.1245, 0.1797, 0.7108))

    let base_abs = water_base_absorption_coeff();
    if (!use_biome_color) {
        return base_abs;
    }
    let biome_abs = -DENSITY_SCALE * log(max0_3(biome_water_color_working) + vec3<f32>(EPS)) - FOREST_ABS;
    return max0_3(base_abs + biome_abs * BIOME_CONTRIB);
}

// 1:1 with Photon include/fog/simple_fog.glsl:202-241
fn water_fog_simple(
    light_col: vec3<f32>,
    ambient_col: vec3<f32>,
    absorption_coeff: vec3<f32>,
    light_levels: vec2<f32>,
    dist_in: f32,
    LoV: f32,
    sss_depth: f32,
    bl_i: f32
) -> FogResult {
    let skylight_factor = cube(light_levels.y);
    let scattering_coeff = vec3<f32>(WATER_SCATTERING_VAL);
    let extinction_coeff = max(scattering_coeff + absorption_coeff, vec3<f32>(EPS));

    let scat_albedo = scattering_coeff / extinction_coeff;
    let ms_factor = 0.84 * scat_albedo;
    let ms_energy = ms_factor / max(vec3<f32>(1.0) - ms_factor, vec3<f32>(EPS));

    let dist = max(dist_in, 2.0 - 1.0 * skylight_factor);

    let bl_col = from_srgb(vec3<f32>(1.00, 0.75, 0.63)) * bl_i;
    var light_ambient = ambient_col * light_levels.y;
    light_ambient += 1.41 * bl_col * 6.0 * sqr(light_levels.x);

    let transmittance = exp(-extinction_coeff * dist);

    var scattering = light_col * exp(-extinction_coeff * sss_depth) * smoothstep(0.0, 0.25, light_levels.y);
    scattering *= 0.7 * henyey_greenstein_phase(LoV, 0.4) + 0.3 * ISOTROPIC_PHASE;
    scattering += light_ambient * ISOTROPIC_PHASE;
    scattering *= (vec3<f32>(1.0) - transmittance) * scattering_coeff / extinction_coeff;
    scattering *= vec3<f32>(1.0) + ms_energy;

    return FogResult(max0_3(scattering), max0_3(transmittance));
}

// 1:1 with Photon include/fog/end_fog_vl.glsl:9-22
fn end_fog_density(world_pos_y: f32) -> f32 {
    const FALLOFF_START: f32 = 64.0;
    const FALLOFF_HALF_LIFE: f32 = 7.0;
    const MUL: f32 = -1.0 / FALLOFF_HALF_LIFE;
    const ADD: f32 = -MUL * FALLOFF_START;
    return exp2(min(world_pos_y * MUL + ADD, 0.0)) * linear_step(0.0, 64.0, world_pos_y);
}

// 1:1 with Photon program/shadow.fsh:77-85
fn refract_safe(incident: vec3<f32>, normal: vec3<f32>, eta: f32) -> vec3<f32> {
    let NoI = dot(normal, incident);
    let k = 1.0 - eta * eta * (1.0 - NoI * NoI);
    if (k < 0.0) {
        return vec3<f32>(0.0);
    }
    return eta * incident - (eta * NoI + sqrt(k)) * normal;
}
