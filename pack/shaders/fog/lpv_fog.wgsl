// RPhoton colored blocklight volumetric fog (LPV VL).
// Ported from Photon Shaders include/fog/lpv_fog.glsl using Horizon API 0.2's RT spatial light grid
// (`ray_lights_near` / `ray_light_at` / `ray_light`, since `block_light_color` is unavailable in [[post]]).

const LPV_VL_STEPS: u32 = 16u;
const LPV_VL_STEP_RATIO: f32 = 1.12;
const LPV_VL_MAX_DISTANCE: f32 = 64.0;
const LPV_VL_INTENSITY_OVERWORLD: f32 = 1.0;
const LPV_VL_INTENSITY_UNDERGROUND: f32 = 1.0;
const LPV_VL_INTENSITY_NETHER: f32 = 1.0;
const LPV_VL_INTENSITY_END: f32 = 1.0;

struct LpvFogCoeff {
    scattering: vec3<f32>,
    extinction: vec3<f32>,
};

fn lpv_fog_overworld_density(world_y: f32) -> vec2<f32> {
    let mul = -vec2<f32>(1.0 / AIR_FOG_RAYLEIGH_FALLOFF_HALF_LIFE, 1.0 / AIR_FOG_MIE_FALLOFF_HALF_LIFE);
    let start = vec2<f32>(AIR_FOG_RAYLEIGH_FALLOFF_START, AIR_FOG_MIE_FALLOFF_START);
    let add = -mul * start;
    var dens = exp2(min(vec2<f32>(world_y) * mul + add, vec2<f32>(0.0)));
    dens *= linear_step(sea_level - 24.0, sea_level, world_y);
    return dens * (0.5 * overworld_fog_intensity);
}

fn lpv_fog_coefficients(
    world_pos: vec3<f32>,
    fog_params: OverworldFogParameters,
    ambient_col: vec3<f32>
) -> LpvFogCoeff {
    if (frame.eye_in == 1u) {
        const DENS_MUL: f32 = 8.0;
        let abs_c = DENS_MUL * water_underwater_absorption_coeff();
        let scat_c = vec3<f32>(DENS_MUL * WATER_SCATTERING_UW_VAL);
        return LpvFogCoeff(scat_c, abs_c + scat_c);
    }

    if (frame.dimension == -1) {
        let dens = 0.05 * LPV_VL_INTENSITY_NETHER;
        return LpvFogCoeff(vec3<f32>(dens), dens * exp2(-4.0 * ambient_col));
    }

    if (frame.dimension == 1) {
        let dens = 0.06 * LPV_VL_INTENSITY_END;
        return LpvFogCoeff(vec3<f32>(dens), dens * exp2(-4.0 * ambient_col));
    }

    // Overworld surface + underground fade (1:1 with Photon lpv_fog.glsl:50-88)
    const OW_SCALE: f32 = 8.0 * LPV_VL_INTENSITY_OVERWORLD;
    const OW_MIN_EXT: vec3<f32> = vec3<f32>(0.001);
    const UG_EXT: vec3<f32> = vec3<f32>(0.025 * LPV_VL_INTENSITY_UNDERGROUND);
    const UG_SCAT: vec3<f32> = UG_EXT * 0.95;

    let dens = lpv_fog_overworld_density(world_pos.y);
    var scat = fog_params.rayleigh_scattering_coeff * dens.x
             + fog_params.mie_scattering_coeff * dens.y;
    var ext = fog_params.rayleigh_scattering_coeff * dens.x
            + fog_params.mie_extinction_coeff * dens.y;

    let ug_fac = linear_step(sea_level, sea_level - 20.0, world_pos.y);
    scat = mix(max(scat, OW_MIN_EXT) * OW_SCALE, UG_SCAT, ug_fac);
    ext = mix(max(ext, OW_MIN_EXT) * OW_SCALE, UG_EXT, ug_fac);
    return LpvFogCoeff(scat, ext);
}

fn lpv_fog_sample_rt_lights(scene_pos: vec3<f32>) -> vec3<f32> {
    let cell_range = ray_lights_near(scene_pos);
    let count = min(cell_range.y, 12u);
    if (count == 0u) {
        return vec3<f32>(0.0);
    }
    var acc = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let li = ray_light_at(cell_range.x + i);
        let rl = ray_light(li);
        if (rl.level <= 0.0) {
            continue;
        }
        let dvec = rl.position - scene_pos;
        let d2 = dot(dvec, dvec);
        let dist = sqrt(max(d2, EPS));
        if (dist >= rl.level) {
            continue;
        }
        let lin = clamp01(1.0 - dist / rl.level);
        // Match Photon flood-fill LPV propagation falloff (scaled by blocklight_i)
        let att = (lin * lin) / (1.0 + 0.06 * d2);
        acc += rec709_to_working(max0_3(rl.color)) * (att * 3.0 * blocklight_i);
    }
    return acc;
}

fn get_lpv_fog_scattering(
    world_start: vec3<f32>,
    world_end: vec3<f32>,
    dither: f32,
    fog_params: OverworldFogParameters,
    ambient_col: vec3<f32>
) -> vec3<f32> {
    if (!lpv_vl_on || !rt_enabled || frame.has_ray_tracing == 0u) {
        return vec3<f32>(0.0);
    }

    let diff = world_end - world_start;
    let len_sq = length_squared3(diff);
    if (len_sq <= EPS) {
        return vec3<f32>(0.0);
    }
    let norm = inverseSqrt(len_sq);
    let world_dir = diff * norm;
    let ray_length = min(len_sq * norm, LPV_VL_MAX_DISTANCE);
    if (ray_length <= EPS) {
        return vec3<f32>(0.0);
    }

    // Geometric sample distribution (1:1 with Photon lpv_fog.glsl:127-131)
    let init_scale = (LPV_VL_STEP_RATIO - 1.0)
        / (pow(LPV_VL_STEP_RATIO, f32(LPV_VL_STEPS)) - 1.0);
    var step_length = ray_length * init_scale;
    var ray_pos = world_start;

    var inscattered = vec3<f32>(0.0);
    var transmittance = vec3<f32>(1.0);

    for (var i: u32 = 0u; i < LPV_VL_STEPS; i = i + 1u) {
        let sample_world = ray_pos + world_dir * (dither * step_length);
        let sample_scene = sample_world - frame.camera_position;

        let dist_fac = 0.1 + 0.9 * clamp01(length_squared3(sample_scene) * (1.0 / (32.0 * 32.0)));
        let raw_light = lpv_fog_sample_rt_lights(sample_scene);
        if (max_of3(raw_light) > EPS) {
            var light = sqrt(max0_3(raw_light));
            light *= sqrt(sqrt(light));
            let coeff = lpv_fog_coefficients(sample_world, fog_params, ambient_col);
            let scale = step_length * dist_fac;
            let c_scat = coeff.scattering * scale;
            let c_ext = coeff.extinction * scale;

            let step_t = exp(-c_ext);
            let step_tf = (vec3<f32>(1.0) - step_t) / max(c_ext, vec3<f32>(EPS));
            inscattered += light * (step_tf * transmittance) * c_scat;
            transmittance *= step_t;
        }

        ray_pos += world_dir * step_length;
        step_length *= LPV_VL_STEP_RATIO;
    }

    return max0_3(inscattered) * ISOTROPIC_PHASE * clamp01(1.0 - frame.blindness - frame.darkness_factor);
}
