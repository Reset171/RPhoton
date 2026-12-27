// RPhoton surface materials, LabPBR normal/specular decoding, hardcoded materials 0..96,
// rain puddles, and directional lightmaps.
// Ported 1:1 from Photon Shaders: include/surface/material.glsl, rain_puddles.glsl,
// directional_lightmaps.glsl, and gbuffers_all_solid.fsh.

const SSR_ROUGHNESS_THRESHOLD: f32 = 2.0;

struct Material {
    albedo: vec3<f32>,
    emission: vec3<f32>,
    f0: vec3<f32>,
    f82: vec3<f32>,
    roughness: f32,
    sss_amount: f32,
    sheen_amount: f32,
    porosity: f32,
    ssr_multiplier: f32,
    is_metal: bool,
    is_hardcoded_metal: bool,
};

fn make_water_material() -> Material {
    return Material(
        vec3<f32>(0.0),
        vec3<f32>(0.0),
        vec3<f32>(0.02),
        vec3<f32>(0.0),
        0.002,
        1.0,
        0.0,
        0.0,
        1.0,
        false,
        false
    );
}

// LabPBR hardcoded metal F0 / F82 tables (Jessie LC) in var<private> for dynamic indexing
var<private> LABPBR_METAL_F0: array<vec3<f32>, 8> = array<vec3<f32>, 8>(
    vec3<f32>(0.78, 0.77, 0.74), // 230 Iron
    vec3<f32>(1.00, 0.90, 0.61), // 231 Gold
    vec3<f32>(1.00, 0.98, 1.00), // 232 Aluminum
    vec3<f32>(0.77, 0.80, 0.79), // 233 Chrome
    vec3<f32>(1.00, 0.89, 0.73), // 234 Copper
    vec3<f32>(0.79, 0.87, 0.85), // 235 Lead
    vec3<f32>(0.92, 0.90, 0.83), // 236 Platinum
    vec3<f32>(1.00, 1.00, 0.91)  // 237 Silver
);

var<private> LABPBR_METAL_F82: array<vec3<f32>, 8> = array<vec3<f32>, 8>(
    vec3<f32>(0.74, 0.76, 0.76),
    vec3<f32>(1.00, 0.93, 0.73),
    vec3<f32>(0.96, 0.97, 0.98),
    vec3<f32>(0.74, 0.79, 0.78),
    vec3<f32>(1.00, 0.90, 0.80),
    vec3<f32>(0.83, 0.80, 0.83),
    vec3<f32>(0.89, 0.87, 0.81),
    vec3<f32>(1.00, 1.00, 0.95)
);

// Decode LabPBR normal map (xy tangent normal, z material AO)
fn decode_labpbr_normal(normal_map: vec3<f32>) -> vec4<f32> {
    let n_xy = normal_map.xy * 2.0 - vec2<f32>(1.0);
    let n_z = sqrt(clamp01(1.0 - dot(n_xy, n_xy)));
    return vec4<f32>(n_xy, n_z, normal_map.z);
}

// Decode LabPBR specular map into Material (1:1 with Photon decode_specular_map)
fn decode_labpbr_specular(specular_map: vec4<f32>, mat_in: Material) -> Material {
    var m = mat_in;
    m.roughness = sqr(1.0 - specular_map.r);
    let emit_mask = select(0.0, 1.0, specular_map.a < 0.999);
    m.emission = max(m.emission, m.albedo * specular_map.a * emit_mask);

    if (specular_map.g < 229.5 / 255.0) {
        m.f0 = max(m.f0, vec3<f32>(specular_map.g));
        let has_sss = step(64.5 / 255.0, specular_map.b);
        m.sss_amount = max(
            m.sss_amount,
            linear_step(64.0 / 255.0, 1.0, specular_map.b * has_sss)
        );
        m.porosity = linear_step(
            0.0,
            64.0 / 255.0,
            max0(specular_map.b - specular_map.b * has_sss)
        );
    } else if (specular_map.g < 237.5 / 255.0) {
        let metal_id = clamp(u32(255.0 * specular_map.g) - 230u, 0u, 7u);
        m.f0 = LABPBR_METAL_F0[metal_id];
        m.f82 = LABPBR_METAL_F82[metal_id];
        m.is_metal = true;
        m.is_hardcoded_metal = true;
    } else {
        m.f0 = m.albedo;
        m.is_metal = true;
    }

    m.ssr_multiplier = step(
        0.01,
        m.f0.x - m.f0.x * m.roughness * SSR_ROUGHNESS_THRESHOLD
    );
    return m;
}

fn stem_edge_mask(xy: vec2<f32>, axis_normal: f32) -> f32 {
    let border = vec4<f32>(xy, vec2<f32>(1.0) - xy);
    let near_edge = any(border < vec4<f32>(rcp(16.0) - 1e-3));
    return mix(1.0, select(0.0, 1.0, near_edge), step(0.5, abs(axis_normal)));
}

// Pure material classification (1:1 with Photon include/surface/material.glsl lines 133-842)
fn material_from(
    albedo_srgb: vec3<f32>,
    material_mask: u32,
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    camera_pos: vec3<f32>,
    hc_spec: bool,
    hc_emit: bool,
    hc_sss: bool
) -> Material {
    let albedo_lin = srgb_eotf_inv(clamp01_3(albedo_srgb)) * REC709_TO_REC2020;

    var m = Material(
        albedo_lin,
        vec3<f32>(0.0),
        vec3<f32>(0.02),
        vec3<f32>(0.0),
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        false,
        false
    );

    // Fast path for the 95%+ common world materials (default terrain, foliage, leaves, glass)
    // skips rgb_to_hsl() and sqrt(m.albedo) while remaining bit-exact (rgb_to_hsl().z == max_of3).
    if (material_mask == 0u) {
        if (hc_spec) {
            let smoothness = 0.33 * smoothstep(0.2, 0.6, max_of3(albedo_srgb));
            m.roughness = sqr(1.0 - smoothness);
        }
        return m;
    }
    if (material_mask == 5u) {
        if (hc_spec) {
            let smoothness = 0.5 * smoothstep(0.16, 0.5, max_of3(albedo_srgb));
            m.roughness = sqr(1.0 - smoothness);
            m.sheen_amount = 0.5;
        }
        if (hc_sss) {
            m.sss_amount = 1.0;
        }
        return m;
    }
    if (material_mask <= 4u) {
        if (material_mask >= 2u && hc_sss) {
            m.sss_amount = 0.5;
            m.sheen_amount = 1.0;
        }
        return m;
    }
    if (material_mask >= 81u && material_mask < 98u) {
        if (hc_spec) {
            m.f0 = vec3<f32>(0.04);
            m.roughness = 0.1;
            m.ssr_multiplier = 1.0;
        }
        if (hc_sss) {
            m.sss_amount = 0.5;
        }
        return m;
    }

    let block_pos = fract(world_pos);
    let hsl = rgb_to_hsl(albedo_srgb);
    let albedo_sqrt = sqrt(max0_3(m.albedo));

    switch (material_mask) {
        case 0u: {
            if (hc_spec) {
                let smoothness = 0.33 * smoothstep(0.2, 0.6, hsl.z);
                m.roughness = sqr(1.0 - smoothness);
                m.f0 = vec3<f32>(0.02);
            }
        }
        case 1u: {} // Water
        case 2u, 3u, 4u: {
            if (hc_sss) {
                m.sss_amount = 0.5;
                m.sheen_amount = 1.0;
            }
        }
        case 5u: {
            if (hc_spec) {
                let smoothness = 0.5 * smoothstep(0.16, 0.5, hsl.z);
                m.roughness = sqr(1.0 - smoothness);
                m.f0 = vec3<f32>(0.02);
                m.sheen_amount = 0.5;
            }
            if (hc_sss) {
                m.sss_amount = 1.0;
            }
        }
        case 7u: {
            if (hc_spec) {
                let smoothness = 0.8 * linear_step(0.81, 0.96, hsl.z);
                m.roughness = sqr(1.0 - smoothness);
                m.f0 = vec3<f32>(0.02);
            }
        }
        case 8u: {
            if (hc_spec) {
                let smoothness = pow4(linear_step(0.4, 0.8, hsl.z)) * 0.6;
                m.roughness = sqr(1.0 - smoothness);
                m.f0 = vec3<f32>(0.02);
                m.ssr_multiplier = 1.0;
            }
            if (hc_sss) {
                m.sss_amount = 0.75;
            }
        }
        case 9u: {
            if (hc_spec) {
                let smoothness = 0.4 * linear_step(0.61, 0.85, hsl.z);
                m.roughness = sqr(1.0 - smoothness);
                m.f0 = vec3<f32>(0.02);
            }
        }
        case 10u: {
            if (hc_spec) {
                let smoothness = 0.5 * linear_step(0.4, 0.8, hsl.z);
                m.roughness = sqr(1.0 - smoothness);
                m.f0 = vec3<f32>(0.02);
            }
        }
        case 11u: {
            if (hc_spec) {
                let smoothness = linear_step(0.02, 0.4, hsl.z);
                m.roughness = sqr(1.0 - smoothness);
                m.f0 = vec3<f32>(0.02);
                m.ssr_multiplier = 1.0;
            }
        }
        case 12u, 18u: {
            if (hc_spec) {
                let smoothness = sqrt(linear_step(0.1, 0.9, hsl.z));
                m.roughness = max(sqr(1.0 - smoothness), 0.04);
                m.f0 = m.albedo;
                m.is_metal = true;
                m.ssr_multiplier = 1.0;
            }
        }
        case 13u: {
            if (hc_spec) {
                let smoothness = sqrt(linear_step(0.1, 0.9, hsl.z));
                m.roughness = max(sqr(1.0 - smoothness), 0.04);
                m.f0 = vec3<f32>(0.25);
                m.ssr_multiplier = 1.0;
            }
        }
        case 14u: {
            if (hc_sss) {
                m.sss_amount = 0.6;
            }
        }
        case 15u: {
            if (hc_sss) {
                m.sss_amount = 0.1;
            }
        }
        case 16u: {
            if (hc_emit) {
                m.emission = 0.25 * albedo_sqrt * pow4(hsl.z);
            }
        }
        case 17u: {
            if (hc_spec) {
                let smoothness = 0.4 * linear_step(0.61, 0.85, hsl.z);
                m.roughness = sqr(1.0 - smoothness);
                m.f0 = vec3<f32>(0.02);
                m.ssr_multiplier = 1.0;
            }
        }
        case 19u: {
            if (hc_emit) {
                let em = stem_edge_mask(block_pos.yz, normal.x);
                let blue = isolate_hue(hsl, 200.0, 60.0);
                m.emission = albedo_sqrt * hsl.y * blue * em;
            }
        }
        case 20u: {
            if (hc_emit) {
                let em = stem_edge_mask(block_pos.xz, normal.y);
                let blue = isolate_hue(hsl, 200.0, 60.0);
                m.emission = albedo_sqrt * hsl.y * blue * em;
            }
        }
        case 21u: {
            if (hc_emit) {
                let em = stem_edge_mask(block_pos.xy, normal.z);
                let blue = isolate_hue(hsl, 200.0, 60.0);
                m.emission = albedo_sqrt * hsl.y * blue * em;
            }
        }
        case 22u: {
            if (hc_emit) {
                let blue = isolate_hue(hsl, 200.0, 60.0);
                m.emission = albedo_sqrt * hsl.y * blue;
            }
        }
        case 23u: {
            if (hc_emit) {
                let em = stem_edge_mask(block_pos.yz, normal.x);
                m.emission = albedo_sqrt * linear_step(0.33, 0.5, hsl.z) * em;
            }
        }
        case 24u: {
            if (hc_emit) {
                let em = stem_edge_mask(block_pos.xz, normal.y);
                m.emission = albedo_sqrt * linear_step(0.33, 0.5, hsl.z) * em;
            }
        }
        case 25u: {
            if (hc_emit) {
                let em = stem_edge_mask(block_pos.xy, normal.z);
                m.emission = albedo_sqrt * linear_step(0.33, 0.5, hsl.z) * em;
            }
        }
        case 26u: {
            if (hc_emit) {
                m.emission = albedo_sqrt * linear_step(0.33, 0.5, hsl.z);
            }
        }
        case 27u, 28u: {
            if (hc_spec) {
                m.roughness = 0.5;
                m.f0 = vec3<f32>(0.01);
                m.ssr_multiplier = 1.0;
                let is_oxidized = step(
                    0.25,
                    max(isolate_hue(hsl, 120.0, 90.0), isolate_hue(hsl, 180.0, 60.0))
                );
                if (is_oxidized > 0.5) {
                    m.roughness = 0.7;
                    m.f0 = vec3<f32>(0.015);
                    m.ssr_multiplier = 1.0;
                }
            }
        }
        case 29u, 30u: {
            if (hc_spec) {
                let smoothness = 0.25 * linear_step(0.4, 0.8, hsl.z);
                m.roughness = max(sqr(1.0 - smoothness), 0.4);
                m.f0 = vec3<f32>(0.03);
            }
        }
        case 32u: {
            if (hc_emit) {
                m.emission = 1.00 * albedo_sqrt * (0.1 + 0.9 * cube(hsl.z));
            }
        }
        case 33u: {
            if (hc_emit) {
                m.emission = 0.66 * albedo_sqrt * linear_step(0.75, 0.9, hsl.z);
            }
        }
        case 34u: {
            if (hc_emit) {
                m.emission = 0.2 * albedo_sqrt * (0.1 + 0.9 * pow4(hsl.z));
            }
        }
        case 35u: {
            if (hc_emit) {
                m.emission = 0.85 * albedo_sqrt * hsl.z
                           * linear_step(0.4, 0.6, 0.2 * hsl.y + 0.55 * hsl.z);
            }
        }
        case 36u: {
            if (hc_emit) {
                m.emission = 0.85 * albedo_sqrt * linear_step(0.78, 0.85, hsl.z);
            }
        }
        case 37u: {
            if (hc_emit) {
                let blue = isolate_hue(hsl, 200.0, 30.0);
                m.emission = 0.8 * albedo_sqrt
                           * linear_step(0.47, 0.50, 0.2 * hsl.y + 0.5 * hsl.z + 0.1 * blue);
            }
        }
        case 38u: {
            if (hc_emit) {
                let ap1 = m.albedo * REC2020_TO_AP1_UNLIT;
                let l = 0.5 * (min_of3(ap1) + max_of3(ap1));
                let redness = ap1.r * rcp(max(ap1.g + ap1.b, EPS));
                m.emission = 0.33 * m.albedo * step(0.45, redness * l);
            }
        }
        case 39u: {
            if (hc_emit) {
                m.emission = 2.0 * albedo_sqrt
                           * (0.2 + 0.8 * isolate_hue(hsl, 30.0, 15.0))
                           * step(0.4, hsl.y) * hsl.z;
            }
        }
        case 40u: {
            if (hc_emit) {
                m.emission = 0.60 * albedo_sqrt * (0.1 + 0.9 * cube(hsl.z));
            }
        }
        case 41u: {
            if (hc_emit) {
                m.emission = 0.85 * albedo_sqrt * linear_step(0.77, 0.85, hsl.z);
            }
        }
        case 42u: {
            if (hc_emit) {
                m.emission = 0.80 * albedo_sqrt * step(0.73, 0.8 * hsl.z);
            }
        }
        case 43u: {
            if (hc_emit) {
                let blue = isolate_hue(hsl, 200.0, 30.0);
                m.emission = 0.66 * albedo_sqrt * linear_step(0.8, 1.0, blue + hsl.z);
            }
        }
        case 44u: {
            if (hc_emit) {
                m.emission = step(0.2, hsl.z) * albedo_sqrt
                           * step(max_of3(abs(block_pos - vec3<f32>(0.5))), 0.4);
            }
        }
        case 45u: {
            if (hc_emit) {
                m.emission = 0.33 * m.albedo * isolate_hue(hsl, 120.0, 50.0);
            }
        }
        case 46u: {
            if (hc_emit) {
                m.emission = 0.2 * m.albedo * isolate_hue(hsl, 200.0, 40.0)
                           * smoothstep(0.5, 0.7, hsl.z)
                           * (1.0 - linear_step(0.0, 20.0, distance(world_pos, camera_pos)));
            }
        }
        case 47u: {
            if (hc_emit) {
                m.emission = vec3<f32>(0.75) * isolate_hue(hsl, 310.0, 50.0);
            }
        }
        case 48u: {
            m.emission = 0.5 * albedo_sqrt * linear_step(0.5, 0.6, hsl.z);
        }
        case 49u: {
            if (hc_emit) {
                m.emission = 0.80 * albedo_sqrt * step(0.73, 0.1 * hsl.y + 0.7 * hsl.z);
            }
        }
        case 50u: {
            if (hc_emit) {
                m.emission = vec3<f32>(0.2) * pow4(clamp01(block_pos.y * 2.0));
            }
        }
        case 51u, 52u, 53u: {
            if (hc_emit) {
                m.emission = 0.40 * albedo_sqrt * (0.1 + 0.9 * cube(hsl.z));
            }
        }
        case 55u, 57u: {
            if (hc_emit) {
                m.emission = vec3<f32>(0.20) * (0.1 + 0.9 * hsl.z);
            }
        }
        case 56u: {
            if (hc_emit) {
                m.emission = 0.2 * m.albedo * isolate_hue(hsl, 200.0, 40.0)
                           * smoothstep(0.5, 0.7, hsl.z)
                           * (1.0 - linear_step(0.0, 20.0, distance(world_pos, camera_pos)));
                m.emission += vec3<f32>(0.20) * (0.1 + 0.9 * hsl.z)
                            * step(0.5, isolate_hue(hsl, 270.0, 50.0) + 0.55 * hsl.z);
            }
        }
        case 58u: {
            if (hc_emit) {
                m.emission = 0.33 * albedo_sqrt;
            }
        }
        case 59u: {
            if (hc_sss) {
                m.sss_amount = 0.5;
                m.sheen_amount = 1.0;
            }
            if (hc_emit) {
                m.emission = 0.9 * albedo_sqrt * step(0.5, hsl.y);
            }
        }
        case 60u: {
            if (hc_emit) {
                m.emission = 0.05 * albedo_sqrt;
            }
        }
        case 61u: {
            if (hc_emit) {
                let orange_yellow = max(
                    isolate_hue(hsl, 30.0, 15.0),
                    max(isolate_hue(hsl, 45.0, 15.0), isolate_hue(hsl, 60.0, 15.0))
                );
                if (orange_yellow > 0.5 && hsl.z > 0.65) {
                    m.emission = 0.85 * albedo_sqrt * linear_step(0.3, 0.7, hsl.z) * orange_yellow;
                }
            }
        }
        case 62u, 63u: {
            m.emission = vec3<f32>(1.0);
        }
        default: {}
    }

    return m;
}

fn resolve_sprite_material_id(mat_id: u32, flat_normal: vec3<f32>, block_emission: f32) -> u32 {
    if (mat_id == 20u) {
        if (abs(flat_normal.x) > 0.5) { return 19u; }
        if (abs(flat_normal.z) > 0.5) { return 21u; }
        return 20u;
    }
    if (mat_id == 24u) {
        if (abs(flat_normal.x) > 0.5) { return 23u; }
        if (abs(flat_normal.z) > 0.5) { return 25u; }
        return 24u;
    }
    if (mat_id == MAT_LIGHT_REDSTONE_ORE) {
        return select(0u, MAT_LIGHT_REDSTONE, block_emission > EPS);
    }
    return mat_id;
}

fn gate_shared_emitter_emission(mat_id: u32, block_emission: f32, emission_in: vec3<f32>) -> vec3<f32> {
    if (block_emission <= EPS
        && (mat_id == MAT_LIGHT_CANDLES
            || mat_id == MAT_LIGHT_SEA_PICKLE
            || mat_id == MAT_LIGHT_GLOWSTONE)) {
        return vec3<f32>(0.0);
    }
    return emission_in;
}

// --- Rain puddles (1:1 with Photon include/surface/rain_puddles.glsl) ---

fn get_ripple_height(coord: vec2<f32>, time_sec: f32) -> f32 {
    const RIPPLE_FREQ: f32 = 0.3;
    const RIPPLE_SPEED: f32 = 0.1;
    const RIPPLE_DIR_0: vec2<f32> = vec2<f32>(0.6, 0.8);
    const RIPPLE_DIR_1: vec2<f32> = vec2<f32>(-5.0 / 13.0, -12.0 / 13.0);

    let r1_n = textureSampleLevel(
        noise,
        noise_sampler,
        coord * RIPPLE_FREQ + RIPPLE_DIR_0 * (time_sec * RIPPLE_SPEED),
        0.0
    ).y;
    let r2_n = textureSampleLevel(
        noise,
        noise_sampler,
        coord * RIPPLE_FREQ + RIPPLE_DIR_1 * (time_sec * RIPPLE_SPEED),
        0.0
    ).y;
    return mix(r1_n, r2_n, 0.5);
}

fn get_puddle_noise(
    world_pos: vec3<f32>,
    flat_normal: vec3<f32>,
    light_levels: vec2<f32>,
    wetness_val: f32,
    may_rain: f32
) -> f32 {
    const PUDDLE_FREQ: f32 = 0.025;
    var puddle = textureSampleLevel(noise, noise_sampler, world_pos.xz * PUDDLE_FREQ, 0.0).w;
    puddle = linear_step(0.45, 0.55, puddle) * wetness_val * may_rain * step(0.99, flat_normal.y);
    puddle *= (1.0 - cube(light_levels.x)) * linear_step(14.0 / 15.0, 1.0, light_levels.y);
    return puddle;
}

fn apply_rain_puddles(
    world_pos: vec3<f32>,
    scene_pos: vec3<f32>,
    flat_normal: vec3<f32>,
    light_levels: vec2<f32>,
    material_mask: u32,
    wetness_val: f32,
    rain_str: f32,
    may_rain: f32,
    time_sec: f32,
    normal: ptr<function, vec3<f32>>,
    mat: ptr<function, Material>
) -> bool {
    if (!rain_puddles || wetness_val <= EPS || may_rain <= EPS || material_mask == MAT_LEAVES
        || flat_normal.y < 0.99 || light_levels.y < 14.0 / 15.0 || light_levels.x >= 1.0) {
        return false;
    }

    var puddle = get_puddle_noise(world_pos, flat_normal, light_levels, wetness_val, may_rain);
    if (puddle < EPS) {
        return false;
    }

    const PUDDLE_F0: f32 = 0.02;
    const PUDDLE_ROUGHNESS: f32 = 0.002;
    const PUDDLE_DARKENING: f32 = 0.33;
    const PUDDLE_DARKENING_POROUS: f32 = 0.67;

    (*mat).albedo *= 1.0 - PUDDLE_DARKENING_POROUS * (*mat).porosity * puddle;
    puddle *= 1.0 - (*mat).porosity;
    (*mat).albedo *= 1.0 - PUDDLE_DARKENING * puddle;

    (*mat).f0 = max((*mat).f0, mix((*mat).f0, vec3<f32>(PUDDLE_F0), puddle));
    (*mat).roughness = PUDDLE_ROUGHNESS;
    (*mat).ssr_multiplier = max((*mat).ssr_multiplier, puddle);

    const H: f32 = 0.1;
    let r0 = get_ripple_height(world_pos.xz, time_sec);
    let r1_h = get_ripple_height(world_pos.xz + vec2<f32>(H, 0.0), time_sec);
    let r2_h = get_ripple_height(world_pos.xz + vec2<f32>(0.0, H), time_sec);

    let view_fade = smoothstep(0.0, 0.1, abs(dot(flat_normal, normalize_safe3(scene_pos))));
    var ripple_xy = vec2<f32>(r1_h - r0, r2_h - r0) * (0.05 * view_fade);
    let ripple_n_local = normalize(vec3<f32>(ripple_xy.x, ripple_xy.y, H));
    let ripple_normal = vec3<f32>(ripple_n_local.x, ripple_n_local.z, ripple_n_local.y);

    var n = mix(*normal, flat_normal, puddle);
    n = mix(n, ripple_normal, puddle * rain_str);
    *normal = normalize_safe3(n);
    return true;
}
