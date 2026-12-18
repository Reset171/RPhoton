// RPhoton soft shadows (PCSS / VPS / Vogel-disk PCF), colored translucent shadows,
// cloud shadows, and lightmap shadow fallbacks.
// Ported 1:1 from Photon Shaders: include/lighting/shadows/{common,distortion,pcss}.glsl
// and include/lighting/cloud_shadows.glsl.

const SHADOW_PCF_STEPS_MIN: i32 = 6;
const SHADOW_PCF_STEPS_MAX: i32 = 12;
const SHADOW_PCF_STEPS_SCALE: f32 = 1.0;
const SHADOW_BLOCKER_SEARCH_RADIUS: f32 = 0.5;
const SSS_STEPS: i32 = 12;

// --- Pure shadow helper functions (tested 1:1 in GPU parity probes) ---

fn get_shadow_distance_fade(
    scene_pos: vec3<f32>,
    shadow_screen_pos: vec3<f32>,
    shadow_dist: f32,
    far_dist: f32
) -> f32 {
    let eff_dist = max(min(shadow_dist, far_dist), 1.0);
    let edge = max(
        max_of2(abs(shadow_screen_pos.xy * 2.0 - vec2<f32>(1.0))),
        length_squared3(scene_pos) * rcp(sqr(eff_dist))
    );
    return linear_step(0.1, 1.0, pow32(clamp01(edge)));
}

fn get_lightmap_shadows(skylight: f32) -> f32 {
    return smoothstep(13.5 / 15.0, 14.5 / 15.0, skylight);
}

fn get_lightmap_light_leak_prevention(skylight: f32) -> f32 {
    return smoothstep(0.0 / 15.0, 2.0 / 15.0, skylight);
}

// --- Cloud shadows (1:1 with Photon include/lighting/cloud_shadows.glsl) ---

fn get_cloud_shadows(scene_pos: vec3<f32>) -> f32 {
    if (!cloud_shadows || frame.dimension != 0) {
        return 1.0;
    }

    let cs_uv = project_cloud_shadow_map(scene_pos, frame.light_direction);
    if (any(cs_uv < vec2<f32>(0.0)) || any(cs_uv > vec2<f32>(1.0))) {
        return 1.0;
    }

    let r = PLANET_RADIUS + (scene_pos.y + frame.camera_position.y - sea_level) * clouds_scale;
    let alt_frac = linear_step(CLOUDS_CUMULUS_RADIUS, CLOUDS_CUMULUS_TOP_RADIUS, r);
    let fade = smoothstep(0.05, 0.15, frame.light_direction.y) * clamp01(1.0 - alt_frac);

    let cs_raw = bicubic_filter_tex(cloud_shadow_map, galaxy_top_sampler, cs_uv).x;
    let cs = cs_raw * fade + (1.0 - fade);
    return cs * cloud_shadows_intensity + (1.0 - cloud_shadows_intensity);
}

// --- Horizon shadow map projection helpers ---

fn shadow_clip_to_uv(clip_xy: vec2<f32>) -> vec2<f32> {
    let dxy = shadow_distort(clip_xy);
    return vec2<f32>(dxy.x * 0.5 + 0.5, 0.5 - dxy.y * 0.5);
}

fn shadow_distortion_factor(clip_xy: vec2<f32>) -> f32 {
    let k = frame.shadow_distortion;
    return length(clip_xy) * k + (1.0 - k);
}

fn shadow_depth_span_blocks() -> f32 {
    let m = frame.shadow_view_proj;
    let z_row = vec3<f32>(m[0].z, m[1].z, m[2].z);
    return rcp(max(length(z_row), 1e-6));
}

// Procedural water caustics (1:1 with Photon shadow.fsh:110-150 when WATER_CAUSTICS enabled)
fn eval_water_caustics_at(world_pos: vec3<f32>) -> f32 {
    if (!opt_water_caustics()) {
        return 1.0;
    }
    const T_SPEED: f32 = 0.5;
    const DIST_WATER: f32 = 5.0;
    let t = T_SPEED * frame.time;
    let c0 = -world_pos.xz + vec2<f32>(0.0, 0.25 * t);
    var ns = array<f32, 3>(0.0, 0.0, 0.0);
    for (var k: i32 = 0; k < 3; k = k + 1) {
        let off = vec2<f32>(select(0.0, 0.15, k == 1), select(0.0, 0.15, k == 2));
        ns[k] = textureSampleLevel(noise, noise_sampler, (c0 + off) * 0.007, 0.0).y;
    }
    let dx = (ns[1] - ns[0]) * 0.4 * water_wave_strength;
    let dz = (ns[2] - ns[0]) * 0.4 * water_wave_strength;
    let wn = normalize_safe3(vec3<f32>(-dx, 1.0, -dz));
    let refr = refract_safe(frame.light_direction, wn, AIR_IOR / WATER_IOR);
    return clamp(1.0 + (refr.x + refr.z) * DIST_WATER * WATER_CAUSTICS_INTENSITY * 1.5, 0.35, 2.25);
}

// Convert Horizon linear BT.709 shadow_color into Photon Rec. 2020 transmittance
fn eval_translucent_shadow_tint(sc: vec4<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    if (sc.a >= 0.995) {
        // Water (Horizon marks fluids with alpha == 1.0): Beer-Lambert absorption + optional caustics
        let abs_coeff = biome_water_coeff(rec709_to_working(max0_3(sc.rgb)), biome_water_color);
        let caustics = eval_water_caustics_at(world_pos);
        return clamp(exp(-abs_coeff * 5.0) * caustics, vec3<f32>(0.0), vec3<f32>(4.0));
    }
    if (sc.a <= 0.01) {
        return vec3<f32>(1.0);
    }
    // Stained glass / ice / honey / slime (exact match to Photon shadow.fsh:175-178)
    let sc_srgb = pow(clamp01_3(sc.rgb), vec3<f32>(1.0 / 2.2));
    let tinted_srgb = mix(vec3<f32>(1.0), sc_srgb, sc.a);
    return rec709_to_working(srgb_eotf_inv(tinted_srgb));
}

fn blocker_search(scene_pos: vec3<f32>, dither: f32, has_sss: bool) -> vec2<f32> {
    let step_count = select(3, SSS_STEPS, has_sss);
    let clip = frame.shadow_view_proj * vec4<f32>(scene_pos, 1.0);
    let ref_z = min(clip.z, 1.0);
    let depth_span = shadow_depth_span_blocks();
    let shadow_res = textureDimensions(shadow_map);
    let res_f = vec2<f32>(shadow_res);
    let max_texel = vec2<i32>(shadow_res) - vec2<i32>(1);

    let radius = SHADOW_BLOCKER_SEARCH_RADIUS * rcp(max(frame.shadow_distance, 1.0))
               * (0.5 + 0.5 * linear_step(0.2, 0.4, frame.light_direction.y));

    var depth_sum = 0.0;
    var weight_sum = 0.0;
    var depth_sum_sss = 0.0;

    for (var i: i32 = 0; i < step_count; i = i + 1) {
        let offset = vogel_disc_sample(i, step_count, dither * TAU) * radius;
        let uv = shadow_clip_to_uv(clip.xy + offset);
        let texel = clamp(vec2<i32>(uv * res_f), vec2<i32>(0), max_texel);

        let depth = textureLoad(shadow_map_translucent, texel, 0);
        let weight = step(depth, ref_z);

        depth_sum += weight * depth;
        weight_sum += weight;
        depth_sum_sss += max0(ref_z - depth);
    }

    let blocker_depth = select(depth_sum / weight_sum, 0.0, weight_sum == 0.0);
    // Exact conversion from Horizon depth span to Photon SSS depth (0.5 * blocks)
    let sss_depth = 0.5 * depth_span * (depth_sum_sss / f32(step_count));
    return vec2<f32>(blocker_depth, sss_depth);
}

fn shadow_basic(shadow_screen_pos: vec3<f32>, world_pos: vec3<f32>, use_color: bool) -> vec3<f32> {
    let shadow = textureSampleCompareLevel(
        shadow_map,
        shadow_sampler,
        shadow_screen_pos.xy,
        shadow_screen_pos.z
    );
    if (!use_color) {
        return vec3<f32>(shadow);
    }

    let shadow_res = textureDimensions(shadow_color);
    let max_texel = vec2<i32>(shadow_res) - vec2<i32>(1);
    let texel = clamp(vec2<i32>(shadow_screen_pos.xy * vec2<f32>(shadow_res)), vec2<i32>(0), max_texel);
    let depth_t = textureLoad(shadow_map_translucent, texel, 0);
    let sc = textureLoad(shadow_color, texel, 0);
    let w = step(depth_t, shadow_screen_pos.z) * step(0.01, sc.a);
    let col = mix(vec3<f32>(1.0), eval_translucent_shadow_tint(sc, world_pos), w);
    return shadow * col;
}

fn eval_shadow_pcf(
    shadow_screen_pos: vec3<f32>,
    shadow_clip_xy: vec2<f32>,
    shadow_screen_pos_t: vec3<f32>,
    shadow_clip_xy_t: vec2<f32>,
    world_pos: vec3<f32>,
    penumbra_size: f32,
    dither: f32,
    use_color: bool
) -> vec3<f32> {
    let shadow_res = textureDimensions(shadow_map);
    let res_f = vec2<f32>(shadow_res);
    let max_texel = vec2<i32>(shadow_res) - vec2<i32>(1);
    let pixel_size = rcp(max(frame.shadow_resolution, 1.0));

    let dist_factor = shadow_distortion_factor(shadow_clip_xy);
    let min_filter_radius = 2.0 * pixel_size * dist_factor;
    let filter_radius = max(penumbra_size, min_filter_radius);
    let filter_scale = sqr(filter_radius / max(min_filter_radius, EPS));

    var step_count = i32(f32(SHADOW_PCF_STEPS_MIN) + SHADOW_PCF_STEPS_SCALE * filter_scale);
    step_count = clamp(step_count, 4, SHADOW_PCF_STEPS_MAX);

    var shadow = 0.0;
    var color_sum = vec3<f32>(0.0);
    var weight_sum = 0.0;

    // First 4 iterations + colored translucent shadow filtering
    for (var i: i32 = 0; i < 4; i = i + 1) {
        let offset = vogel_disc_sample(i, step_count, dither * TAU) * filter_radius;
        let uv = shadow_clip_to_uv(shadow_clip_xy + offset);
        shadow += textureSampleCompareLevel(shadow_map, shadow_sampler, uv, shadow_screen_pos.z);

        if (use_color) {
            let uv_t = shadow_clip_to_uv(shadow_clip_xy_t + offset);
            let texel = clamp(vec2<i32>(uv_t * res_f), vec2<i32>(0), max_texel);
            let depth_t = textureLoad(shadow_map_translucent, texel, 0);
            let sc = textureLoad(shadow_color, texel, 0);
            let is_tinted = step(depth_t, shadow_screen_pos_t.z) * step(0.01, sc.a);
            let tint_col = mix(vec3<f32>(1.0), eval_translucent_shadow_tint(sc, world_pos), is_tinted);
            color_sum += tint_col;
            weight_sum += 1.0;
        }
    }

    let color = select(vec3<f32>(1.0), color_sum * rcp(weight_sum), weight_sum > 0.0);

    // Early out when all 4 samples agree
    if (shadow > 4.0 - EPS) {
        return color;
    } else if (shadow < EPS) {
        return vec3<f32>(0.0);
    }

    // Remaining Vogel-disk PCF samples
    for (var i: i32 = 4; i < step_count; i = i + 1) {
        let offset = vogel_disc_sample(i, step_count, dither * TAU) * filter_radius;
        let uv = shadow_clip_to_uv(shadow_clip_xy + offset);
        shadow += textureSampleCompareLevel(shadow_map, shadow_sampler, uv, shadow_screen_pos.z);
    }

    let rcp_steps = rcp(f32(step_count));
    let sharpen = 0.4 * max0((min_filter_radius - penumbra_size) / max(min_filter_radius, EPS));
    shadow = linear_step(sharpen, 1.0 - sharpen, shadow * rcp_steps);

    return shadow * color;
}

fn get_filtered_shadows(
    scene_pos_in: vec3<f32>,
    flat_normal: vec3<f32>,
    screen_uv: vec2<f32>,
    skylight: f32,
    cloud_shadows_val: f32,
    sss_amount: f32,
    distance_fade: ptr<function, f32>,
    sss_depth: ptr<function, f32>
) -> vec3<f32> {
    *sss_depth = 0.0;

    if (!shadows || frame.has_shadow == 0u) {
        *distance_fade = 1.0;
        return vec3<f32>(1.0);
    }

    let NoL = dot(flat_normal, frame.light_direction);
    let bias = get_shadow_bias(scene_pos_in, flat_normal, NoL);

    // Light leaking prevention (Complementary Reimagined, 1:1 with Photon pcss.glsl:205-207)
    var edge_factor = vec3<f32>(0.1) - 0.2 * fract(scene_pos_in + frame.camera_position + flat_normal * 0.01);
    edge_factor -= edge_factor * skylight;

    var scene_pos = scene_pos_in;
    if (PIXELATED_SHADOWS) {
        const PIXEL_SCALE: f32 = 16.0;
        let wp = scene_pos + frame.camera_position;
        scene_pos = floor(wp * PIXEL_SCALE + vec3<f32>(0.01)) * rcp(PIXEL_SCALE)
                  + vec3<f32>(0.5 / PIXEL_SCALE) - frame.camera_position;
    }

    let biased_pos = scene_pos + bias + edge_factor;
    let shadow_clip = frame.shadow_view_proj * vec4<f32>(biased_pos, 1.0);
    let shadow_screen_pos = vec3<f32>(shadow_clip_to_uv(shadow_clip.xy), min(shadow_clip.z, 1.0));

    *distance_fade = get_shadow_distance_fade(
        scene_pos,
        shadow_screen_pos,
        frame.shadow_distance,
        frame.render_distance
    );
    if (*distance_fade >= 1.0) {
        return vec3<f32>(1.0);
    }

    let pixel_xy = vec2<i32>(screen_uv * frame.resolution);
    let blue_n = textureLoad(noise, pixel_xy & vec2<i32>(511), 0).b;
    let dither = r1_seed(i32(frame.frame_index), blue_n);

    let use_vps = opt_shadow_vps();
    let use_color = opt_shadow_color();
    var penumbra_size = 0.0;

    if (use_vps) {
        let blocker = blocker_search(scene_pos, dither, sss_amount > EPS);
        *sss_depth = blocker.y;

        if (NoL < 1e-3) {
            return vec3<f32>(0.0);
        }
        if (blocker.x < EPS) {
            return vec3<f32>(1.0);
        }

        // Map Horizon ortho depth delta into Photon's exact world-space penumbra scale
        let depth_span = shadow_depth_span_blocks();
        let dist_blocks = max0(shadow_screen_pos.z - blocker.x) * depth_span;
        let photon_dz = dist_blocks * (0.2 / 256.0);
        let photon_blocker_z = max(0.5 - photon_dz, 0.1);

        penumbra_size = 16.0 * shadow_penumbra_scale * photon_dz / photon_blocker_z;
        penumbra_size *= 5.0 - 4.0 * cloud_shadows_val;
        penumbra_size = min(penumbra_size, SHADOW_BLOCKER_SEARCH_RADIUS);
        penumbra_size *= rcp(max(frame.shadow_distance, 1.0));
    } else {
        let pixel_size = rcp(max(frame.shadow_resolution, 1.0));
        penumbra_size = sqrt(0.5) * pixel_size * shadow_penumbra_scale;
        penumbra_size *= 1.0 + 7.0 * sss_amount;
    }

    let biased_t = scene_pos + bias;
    let shadow_clip_t = frame.shadow_view_proj * vec4<f32>(biased_t, 1.0);
    let shadow_screen_t = vec3<f32>(shadow_clip_to_uv(shadow_clip_t.xy), min(shadow_clip_t.z, 1.0));

    let world_pos = scene_pos + frame.camera_position;
    if (shadow_pcf) {
        return eval_shadow_pcf(
            shadow_screen_pos,
            shadow_clip.xy,
            shadow_screen_t,
            shadow_clip_t.xy,
            world_pos,
            penumbra_size,
            dither,
            use_color
        );
    }
    return shadow_basic(shadow_screen_pos, world_pos, use_color);
}
