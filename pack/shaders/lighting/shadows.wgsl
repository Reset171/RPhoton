// RPhoton soft shadows (PCSS / VPS / Vogel-disk PCF), colored translucent shadows,
// cloud shadows, and lightmap shadow fallbacks.
// Ported 1:1 from Photon Shaders: include/lighting/shadows/{common,distortion,pcss}.glsl
// and include/lighting/cloud_shadows.glsl.

const SHADOW_PCF_STEPS_MIN: i32 = 6;
const SHADOW_PCF_STEPS_MAX: i32 = 12;
const SHADOW_PCF_STEPS_SCALE: f32 = 1.0;
const SHADOW_BLOCKER_SEARCH_RADIUS: f32 = 0.5;
const SSS_STEPS: i32 = 12;

// --- Pure shadow helper functions (get_shadow_distance_fade, get_lightmap_*) live in shared/space.wgsl ---

// --- Cloud shadows (1:1 with Photon include/lighting/cloud_shadows.glsl) ---

fn get_cloud_shadows(scene_pos: vec3<f32>) -> f32 {
    if (!cloud_shadows || frame.dimension != 0 || frame.light_direction.y <= 0.05) {
        return 1.0;
    }

    let r = PLANET_RADIUS + (scene_pos.y + frame.camera_position.y - sea_level) * clouds_scale;
    if (r >= CLOUDS_CUMULUS_TOP_RADIUS) {
        return 1.0;
    }

    let cs_uv = project_cloud_shadow_map(scene_pos, frame.light_direction);
    if (any(cs_uv < vec2<f32>(0.0)) || any(cs_uv > vec2<f32>(1.0))) {
        return 1.0;
    }

    let alt_frac = linear_step(CLOUDS_CUMULUS_RADIUS, CLOUDS_CUMULUS_TOP_RADIUS, r);
    let fade = smoothstep(0.05, 0.15, frame.light_direction.y) * clamp01(1.0 - alt_frac);
    if (fade <= EPS) {
        return 1.0;
    }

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

// Exact 1:1 Photon Gerstner water caustics (shadow.fsh:110-149 + water_normal.glsl)
// Pure procedural (0 extra texture reads) so [material] stays comfortably within texture-read limits.
// Uses shared gerstner_wave() from shared/math.wgsl.
fn caustics_water_height(coord: vec2<f32>, t: f32) -> f32 {
    const WAVE_FREQ: f32 = 0.7;
    const PERSISTENCE: f32 = 0.5;
    const LACUNARITY: f32 = 1.7;
    const NOISE_STR: f32 = 2.0;
    const AMP_NORM: f32 = 4.0 / 7.0; // (1 - 0.5) / (1 - 0.5^3)
    const WAVE_ANGLE: f32 = 30.0 * DEGREE;
    const C_GA: f32 = -0.73736887807832;  // cos(GOLDEN_ANGLE)
    const S_GA: f32 =  0.675490294261524; // sin(GOLDEN_ANGLE)

    var wdir = vec2<f32>(cos(WAVE_ANGLE), sin(WAVE_ANGLE));
    var height = 0.0;
    var wave_len = 1.0;
    var amp = 1.0;
    var freq = WAVE_FREQ;
    // Smooth low-frequency organic phase warp matching Photon noisetex.y (0 extra texture reads)
    var n_coord = (coord + vec2<f32>(0.0, 0.25 * t)) * 0.55;

    for (var i: i32 = 0; i < 3; i = i + 1) {
        let nv = 0.5
            + 0.26 * sin(n_coord.x + 0.73 * n_coord.y)
            + 0.24 * cos(0.81 * n_coord.y - 0.64 * n_coord.x);
        height += gerstner_wave(coord * freq, wdir, t, nv * NOISE_STR, wave_len) * amp;
        amp *= PERSISTENCE;
        freq *= LACUNARITY;
        wave_len *= 1.5;
        n_coord = vec2<f32>(n_coord.x * 1.45 - n_coord.y * 1.15, n_coord.x * 1.15 + n_coord.y * 1.45);
        wdir = vec2<f32>(wdir.x * C_GA - wdir.y * S_GA, wdir.x * S_GA + wdir.y * C_GA);
    }

    // Match Photon WATER_WAVES_HEIGHT_VARIATION spatial modulation (mean ~0.60)
    let hv_p = (coord + vec2<f32>(0.0, 0.1 * t)) * 0.12;
    let hv = 0.60 + 0.12 * sin(hv_p.x + 0.6 * hv_p.y) + 0.08 * cos(0.7 * hv_p.y - 0.5 * hv_p.x);
    height *= hv;
    return height * AMP_NORM;
}

fn caustics_refract_pos(surf_xz: vec2<f32>, t: f32, n_inf: f32) -> vec3<f32> {
    const H: f32 = 0.1;
    let coord = -surf_xz;
    let w0 = caustics_water_height(coord, t);
    let w1 = caustics_water_height(coord + vec2<f32>(H, 0.0), t);
    let w2 = caustics_water_height(coord + vec2<f32>(0.0, H), t);
    // Exact Photon shadow.fsh:115 tbn * get_water_normal: tbn = mat3(-1,0,0, 0,0,-1, 0,1,0)
    let wn = normalize_safe3(vec3<f32>(-(w1 - w0) * n_inf, H, -(w2 - w0) * n_inf));
    let refr = refract_safe(frame.light_direction, wn, AIR_IOR / WATER_IOR);
    return vec3<f32>(surf_xz.x, 0.0, surf_xz.y) + refr * (5.0 * WATER_CAUSTICS_INTENSITY);
}

fn eval_water_caustics_at(world_pos: vec3<f32>, water_ray_dist: f32) -> f32 {
    if (!opt_water_caustics()) {
        return 1.0;
    }
    const STEP: f32 = 0.05;
    let t = 0.5 * frame.time;
    let n_inf = (0.04 + 0.15 * frame.rain) * water_wave_strength;
    // Project underwater point along sunlight ray onto the actual water surface (independent of absolute Y)
    let surf_pos = world_pos + frame.light_direction * clamp(water_ray_dist, 0.0, 64.0);
    let surf_xz = surf_pos.xz;

    let p0 = caustics_refract_pos(surf_xz, t, n_inf);
    let px = caustics_refract_pos(surf_xz + vec2<f32>(STEP, 0.0), t, n_inf);
    let pz = caustics_refract_pos(surf_xz + vec2<f32>(0.0, STEP), t, n_inf);

    let old_area = sqr(STEP) * sqr(STEP);
    let new_area = length_squared3(px - p0) * length_squared3(pz - p0);
    if (new_area <= 1e-10) {
        return 1.0;
    }
    // Exact Photon shadow.fsh:148 (0.25 * sqrt(new_area / old_area)) with soft 4-tap PCF peak roll-off
    let raw_c = 0.25 * inverseSqrt(old_area / new_area);
    return clamp(raw_c, 0.01, 4.0);
}

// Convert Horizon linear BT.709 shadow_color into Photon Rec. 2020 transmittance
fn eval_translucent_shadow_tint(
    sc: vec4<f32>,
    world_pos: vec3<f32>,
    water_ray_dist: f32,
    caustics_cache: ptr<function, f32>
) -> vec3<f32> {
    if (sc.a >= 0.995) {
        // Horizon clears shadow_color to WHITE (1, 1, 1, 1) where no translucent surface was drawn
        if (min_of3(sc.rgb) >= 0.995) {
            return vec3<f32>(1.0);
        }
        // Water (Horizon marks fluids with alpha == 1.0 and stores linear(water_sprite * biome_tint)):
        // divide out average water_still sprite linear albedo (~0.36) to recover Photon pure biome tint
        let pure_tint = clamp01_3(max0_3(sc.rgb) * 2.75);
        let abs_coeff = biome_water_coeff(rec709_to_working(pure_tint), biome_water_color);
        if (*caustics_cache < 0.0) {
            *caustics_cache = eval_water_caustics_at(world_pos, water_ray_dist);
        }
        return clamp(exp(-abs_coeff * 5.0) * (*caustics_cache), vec3<f32>(4.0 / 255.0), vec3<f32>(4.0));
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
    if (!use_color || shadow <= EPS) {
        return vec3<f32>(shadow);
    }

    let shadow_res = textureDimensions(shadow_color);
    let max_texel = vec2<i32>(shadow_res) - vec2<i32>(1);
    let texel = clamp(vec2<i32>(shadow_screen_pos.xy * vec2<f32>(shadow_res)), vec2<i32>(0), max_texel);
    let depth_t = textureLoad(shadow_map_translucent, texel, 0);
    if (depth_t > shadow_screen_pos.z) {
        return vec3<f32>(shadow);
    }
    let sc = textureLoad(shadow_color, texel, 0);
    if (sc.a <= 0.01) {
        return vec3<f32>(shadow);
    }
    let water_ray_dist = abs(shadow_screen_pos.z - depth_t) * shadow_depth_span_blocks();
    var caustics_cache = -1.0;
    return shadow * eval_translucent_shadow_tint(sc, world_pos, water_ray_dist, &caustics_cache);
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
    var caustics_cache = -1.0;

    // First 4 iterations + colored translucent shadow filtering (skip uncached translucent loads when occluded)
    for (var i: i32 = 0; i < 4; i = i + 1) {
        let offset = vogel_disc_sample(i, step_count, dither * TAU) * filter_radius;
        let uv = shadow_clip_to_uv(shadow_clip_xy + offset);
        let vis = textureSampleCompareLevel(shadow_map, shadow_sampler, uv, shadow_screen_pos.z);
        shadow += vis;

        if (use_color && vis > 0.0) {
            let uv_t = shadow_clip_to_uv(shadow_clip_xy_t + offset);
            let texel = clamp(vec2<i32>(uv_t * res_f), vec2<i32>(0), max_texel);
            let depth_t = textureLoad(shadow_map_translucent, texel, 0);
            var tint_col = vec3<f32>(1.0);
            if (depth_t <= shadow_screen_pos_t.z) {
                let sc = textureLoad(shadow_color, texel, 0);
                if (sc.a > 0.01) {
                    let water_ray_dist = abs(shadow_screen_pos_t.z - depth_t) * shadow_depth_span_blocks();
                    tint_col = eval_translucent_shadow_tint(sc, world_pos, water_ray_dist, &caustics_cache);
                }
            }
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

    let rt_mode = select(RT_SHADOW_OFF, opt_rt_shadows_mode(), rt_is_active());
    if (!shadows || (frame.has_shadow == 0u && rt_mode == RT_SHADOW_OFF)) {
        *distance_fade = 1.0;
        return vec3<f32>(1.0);
    }

    let NoL = dot(flat_normal, frame.light_direction);
    let world_pos = scene_pos_in + frame.camera_position;
    let use_color = opt_shadow_color();
    let xz_dist = max(abs(scene_pos_in.x), abs(scene_pos_in.z));
    let in_rt_range = rt_mode != RT_SHADOW_OFF && frame.ray_distance > 1.0 && xz_dist < frame.ray_distance;
    let full_rt_active = in_rt_range && rt_mode == RT_SHADOW_FULL;
    let rt_fade = linear_step(0.85 * frame.ray_distance, frame.ray_distance, xz_dist);

    var blue_n = 0.0;
    var blue_loaded = false;

    // Shadow map path (skipped inside RT range when Full Sun & Moon mode replaces it)
    var map_sh = vec3<f32>(1.0);
    var map_fade = 1.0;
    var map_sss_depth = 0.0;

    if (!full_rt_active && frame.has_shadow == 1u) {
        let bias = get_shadow_bias(scene_pos_in, flat_normal, NoL);
        var edge_factor = vec3<f32>(0.1) - 0.2 * fract(world_pos + flat_normal * 0.01);
        edge_factor -= edge_factor * skylight;

        var scene_pos = scene_pos_in;
        if (PIXELATED_SHADOWS) {
            const PIXEL_SCALE: f32 = 16.0;
            scene_pos = floor(world_pos * PIXEL_SCALE + vec3<f32>(0.01)) * rcp(PIXEL_SCALE)
                      + vec3<f32>(0.5 / PIXEL_SCALE) - frame.camera_position;
        }

        let biased_pos = scene_pos + bias + edge_factor;
        let shadow_clip = frame.shadow_view_proj * vec4<f32>(biased_pos, 1.0);
        let shadow_screen_pos = vec3<f32>(shadow_clip_to_uv(shadow_clip.xy), min(shadow_clip.z, 1.0));
        map_fade = get_shadow_distance_fade(
            scene_pos,
            shadow_screen_pos,
            frame.shadow_distance,
            frame.render_distance
        );

        if (map_fade < 1.0) {
            let use_vps = opt_shadow_vps();
            var dither = 0.0;
            if (use_vps || shadow_pcf) {
                let pixel_xy = vec2<i32>(screen_uv * frame.resolution);
                blue_n = textureLoad(noise, pixel_xy & vec2<i32>(511), 0).b;
                blue_loaded = true;
                dither = r1_seed(i32(frame.frame_index), blue_n);
            }
            var penumbra_size = 0.0;
            var map_blocked = false;
            var map_all_lit = false;

            if (use_vps) {
                if (NoL < 1e-3 && sss_amount <= EPS) {
                    map_sh = vec3<f32>(0.0);
                    map_blocked = true;
                } else {
                    let blocker = blocker_search(scene_pos, dither, sss_amount > EPS);
                    map_sss_depth = blocker.y;
                    if (NoL < 1e-3) {
                        map_sh = vec3<f32>(0.0);
                        map_blocked = true;
                    } else if (blocker.x < EPS) {
                        map_sh = vec3<f32>(1.0);
                        map_all_lit = true;
                    } else {
                        let depth_span = shadow_depth_span_blocks();
                        let dist_blocks = max0(shadow_screen_pos.z - blocker.x) * depth_span;
                        let photon_dz = dist_blocks * (0.2 / 256.0);
                        let photon_blocker_z = max(0.5 - photon_dz, 0.1);
                        penumbra_size = 16.0 * shadow_penumbra_scale * photon_dz / photon_blocker_z;
                        penumbra_size *= 5.0 - 4.0 * cloud_shadows_val;
                        penumbra_size = min(penumbra_size, SHADOW_BLOCKER_SEARCH_RADIUS);
                        penumbra_size *= rcp(max(frame.shadow_distance, 1.0));
                    }
                }
            } else {
                let pixel_size = rcp(max(frame.shadow_resolution, 1.0));
                penumbra_size = sqrt(0.5) * pixel_size * shadow_penumbra_scale;
                penumbra_size *= 1.0 + 7.0 * sss_amount;
            }

            if (!map_blocked && !map_all_lit) {
                let biased_t = scene_pos + bias;
                let shadow_clip_t = frame.shadow_view_proj * vec4<f32>(biased_t, 1.0);
                let shadow_screen_t = vec3<f32>(shadow_clip_to_uv(shadow_clip_t.xy), min(shadow_clip_t.z, 1.0));
                if (shadow_pcf) {
                    map_sh = eval_shadow_pcf(
                        shadow_screen_pos,
                        shadow_clip.xy,
                        shadow_screen_t,
                        shadow_clip_t.xy,
                        world_pos,
                        penumbra_size,
                        dither,
                        use_color
                    );
                } else {
                    map_sh = shadow_basic(shadow_screen_pos, world_pos, use_color);
                }
            }
        }
    }

    // Decide whether we invoke the single hardware RT shadow ray
    let contact_needs_near = (rt_mode == RT_SHADOW_CONTACT) && (map_fade < 1.0) && (NoL > 1e-3) && (max_of3(map_sh) > 1e-3);
    let contact_needs_far = (rt_mode == RT_SHADOW_CONTACT) && (map_fade > 0.01) && (NoL > 1e-3 || sss_amount > EPS);
    let do_rt_trace = in_rt_range && (full_rt_active || contact_needs_near || contact_needs_far) && (NoL > 1e-3 || sss_amount > EPS);

    var rt_sh = vec3<f32>(1.0);
    var rt_sss_depth = 0.0;
    var rt_blocked = false;

    if (do_rt_trace) {
        if (!blue_loaded) {
            let pixel_xy = vec2<i32>(screen_uv * frame.resolution);
            blue_n = textureLoad(noise, pixel_xy & vec2<i32>(511), 0).b;
        }
        let dither_2d = r2_seed(i32(frame.frame_index), vec2<f32>(blue_n, r1_next(blue_n)));
        let is_night = frame.dimension == 0 && is_night_light(frame.light_direction, frame.sun_direction);
        let light_rad = select(sun_angular_radius, moon_angular_radius, is_night) * DEGREE;
        let cone_rad = select(0.0, light_rad * rt_shadow_softness, frame.dimension == 0);
        var cone_dir = rt_sun_cone_dir(frame.light_direction, cone_rad, dither_2d);
        if (NoL > 1e-3 && dot(cone_dir, flat_normal) <= 1e-3) {
            cone_dir = frame.light_direction;
        }
        let rt_origin = rt_ray_origin(scene_pos_in, flat_normal);
        let far_reach = min(max(frame.ray_distance * 1.45, 64.0), 384.0);
        let rt_reach = select(10.0, far_reach, full_rt_active || contact_needs_far);
        let rt_layers = rt_layer_mask(true, full_rt_active || use_color || opt_water_caustics());
        var state = RayState(vec3<f32>(1.0), false, 1e6, false, 1e6, vec3<f32>(1.0), sss_amount <= EPS);
        let rh = trace_step(rt_origin, cone_dir, rt_reach, rt_layers, &state);
        if (state.blocked) {
            rt_blocked = true;
            rt_sh = vec3<f32>(0.0);
            rt_sss_depth = clamp(max0(rh.distance) * 0.9, 0.35, 6.0);
        } else {
            rt_sh = state.tint;
            if (state.in_water) {
                let wt = max0_3(state.water_tint);
                let has_wt = max_of3(wt) > EPS;
                let abs_coeff = select(
                    water_base_absorption_coeff(),
                    biome_water_coeff(rec709_to_working(clamp01_3(wt)), biome_water_color),
                    has_wt
                );
                let caustics = select(
                    1.0,
                    eval_water_caustics_at(world_pos, state.water_dist),
                    opt_water_caustics()
                );
                rt_sh *= clamp(exp(-abs_coeff * 5.0) * caustics, vec3<f32>(4.0 / 255.0), vec3<f32>(4.0));
            }
            if (NoL <= 1e-3 && sss_amount > EPS) {
                rt_sss_depth = 0.25;
            }
        }
    }

    if (full_rt_active) {
        *distance_fade = rt_fade;
        *sss_depth = rt_sss_depth;
        if (NoL < 1e-3) {
            return vec3<f32>(0.0);
        }
        return rt_sh * get_lightmap_light_leak_prevention(skylight);
    }

    *distance_fade = map_fade;
    *sss_depth = map_sss_depth;
    if (rt_mode == RT_SHADOW_CONTACT && in_rt_range) {
        if (contact_needs_far) {
            let distant_rt = select(rt_sh * get_lightmap_light_leak_prevention(skylight), vec3<f32>(0.0), NoL < 1e-3 || rt_blocked);
            *distance_fade = min(map_fade, rt_fade);
            *sss_depth = mix(map_sss_depth, rt_sss_depth, map_fade);
            return mix(map_sh * select(vec3<f32>(1.0), rt_sh, contact_needs_near), distant_rt, map_fade);
        }
        if (contact_needs_near && rt_blocked) {
            return vec3<f32>(0.0);
        }
    }
    return map_sh;
}

struct DistantShadowResult {
    shadows_col: vec3<f32>,
    sss_depth: f32,
    diffuse_fade: f32,
};

// Blend near shadow-map/RT shadows with distant SHADOW_SSRT (or lightmap fallback when SSRT is off).
// Matches Photon d4_deferred_shading.fsh:506-566 (passes diffuse_fade=0.0 when SSRT supplies real depth).
fn blend_distant_shadow_ssrt(
    sh_near: vec3<f32>,
    sss_d_near: f32,
    shadow_dist_fade: f32,
    skylight: f32,
    ssrt_vis: f32,
    ssrt_sss_depth: f32,
    ssrt_valid: bool,
    is_thin_plant: bool
) -> DistantShadowResult {
    let fade = clamp01(shadow_dist_fade);
    if (!opt_shadow_ssrt()) {
        let sh_dist = get_lightmap_shadows(skylight);
        return DistantShadowResult(
            mix(sh_near, vec3<f32>(sh_dist), fade),
            mix(sss_d_near, 0.0, fade),
            fade
        );
    }
    var sh_dist = get_lightmap_shadows(skylight);
    var sss_dist = select(0.5, -1.0, sh_dist < 0.5);
    if (ssrt_valid) {
        sh_dist = ssrt_vis * get_lightmap_light_leak_prevention(skylight);
        sss_dist = ssrt_sss_depth;
    }
    let out_sh = mix(sh_near, vec3<f32>(sh_dist), fade);
    let out_sss = select(
        mix(sss_d_near, max0(sss_dist), fade),
        -1.0,
        fade > 0.5 && sss_dist < 0.0
    );
    // Half-res SSRT resolves distant tree canopies cleanly, but sub-pixel distant grass tufts
    // (sheen_amount > 0.75) often sample adjacent sunlit ground (ssrt_sss == 0.0); keep Photon's
    // distant SSS attenuation there so backlit grass under the sun never blows out with sheen.
    let keep_distant_atten = !ssrt_valid || (is_thin_plant && sss_dist >= 0.0 && sss_dist < 0.05);
    return DistantShadowResult(out_sh, out_sss, select(0.0, fade, keep_distant_atten));
}
