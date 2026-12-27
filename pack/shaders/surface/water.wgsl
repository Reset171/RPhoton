// RPhoton water surface waves, parallax, water material, absorption/scattering,
// parallax Nether portal, and translucent SSR/sky reflections.
// Ported 1:1 from Photon Shaders: include/surface/water_normal.glsl,
// program/gbuffers_all_translucent.fsh, and include/lighting/specular_lighting.glsl.

const WATER_WAVE_ITERATIONS: i32 = 3;
const WATER_WAVE_FREQUENCY: f32 = 1.0;
const WATER_WAVE_SPEED_STILL: f32 = 1.0;
const WATER_WAVE_SPEED_FLOWING: f32 = 1.0;
const WATER_WAVE_PERSISTENCE: f32 = 1.0;
const WATER_WAVE_LACUNARITY: f32 = 1.0;
const WATER_SSR_STEPS_SMOOTH: i32 = 16;
const WATER_SSR_STEPS_ROUGH: i32 = 8;
const WATER_SSR_REFINEMENT: i32 = 4;

// --- Pure Gerstner wave helper (gerstner_wave) lives in shared/math.wgsl ---

struct WaterWaveSetup {
    wave_dir: vec2<f32>,
    wave_rot: mat2x2<f32>,
    t: f32,
};

fn water_waves_setup(flowing_water: bool, flow_dir: vec2<f32>, time_sec: f32) -> WaterWaveSetup {
    const SPEED_STILL: f32 = 0.5 * WATER_WAVE_SPEED_STILL;
    const SPEED_FLOWING: f32 = 0.7 * WATER_WAVE_SPEED_FLOWING;
    const WAVE_ANGLE: f32 = 30.0 * DEGREE;

    let t = select(SPEED_STILL, SPEED_FLOWING, flowing_water) * time_sec;
    let wave_dir = select(vec2<f32>(cos(WAVE_ANGLE), sin(WAVE_ANGLE)), flow_dir, flowing_water);
    let c = cos(GOLDEN_ANGLE);
    let s = sin(GOLDEN_ANGLE);
    var wave_rot = mat2x2<f32>(vec2<f32>(c, s), vec2<f32>(-s, c));
    if (flowing_water) {
        wave_rot = mat2x2<f32>(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0));
    }
    return WaterWaveSetup(wave_dir, wave_rot, t);
}

fn get_water_height(coord: vec2<f32>, setup: WaterWaveSetup) -> f32 {
    const WAVE_FREQ: f32 = 0.7 * WATER_WAVE_FREQUENCY;
    const PERSISTENCE: f32 = 0.5 * WATER_WAVE_PERSISTENCE;
    const LACUNARITY: f32 = 1.7 * WATER_WAVE_LACUNARITY;
    const NOISE_FREQ: f32 = 0.007;
    const NOISE_STR: f32 = 2.0;
    const HV_FREQ: f32 = 0.001;
    const HV_MIN: f32 = 0.4;
    const HV_SCALE: f32 = 2.0;
    const HV_OFF: f32 = -0.5;
    const HV_SPEED: f32 = 0.1;

    // (1 - 0.5) / (1 - 0.5^3) = 4/7 for 3 iterations
    let amp_norm = (1.0 - PERSISTENCE) / (1.0 - pow(PERSISTENCE, f32(WATER_WAVE_ITERATIONS)));

    var wave_noise = array<f32, 3>(0.0, 0.0, 0.0);
    var n_coord = (coord + vec2<f32>(0.0, 0.25 * setup.t)) * NOISE_FREQ;
    for (var i: i32 = 0; i < WATER_WAVE_ITERATIONS; i = i + 1) {
        wave_noise[i] = textureSampleLevel(noise, noise_sampler, n_coord, 0.0).y;
        n_coord *= 2.5;
    }

    let hv_noise = textureSampleLevel(
        noise,
        noise_sampler,
        (coord + vec2<f32>(0.0, HV_SPEED * setup.t)) * HV_FREQ,
        0.0
    ).y;

    var height = 0.0;
    var wave_len = 1.0;
    var amp = 1.0;
    var freq = WAVE_FREQ;
    var wdir = setup.wave_dir;

    for (var i: i32 = 0; i < WATER_WAVE_ITERATIONS; i = i + 1) {
        height += gerstner_wave(coord * freq, wdir, setup.t, wave_noise[i] * NOISE_STR, wave_len) * amp;
        amp *= PERSISTENCE;
        freq *= LACUNARITY;
        wave_len *= 1.5;
        wdir = wdir * setup.wave_rot;
    }

    height *= max(HV_MIN, hv_noise * HV_SCALE + HV_OFF);
    return height * amp_norm;
}

fn get_water_normal(
    scene_pos: vec3<f32>,
    flat_normal: vec3<f32>,
    coord: vec2<f32>,
    flow_dir: vec2<f32>,
    skylight: f32,
    flowing_water: bool
) -> vec3<f32> {
    let setup = water_waves_setup(flowing_water, flow_dir, frame.time);

    const H: f32 = 0.1;
    let w0 = get_water_height(coord, setup);
    let w1 = get_water_height(coord + vec2<f32>(H, 0.0), setup);
    let w2 = get_water_height(coord + vec2<f32>(0.0, H), setup);

    var n_inf = 0.04;
    if (frame.dimension == 0) {
        n_inf = select(
            mix(0.01, 0.04 + 0.15 * frame.rain, dampen(skylight)),
            0.1,
            flowing_water
        );
    }
    n_inf *= smoothstep(0.0, 0.15, abs(dot(flat_normal, normalize_safe3(scene_pos))));
    n_inf *= water_wave_strength;

    let n = vec3<f32>((w1 - w0) * n_inf, (w2 - w0) * n_inf, H);
    return normalize_safe3(n);
}

fn get_water_parallax_coord(
    tangent_dir: vec3<f32>,
    coord_in: vec2<f32>,
    flow_dir: vec2<f32>,
    flowing_water: bool
) -> vec2<f32> {
    const STEP_COUNT: i32 = 4;
    const PARALLAX_DEPTH: f32 = 0.2;
    const STEP_INC: f32 = 1.0 / f32(STEP_COUNT);

    if (abs(tangent_dir.z) < 1e-3) {
        return coord_in;
    }

    let setup = water_waves_setup(flowing_water, flow_dir, frame.time);
    let ray_step = clamp(
        tangent_dir.xy * rcp(-tangent_dir.z) * PARALLAX_DEPTH * STEP_INC,
        vec2<f32>(-1.0),
        vec2<f32>(1.0)
    );

    var coord = coord_in;
    var depth_value = get_water_height(coord, setup);
    var depth_march = 0.0;
    var depth_prev = depth_value;

    for (var i: i32 = 0; i < STEP_COUNT; i = i + 1) {
        if (depth_march >= depth_value) {
            break;
        }
        coord += ray_step;
        depth_prev = depth_value;
        depth_value = get_water_height(coord, setup);
        depth_march += STEP_INC;
    }

    let depth_before = depth_prev - depth_march + STEP_INC;
    let depth_after = depth_value - depth_march;
    let denom = depth_after - depth_before;
    if (abs(denom) < EPS) {
        return coord;
    }
    return mix(coord, coord - ray_step, clamp01(depth_after / denom));
}

// 1:1 with Photon program/gbuffers_all_translucent.fsh:204-261
fn get_water_material(
    albedo_srgb_tex: vec4<f32>,
    tint_srgb: vec3<f32>,
    world_dir: vec3<f32>,
    normal: vec3<f32>,
    layer_dist: f32,
    light_levels: vec2<f32>,
    ambient_col: vec3<f32>,
    alpha_out: ptr<function, f32>
) -> Material {
    var mat = make_water_material();
    var alpha = 0.01;
    var tex_hl = 0.0;

    if (water_texture_mode == WATER_TEX_HIGHLIGHT
        || water_texture_mode == WATER_TEX_HIGHLIGHT_UNDERGROUND) {
        tex_hl = dampen(
            0.5 * sqr(linear_step(0.63, 1.0, albedo_srgb_tex.r)) + 0.03 * albedo_srgb_tex.r
        );
        if (water_texture_mode == WATER_TEX_HIGHLIGHT_UNDERGROUND) {
            tex_hl *= 1.0 - cube(linear_step(0.0, 0.5, light_levels.y));
        }
        mat.albedo = clamp01_3(0.5 * exp(-2.0 * water_base_absorption_coeff()) * tex_hl);
        mat.roughness += 0.3 * tex_hl;
        alpha += tex_hl;
    } else if (water_texture_mode == WATER_TEX_VANILLA) {
        let base_rgb = albedo_srgb_tex.rgb * tint_srgb;
        mat.albedo = from_srgb(base_rgb * albedo_srgb_tex.a);
        alpha = albedo_srgb_tex.a;
    }

    if (water_edge_highlight) {
        let dist = layer_dist * max(abs(world_dir.y), EPS);
        var edge_hl = cube(max0(1.0 - 2.0 * dist));
        if (water_texture_mode == WATER_TEX_HIGHLIGHT
            || water_texture_mode == WATER_TEX_HIGHLIGHT_UNDERGROUND) {
            edge_hl *= 1.0 + 8.0 * tex_hl;
        }
        edge_hl *= WATER_EDGE_HIGHLIGHT_INTENSITY * max0(normal.y) * (1.0 - 0.5 * sqr(light_levels.y));

        let amb_luma = max(dot(ambient_col, LUMINANCE_REC2020), 0.5);
        mat.albedo = clamp01_3(mat.albedo + vec3<f32>(0.1 * edge_hl / mix(1.0, amb_luma, light_levels.y)));
        alpha += edge_hl;
    }

    *alpha_out = alpha;
    return mat;
}

// 1:1 with Photon program/gbuffers_all_translucent.fsh:263-294
fn water_absorption_approx(
    color_in: vec4<f32>,
    tint_linear709: vec3<f32>,
    light_col: vec3<f32>,
    ambient_col: vec3<f32>,
    light_levels: vec2<f32>,
    sss_depth: f32,
    layer_dist: f32,
    LoV: f32,
    is_entering_water: bool,
    cloud_sh: f32
) -> vec4<f32> {
    let biome_water_col = rec709_to_working(max0_3(tint_linear709));
    let abs_coeff = biome_water_coeff(biome_water_col, biome_water_color);
    let dist = select(0.0, layer_dist, is_entering_water);

    let wf = water_fog_simple(
        light_col * cloud_sh,
        ambient_col,
        abs_coeff,
        light_levels,
        dist,
        -LoV,
        sss_depth,
        blocklight_i
    );

    var bright_ctrl = 1.0 - exp(-0.33 * layer_dist);
    bright_ctrl *= max(light_levels.x, light_levels.y);

    let out_rgb = color_in.rgb + wf.scattering * (vec3<f32>(1.0) + 6.0 * wf.transmittance * wf.transmittance) * bright_ctrl;
    return vec4<f32>(out_rgb, clamp01(1.0 - wf.transmittance.x));
}

// --- Translucent SSR + sky_map reflections (runs in [material] against opaque_depth / opaque_color) ---

fn raymarch_opaque_depth_revz(
    screen_pos: vec3<f32>,
    view_pos: vec3<f32>,
    view_dir: vec3<f32>,
    dither: f32,
    intersection_steps: i32,
    refinement_steps: i32,
    hit_pos_out: ptr<function, vec3<f32>>
) -> bool {
    if (view_dir.z > 0.0 && view_dir.z >= -view_pos.z) {
        return false;
    }

    let end_screen = view_to_screen_pos_mat(frame.projection, view_pos + view_dir, frame.jitter, true);
    let screen_dir = normalize_safe3(end_screen - screen_pos);
    if (dot(screen_dir, screen_dir) < EPS) {
        return false;
    }

    let abs_sd = max(abs(screen_dir), vec3<f32>(EPS));
    let target_bounds = vec3<f32>(
        select(0.0, 1.0, screen_dir.x >= 0.0),
        select(0.0, 1.0, screen_dir.y >= 0.0),
        select(0.0, 1.0, screen_dir.z >= 0.0)
    );
    let ray_length = min_of3(abs(target_bounds - screen_pos) / abs_sd);
    let step_length = ray_length * rcp(f32(intersection_steps));
    let px_size = vec2<f32>(1.0) / max(frame.resolution, vec2<f32>(1.0));

    var ray_step = screen_dir * step_length;
    var ray_pos = screen_pos + ray_step * dither + screen_dir * length(px_size);

    let depth_tolerance = max(abs(ray_step.z) * 3.0, 0.02 / max(sqr(view_pos.z), 0.25));
    let depth_dims = vec2<i32>(textureDimensions(opaque_depth));
    let depth_dims_f = vec2<f32>(depth_dims);
    let max_texel = depth_dims - vec2<i32>(1);

    var hit = false;
    for (var i: i32 = 0; i < intersection_steps; i = i + 1) {
        if (any(ray_pos < vec3<f32>(0.0)) || any(ray_pos > vec3<f32>(1.0))) {
            return false;
        }
        let texel = clamp(vec2<i32>(ray_pos.xy * depth_dims_f), vec2<i32>(0), max_texel);
        let depth = textureLoad(opaque_depth, texel, 0);

        if (depth > ray_pos.z
            && depth > 0.0
            && abs(depth_tolerance - (depth - ray_pos.z)) < depth_tolerance) {
            hit = true;
            break;
        }
        ray_pos += ray_step;
    }

    if (!hit) {
        return false;
    }

    var final_depth = 0.0;
    for (var i: i32 = 0; i < refinement_steps; i = i + 1) {
        ray_step *= 0.5;
        let texel = clamp(vec2<i32>(ray_pos.xy * depth_dims_f), vec2<i32>(0), max_texel);
        let depth = textureLoad(opaque_depth, texel, 0);
        if (depth > ray_pos.z
            && depth > 0.0
            && abs(depth_tolerance - (depth - ray_pos.z)) < depth_tolerance) {
            ray_pos -= ray_step;
        } else {
            ray_pos += ray_step;
        }
        final_depth = depth;
    }

    *hit_pos_out = ray_pos;
    return final_depth > 0.0 && final_depth < 1.0;
}

fn get_translucent_sky_reflection(ray_dir: vec3<f32>, skylight: f32) -> vec3<f32> {
    if (frame.dimension == 0) {
        if (skylight <= 0.0) {
            return vec3<f32>(0.0);
        }
        let uv = sky_map_uv_from_dir(ray_dir);
        let sky_falloff = pow12(linear_step(0.0, 0.75, skylight));
        return max0_3(bicubic_filter_tex(sky_map, galaxy_top_sampler, uv).rgb) * sky_falloff;
    }
    let uv = sky_map_uv_from_dir(ray_dir);
    return max0_3(textureSampleLevel(sky_map, galaxy_top_sampler, uv, 0.0).rgb);
}

fn get_translucent_reflections(
    mat: Material,
    screen_pos: vec3<f32>,
    view_pos: vec3<f32>,
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    flat_normal: vec3<f32>,
    world_dir: vec3<f32>,
    skylight: f32,
    light_col: vec3<f32>,
    ambient_col: vec3<f32>,
    is_water: bool
) -> vec3<f32> {
    if (!reflections || mat.ssr_multiplier <= EPS) {
        return vec3<f32>(0.0);
    }

    let ray_dir = reflect(world_dir, normal);
    let NoL = dot(normal, ray_dir);
    let NoV = clamp01(dot(normal, -world_dir));
    if (NoL < EPS) {
        return vec3<f32>(0.0);
    }

    var f0 = mat.f0;
    var ssr_mult = mat.ssr_multiplier;
    if (!is_water && mat.roughness > 0.05) {
        f0 *= 1.0 - sqr(mat.roughness);
        ssr_mult *= sqr(1.0 - mat.roughness);
    }

    var fresnel: vec3<f32>;
    if (mat.is_hardcoded_metal) {
        fresnel = fresnel_lazanyi_2019(NoV, f0, mat.f82);
    } else if (mat.is_metal) {
        fresnel = fresnel_schlick(NoV, mat.albedo);
    } else {
        fresnel = fresnel_dielectric(NoV, f0.x);
    }

    var sky_refl = vec3<f32>(0.0);
    if (sky_reflections) {
        sky_refl = get_translucent_sky_reflection(ray_dir, skylight);
    }

    let scene_pos = world_pos - frame.camera_position;
    let rt_refl_mode = select(RT_REFL_OFF, opt_rt_reflections_mode(), rt_is_active());
    var radiance = sky_refl;

    if (rt_refl_mode != RT_REFL_OFF) {
        // Offset along flat_normal beyond max vertex water_displacement (+/-0.025) so wave
        // troughs never start below the undisplaced RT BLAS water plane and self-hit water.
        let water_disp_bias = select(0.0, 0.045, is_water && water_displacement);
        let origin = rt_ray_origin(scene_pos, flat_normal) + flat_normal * water_disp_bias;
        let reach = clamp(f32(rt_reflection_distance), 16.0, max(frame.ray_distance, 32.0));
        // Include stained glass/ice/portals in water reflections when ray goes cleanly upward
        // above the water plane (grazing downward wave rays skip RAY_TRANSLUCENT to prevent self-hits).
        let include_translucent = !is_water || (dot(ray_dir, flat_normal) > 0.03);
        let layers = rt_layer_mask(rt_refl_mode == RT_REFL_FULL, include_translucent);
        let hit = trace_layers(origin, ray_dir, reach, layers);
        if (hit.distance >= 0.0) {
            let is_water_self_hit = is_water && hit.translucent && !hit.entity && hit.fluid == 1u && hit.distance < 0.2;
            if (!is_water_self_hit) {
                var rt_col: vec3<f32>;
                if (hit.translucent && !hit.entity && hit.fluid == 1u) {
                    let w_n = rt_water_wave_normal(hit.position, hit.normal);
                    let w_sky = select(
                        vec3<f32>(0.0),
                        get_translucent_sky_reflection(reflect(ray_dir, w_n), hit.light.y),
                        sky_reflections
                    );
                    rt_col = rt_eval_water_hit(hit, scene_pos, ray_dir, w_n, w_sky);
                } else {
                    rt_col = rt_eval_traced_hit(hit, scene_pos, ray_dir, sky_refl);
                }
                if (!hit.entity && !hit.translucent) {
                    var h_uv = vec2<f32>(0.0);
                    var hlin_z = 0.0;
                    if (rt_project_screen_pos(hit.position, &h_uv, &hlin_z)) {
                        let oc_dims = vec2<i32>(textureDimensions(opaque_color));
                        let od_dims = vec2<f32>(textureDimensions(opaque_depth));
                        let od_t = clamp(vec2<i32>(h_uv * od_dims), vec2<i32>(0), vec2<i32>(od_dims) - vec2<i32>(1));
                        let sd = textureLoad(opaque_depth, od_t, 0);
                        if (sd > 0.0) {
                            let slin_z = screen_depth_to_linear_z(frame.projection_inverse, sd);
                            if (abs(slin_z - hlin_z) < max(0.75, hlin_z * 0.06)) {
                                let border_att = rt_screen_border_weight(h_uv);
                                let hit_t = clamp(vec2<i32>(h_uv * vec2<f32>(oc_dims)), vec2<i32>(0), oc_dims - vec2<i32>(1));
                                let scr_raw = rec709_to_working(max0_3(textureLoad(opaque_color, hit_t, 0).rgb));
                                let scr_col = rt_apply_reflection_fog(scr_raw, scene_pos, hit.position, ray_dir);
                                rt_col = mix(rt_col, scr_col, border_att);
                            }
                        }
                    }
                }
                radiance = rt_col;
            }
        }
    } else {
        var hit_pos = vec3<f32>(0.0);
        var hit = false;
        if (opt_environment_reflections()) {
            let px_xy = vec2<i32>(screen_pos.xy * frame.resolution);
            let blue_n = textureLoad(noise, px_xy & vec2<i32>(511), 0).b;
            let dither = r1_seed(i32(frame.frame_index), blue_n);
            let view_dir = (frame.view * vec4<f32>(ray_dir, 0.0)).xyz;
            hit = raymarch_opaque_depth_revz(
                screen_pos,
                view_pos,
                view_dir,
                dither,
                WATER_SSR_STEPS_SMOOTH,
                WATER_SSR_REFINEMENT,
                &hit_pos
            );
        }

        if (hit) {
            let cam_down = clamp01(1.0 - frame.view_inverse[2].y);
            let border_fac = mix(0.01, EPS, pow4(cam_down));
            let border_raw = (hit_pos.x * hit_pos.y - hit_pos.x) * (hit_pos.x * hit_pos.y - hit_pos.y);
            let border_att = dampen(linear_step(0.0, border_fac, border_raw));

            let hit_uv = clamp01_2(hit_pos.xy);
            let oc_dims = vec2<i32>(textureDimensions(opaque_color));
            let hit_t = clamp(vec2<i32>(hit_uv * vec2<f32>(oc_dims)), vec2<i32>(0), oc_dims - vec2<i32>(1));
            var refl_working = rec709_to_working(
                max0_3(textureLoad(opaque_color, hit_t, 0).rgb)
            );

            if (frame.dimension == 0) {
                let hit_view = screen_to_view_pos_mat(
                    frame.projection_inverse,
                    hit_pos.xy,
                    hit_pos.z,
                    frame.jitter,
                    true
                );
                let hit_world = (frame.view_inverse * vec4<f32>(hit_view, 1.0)).xyz + frame.camera_position;
                let fog_sh = select(1.0, 1.0 - sqr(max0(dot(frame.light_direction, ray_dir))), opt_vl_fog());
                let fog_params = unpack_fog_parameters(
                    frame_state_buf[FS_FOG_RAYLEIGH],
                    frame_state_buf[FS_FOG_MIE_SCAT],
                    frame_state_buf[FS_FOG_MIE_EXT]
                );
                let af = air_fog_analytic(
                    world_pos,
                    hit_world,
                    false,
                    frame.eye_light_smooth.y,
                    frame.eye_light_smooth.y,
                    fog_sh,
                    frame.render_distance,
                    fog_params,
                    frame.light_direction,
                    frame.sun_direction.y,
                    light_col,
                    ambient_col,
                    frame.rain,
                    frame.blindness,
                    frame.darkness_factor,
                    sea_level,
                    overworld_fog_intensity
                );
                refl_working = refl_working * af.transmittance + af.scattering;
            }

            radiance = mix(sky_refl, refl_working, border_att);
        }
    }

    let albedo_tint = select(vec3<f32>(1.0), mat.albedo, mat.is_hardcoded_metal);
    let out_refl = radiance * albedo_tint * fresnel;
    if (!(out_refl.x >= 0.0 && out_refl.y >= 0.0 && out_refl.z >= 0.0)) {
        return vec3<f32>(0.0);
    }
    return out_refl * ssr_mult;
}

// 20-step parallax Nether portal (1:1 with Photon program/gbuffers_all_translucent.fsh:307-353)
fn draw_nether_portal(
    uv: vec2<f32>,
    portal_lod: f32,
    pixel_xy: vec2<f32>,
    world_dir: vec3<f32>,
    flat_normal: vec3<f32>,
    tangent_in: vec4<f32>,
    layer_dist: f32
) -> vec4<f32> {
    const STEP_COUNT: u32 = 20u;
    const PARALLAX_DEPTH: f32 = 0.2;
    const PORTAL_BRIGHTNESS: f32 = 4.0;
    const DENSITY_THRESHOLD: f32 = 0.6;
    const DEPTH_STEP: f32 = 1.0 / f32(STEP_COUNT);

    let dither = interleaved_gradient_noise_t(pixel_xy, frame.frame_index);
    let t_vec = normalize_safe3(tangent_in.xyz);
    let b_vec = normalize_safe3(cross(flat_normal, t_vec) * tangent_in.w);
    let tbn = mat3x3<f32>(t_vec, b_vec, flat_normal);

    // Direction in tangent space looking into the portal face (z <= 0 on front face)
    let dir_tan = normalize_safe3(world_dir * tbn);
    let step_xy = dir_tan.xy * rcp(max(abs(dir_tan.z), 0.15)) * (PARALLAX_DEPTH * DEPTH_STEP);
    var pos_xy = uv + step_xy * dither;

    var result = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < STEP_COUNT; i = i + 1u) {
        let col_lin = block_texture_level(fract(pos_xy), portal_lod);
        let col_srgb = pow(clamp01_3(col_lin.rgb), vec3<f32>(1.0 / 2.2));
        var density = linear_step(0.0, DENSITY_THRESHOLD, dot(col_srgb, LUMINANCE_REC709));
        density = max(density, 0.23);
        density *= 1.0 - DEPTH_STEP * (f32(i) + dither);
        result += vec4<f32>(col_srgb, col_lin.a) * density;
        pos_xy += step_xy;
    }

    let edge_dist = layer_dist * max_of3(abs(world_dir));
    let edge_hl = cube(max0(1.0 - 2.0 * edge_dist));
    result *= 1.0 + 2.0 * edge_hl;
    return clamp01_4(result * (PORTAL_BRIGHTNESS * DEPTH_STEP));
}
