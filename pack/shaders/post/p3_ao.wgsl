// RPhoton [[post]] compute pass: Half-resolution GTAO / SSAO + world-space bent normal
// with temporal reprojection, depth rejection, and offcenter rejection.
// Ported 1:1 from Photon Shaders: program/d3_ao.fsh, include/lighting/ao/{gtao,ssao}.glsl.

const GTAO_SLICES: i32 = 2;
const GTAO_HORIZON_STEPS: i32 = 3;
const GTAO_FALLOFF_START: f32 = 0.75;
const SSAO_STEPS: i32 = 12;
const SSAO_RADIUS: f32 = 2.0;
const SSAO_MAX_RADIUS_SCREEN: f32 = 0.05;

fn integrate_arc(h: vec2<f32>, n: f32, cos_n: f32) -> f32 {
    let tmp = vec2<f32>(cos_n) + 2.0 * h * sin(n) - cos(2.0 * h - vec2<f32>(n));
    return 0.25 * (tmp.x + tmp.y);
}

fn clamp_length2(v: vec2<f32>, min_l: f32, max_l: f32) -> vec2<f32> {
    let l = length(v);
    if (l <= EPS) {
        return vec2<f32>(0.0);
    }
    return v * (clamp(l, min_l, max_l) / l);
}

fn decode_opaque_surface_normal(texel: vec2<i32>, full_dims: vec2<i32>) -> vec3<f32> {
    let t = clamp(texel, vec2<i32>(0), full_dims - vec2<i32>(1));
    let s = bitcast<vec4<f32>>(textureLoad(scene_surface, t, 0));
    if (s.w <= 0.0) {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    let e = unpack2x16snorm(bitcast<u32>(s.x));
    var n = vec3<f32>(e.x, 1.0 - abs(e.x) - abs(e.y), e.y);
    if (n.y < 0.0) {
        let sn = select(vec2<f32>(-1.0), vec2<f32>(1.0), n.xz >= vec2<f32>(0.0));
        n = vec3<f32>((1.0 - abs(n.z)) * sn.x, n.y, (1.0 - abs(n.x)) * sn.y);
    }
    return normalize_safe3(n);
}

fn compute_max_horizon_angle(
    view_slice_dir: vec3<f32>,
    viewer_dir: vec3<f32>,
    screen_pos: vec3<f32>,
    view_pos: vec3<f32>,
    radius: f32,
    dither: f32,
    full_dims: vec2<i32>,
    full_dims_f: vec2<f32>,
    px_size: vec2<f32>
) -> f32 {
    let step_size = (GTAO_RADIUS * rcp(f32(GTAO_HORIZON_STEPS))) * radius;
    var max_cos_theta = -1.0;

    let end_uv = view_to_screen_pos_mat(
        frame.projection,
        view_pos + view_slice_dir * step_size,
        frame.jitter,
        true
    ).xy;
    let ray_step = end_uv - screen_pos.xy;
    let ray_step_len = length(ray_step);
    if (ray_step_len < 1e-6) {
        return HALF_PI;
    }

    var ray_pos = screen_pos.xy + ray_step * (dither + max_of2(px_size) / ray_step_len);
    let max_t = full_dims - vec2<i32>(1);

    for (var i: i32 = 0; i < GTAO_HORIZON_STEPS; i = i + 1) {
        let sample_uv = clamp01_2(ray_pos);
        let texel = clamp(vec2<i32>(sample_uv * full_dims_f - vec2<f32>(0.5)), vec2<i32>(0), max_t);
        let depth = textureLoad(opaque_depth, texel, 0);

        if (depth > 0.0 && depth != screen_pos.z) {
            let sample_view = screen_to_view_pos_mat(
                frame.projection_inverse,
                sample_uv,
                depth,
                frame.jitter,
                true
            );
            let offset = sample_view - view_pos;
            let len_sq = length_squared3(offset);
            if (len_sq > 1e-8) {
                let norm = inverseSqrt(len_sq);
                let dist_falloff = linear_step(
                    GTAO_FALLOFF_START * GTAO_RADIUS,
                    GTAO_RADIUS,
                    len_sq * norm * rcp(radius)
                );
                let cos_theta = mix(dot(viewer_dir, offset) * norm, -1.0, dist_falloff);
                max_cos_theta = max(cos_theta, max_cos_theta);
            }
        }
        ray_pos += ray_step;
    }

    return fast_acos(clamp(max_cos_theta, -1.0, 1.0));
}

fn compute_gtao(
    screen_pos: vec3<f32>,
    view_pos: vec3<f32>,
    view_normal: vec3<f32>,
    dither: vec2<f32>,
    full_dims: vec2<i32>,
    full_dims_f: vec2<f32>,
    px_size: vec2<f32>,
    bent_normal_out: ptr<function, vec3<f32>>
) -> vec2<f32> {
    var ao = 0.0;
    var ambient_sss = 0.0;
    var bent_acc = vec3<f32>(0.0);

    let viewer_dir = normalize_safe3(-view_pos);
    let viewer_right = normalize_safe3(cross(vec3<f32>(0.0, 1.0, 0.0), viewer_dir));
    let viewer_up = cross(viewer_dir, viewer_right);
    let local_to_view = mat3x3<f32>(viewer_right, viewer_up, viewer_dir);

    let ao_radius = max(0.25 + 0.75 * smoothstep(0.0, 81.0, length_squared3(view_pos)), 0.5);

    for (var i: i32 = 0; i < GTAO_SLICES; i = i + 1) {
        let slice_angle = (f32(i) + dither.x) * (PI / f32(GTAO_SLICES));
        let slice_dir = vec3<f32>(cos(slice_angle), sin(slice_angle), 0.0);
        let view_slice_dir = local_to_view * slice_dir;

        let ortho_dir = view_slice_dir - dot(view_slice_dir, viewer_dir) * viewer_dir;
        let axis = normalize_safe3(cross(view_slice_dir, viewer_dir));
        let proj_normal = view_normal - axis * dot(view_normal, axis);

        let len_sq = max(dot(proj_normal, proj_normal), 1e-6);
        let norm = inverseSqrt(len_sq);
        let sgn_gamma = select(-1.0, 1.0, dot(ortho_dir, proj_normal) >= 0.0);
        let cos_gamma = clamp01(dot(proj_normal, viewer_dir) * norm);
        let gamma = sgn_gamma * fast_acos(cos_gamma);

        let h0 = compute_max_horizon_angle(
            -view_slice_dir, viewer_dir, screen_pos, view_pos, ao_radius, dither.y,
            full_dims, full_dims_f, px_size
        );
        let h1 = compute_max_horizon_angle(
            view_slice_dir, viewer_dir, screen_pos, view_pos, ao_radius, dither.y,
            full_dims, full_dims_f, px_size
        );

        ambient_sss += max0(h1 - HALF_PI) * RCP_PI;

        let h_clamped = vec2<f32>(gamma) + clamp(
            vec2<f32>(-h0, h1) - vec2<f32>(gamma),
            vec2<f32>(-HALF_PI),
            vec2<f32>(HALF_PI)
        );
        ao += integrate_arc(h_clamped, gamma, cos_gamma) * len_sq * norm;

        let bent_angle = 0.5 * (h_clamped.x + h_clamped.y);
        bent_acc += viewer_dir * cos(bent_angle) + ortho_dir * sin(bent_angle);
    }

    const ALBEDO_MB: f32 = 0.2;
    ao *= rcp(f32(GTAO_SLICES));
    ambient_sss *= rcp(f32(GTAO_SLICES));
    ao = ao / (ALBEDO_MB * ao + (1.0 - ALBEDO_MB));

    *bent_normal_out = normalize_safe3(normalize_safe3(bent_acc) - 0.5 * viewer_dir);
    return clamp01_2(vec2<f32>(ao, ambient_sss));
}

fn compute_ssao(
    screen_pos: vec3<f32>,
    view_pos: vec3<f32>,
    view_normal: vec3<f32>,
    dither: vec2<f32>,
    full_dims: vec2<i32>,
    full_dims_f: vec2<f32>
) -> f32 {
    let tbn = get_tbn_matrix(view_normal);
    let col0 = SSAO_RADIUS * clamp_length2(
        view_to_screen_pos_mat(frame.projection, view_pos + tbn[0], frame.jitter, true).xy - screen_pos.xy,
        0.0,
        SSAO_MAX_RADIUS_SCREEN
    );
    let col1 = SSAO_RADIUS * clamp_length2(
        view_to_screen_pos_mat(frame.projection, view_pos + tbn[1], frame.jitter, true).xy - screen_pos.xy,
        0.0,
        SSAO_MAX_RADIUS_SCREEN
    );
    let sample_mat = mat2x2<f32>(col0, col1);
    let max_t = full_dims - vec2<i32>(1);

    var ao = 0.0;
    for (var i: i32 = 0; i < SSAO_STEPS; i = i + 1) {
        let a = (f32(i) + dither.x) * rcp(f32(SSAO_STEPS));
        let r = sqr(r1_seed(i, dither.y));
        let theta = a * TAU;
        let off = r * vec2<f32>(cos(theta), sin(theta));

        let sample_uv = clamp01_2(screen_pos.xy + sample_mat * off);
        let texel = clamp(vec2<i32>(sample_uv * full_dims_f + vec2<f32>(0.5)), vec2<i32>(0), max_t);
        let depth = textureLoad(opaque_depth, texel, 0);
        if (depth <= 0.0 || depth == screen_pos.z) {
            continue;
        }

        let offset_view = screen_to_view_pos_mat(
            frame.projection_inverse,
            sample_uv,
            depth,
            frame.jitter,
            true
        ) - view_pos;
        let len_sq = length_squared3(offset_view);
        if (len_sq <= 1e-8) {
            continue;
        }
        let rlen = inverseSqrt(len_sq);
        let cos_theta = clamp01(dot(offset_view, view_normal) * rlen);
        let dist_falloff = rcp(1.0 + rcp(rlen) * rcp(SSAO_RADIUS));
        ao += cos_theta * dist_falloff;
    }

    return cube(clamp01(1.0 - ao * rcp(f32(SSAO_STEPS))));
}

// Distant screen-space shadows (1:1 with Photon include/lighting/shadows/ssrt.glsl, reversed-Z)
fn compute_ssrt_shadow(
    screen_pos: vec3<f32>,
    view_pos: vec3<f32>,
    view_light_dir: vec3<f32>,
    dither: f32,
    full_dims: vec2<i32>,
    full_dims_f: vec2<f32>,
    px_size: vec2<f32>
) -> f32 {
    const STEP_RATIO: f32 = 2.0;
    const Z_TOLERANCE: f32 = 10.0;

    let end_screen = view_to_screen_pos_mat(
        frame.projection,
        view_pos + view_light_dir,
        frame.jitter,
        true
    );
    let ray_dir_screen = normalize_safe3(end_screen - screen_pos);
    if (length_squared3(ray_dir_screen) < 1e-8) {
        return 1.0;
    }

    let edge = select(vec3<f32>(0.0), vec3<f32>(1.0), ray_dir_screen >= vec3<f32>(0.0));
    let safe_dir = select(ray_dir_screen, vec3<f32>(1e-6), abs(ray_dir_screen) < vec3<f32>(1e-6));
    let t_edge = abs((edge - screen_pos) / safe_dir);
    var ray_length = min(min(t_edge.x, t_edge.y), t_edge.z);
    ray_length = min(ray_length, max(0.1, exp(-max0(length(view_pos) * 0.025 - 1.0))));

    let init_scale = (STEP_RATIO - 1.0) / (pow(STEP_RATIO, f32(SHADOW_SSRT_STEPS)) - 1.0);
    var step_length = ray_length * init_scale;

    // 2 full-res pixel offset prevents self-intersection on half-res distant slopes
    var ray_pos = screen_pos + (2.0 * length(px_size)) * ray_dir_screen;
    let max_t = full_dims - vec2<i32>(1);

    for (var i: i32 = 0; i < SHADOW_SSRT_STEPS; i = i + 1) {
        step_length *= STEP_RATIO;
        let ray_step = ray_dir_screen * step_length;
        let dithered_pos = ray_pos + dither * ray_step;
        ray_pos += ray_step;

        if (any(dithered_pos < vec3<f32>(0.0)) || any(dithered_pos > vec3<f32>(1.0))) {
            break;
        }

        let texel = clamp(vec2<i32>(dithered_pos.xy * full_dims_f), vec2<i32>(0), max_t);
        let s_depth = textureLoad(opaque_depth, texel, 0);
        if (s_depth > 0.0 && s_depth > dithered_pos.z) {
            let z_ray = screen_depth_to_linear_z(frame.projection_inverse, dithered_pos.z);
            let z_sample = screen_depth_to_linear_z(frame.projection_inverse, s_depth);
            if (abs(Z_TOLERANCE - (z_ray - z_sample)) < Z_TOLERANCE) {
                return 0.0;
            }
        }
    }
    return 1.0;
}

fn compute(input: ComputeInput) {
    if (!input.in_bounds) {
        return;
    }

    let half_dims = vec2<i32>(textureDimensions(ao_history));
    let half_texel = vec2<i32>(input.cell.xy);
    if (half_texel.x >= half_dims.x || half_texel.y >= half_dims.y) {
        return;
    }

    let full_dims = vec2<i32>(textureDimensions(opaque_depth));
    let full_dims_f = vec2<f32>(full_dims);
    let half_dims_f = vec2<f32>(half_dims);
    let px_size = vec2<f32>(1.0) / max(full_dims_f, vec2<f32>(1.0));

    let view_texel = clamp(half_texel * 2, vec2<i32>(0), full_dims - vec2<i32>(1));
    let uv = (vec2<f32>(half_texel) + vec2<f32>(0.5)) / half_dims_f;
    let depth = textureLoad(opaque_depth, view_texel, 0);

    if (depth <= 0.0) {
        textureStore(ao_history, half_texel, vec4<f32>(1.0, 0.0, 0.5, 0.5));
        textureStore(ao_meta, half_texel, vec4<u32>(pack_ao_meta(0.0, 0.0), 0u, 0u, 0u));
        return;
    }

    let screen_pos = vec3<f32>(uv, depth);
    let view_pos = screen_to_view_pos_mat(frame.projection_inverse, uv, depth, frame.jitter, true);
    let scene_pos = (frame.view_inverse * vec4<f32>(view_pos, 1.0)).xyz;
    let lin_z = max0(-view_pos.z);

    let world_normal = decode_opaque_surface_normal(view_texel, full_dims);
    let view_normal = normalize_safe3((frame.view * vec4<f32>(world_normal, 0.0)).xyz);

    let n0 = textureLoad(noise, half_texel & vec2<i32>(511), 0).b;
    let n1 = textureLoad(noise, (half_texel + vec2<i32>(249)) & vec2<i32>(511), 0).b;
    let dither = r2_seed(i32(frame.frame_index), vec2<f32>(n0, n1));

    var ao_val = vec2<f32>(1.0, 0.0);
    var bent_view = view_normal;
    let ao_mode = opt_shader_ao();

    if (ao_mode == AO_MODE_SSAO) {
        ao_val = vec2<f32>(compute_ssao(screen_pos, view_pos, view_normal, dither, full_dims, full_dims_f), 0.0);
    } else if (ao_mode == AO_MODE_GTAO) {
        ao_val = compute_gtao(
            screen_pos, view_pos, view_normal, dither,
            full_dims, full_dims_f, px_size, &bent_view
        );
    }

    if (dot(bent_view, view_normal) < EPS) {
        bent_view = view_normal;
    }

    var ssrt_vis = 1.0;
    var ssrt_valid = false;
    if (opt_shadow_ssrt() && frame.dimension != -1) {
        let eff_sh_dist = min(select(frame.render_distance, frame.shadow_distance, shadows && frame.has_shadow == 1u), frame.render_distance);
        let dist_sq = length_squared3(scene_pos);
        if (!shadows || frame.has_shadow == 0u || dist_sq > sqr(eff_sh_dist * 0.70)) {
            let view_light_dir = normalize_safe3((frame.view * vec4<f32>(frame.light_direction, 0.0)).xyz);
            ssrt_vis = compute_ssrt_shadow(
                screen_pos, view_pos, view_light_dir, dither.x,
                full_dims, full_dims_f, px_size
            );
            ssrt_valid = true;
        }
    }

    // Temporal accumulation (1:1 with Photon d3_ao.fsh:179-245, seam-free view-space bent normal)
    const MAX_ACCUM_FRAMES: f32 = 10.0;
    const DEPTH_REJ_STRENGTH: f32 = 16.0;
    const OFFCENTER_REJ_STRENGTH: f32 = 0.25;

    let prev_screen = reproject_world_pos_mat(
        frame.previous_view_projection,
        frame.camera_motion,
        scene_pos,
        frame.previous_jitter,
        false
    );

    var out_age = 1.0;
    if (frame.reset_reasons == 0u
        && all(prev_screen.xy >= vec2<f32>(0.0))
        && all(prev_screen.xy <= vec2<f32>(1.0))) {
        let history = max(
            catmull_rom_filter_fast_tex(ao_history_previous, linear_sampler, prev_screen.xy, 0.65),
            vec4<f32>(0.0)
        );
        let prev_t = clamp(vec2<i32>(prev_screen.xy * half_dims_f), vec2<i32>(0), half_dims - vec2<i32>(1));
        let ao_m = unpack_ao_meta_ssrt(textureLoad(ao_meta_previous, prev_t, 0).x);
        let hist_lin_z = ao_m.x;
        var pixel_age = min(ao_m.y, MAX_ACCUM_FRAMES);

        if (hist_lin_z > 0.0 && pixel_age > 0.0) {
            let hb_xy = clamp01_2(history.zw) * 2.0 - vec2<f32>(1.0);
            let hb_z = sqrt(clamp01(1.0 - dot(hb_xy, hb_xy)));
            let prev_view_mat = mat3x3<f32>(
                frame_state_buf[FS_PREV_VIEW_0].xyz,
                frame_state_buf[FS_PREV_VIEW_1].xyz,
                frame_state_buf[FS_PREV_VIEW_2].xyz
            );
            let cur_view_mat = mat3x3<f32>(
                frame.view[0].xyz,
                frame.view[1].xyz,
                frame.view[2].xyz
            );
            // prev_view is orthonormal rotation: v * M = M^T * v maps prev view -> world
            let hist_bent_world = vec3<f32>(hb_xy, hb_z) * prev_view_mat;
            let hist_bent_view = normalize_safe3(cur_view_mat * hist_bent_world);

            let view_norm = rcp_length3(view_pos);
            let NoV = abs(dot(view_normal, view_pos)) * view_norm;
            let depth_weight = exp2(-abs(lin_z - hist_lin_z) * DEPTH_REJ_STRENGTH * NoV * view_norm);

            let px_off = vec2<f32>(1.0) - abs(2.0 * fract(half_dims_f * prev_screen.xy) - vec2<f32>(1.0));
            let offcenter_rej = sqrt(max0(px_off.x * px_off.y)) * OFFCENTER_REJ_STRENGTH
                              + (1.0 - OFFCENTER_REJ_STRENGTH);

            pixel_age *= depth_weight * offcenter_rej;
            let history_weight = pixel_age / (pixel_age + 1.0);

            ao_val = mix(ao_val, clamp01_2(history.xy), history_weight);
            bent_view = normalize_safe3(slerp(bent_view, hist_bent_view, history_weight));
            if (ssrt_valid && ao_m.w > 0.5) {
                ssrt_vis = mix(ssrt_vis, ao_m.z, min(history_weight, 0.75));
            }
            out_age = pixel_age + 1.0;
        }
    }

    let enc_bent = clamp01_2(bent_view.xy * 0.5 + vec2<f32>(0.5));
    textureStore(ao_history, half_texel, vec4<f32>(ao_val.x, ao_val.y, enc_bent.x, enc_bent.y));
    textureStore(
        ao_meta,
        half_texel,
        vec4<u32>(pack_ao_meta_ssrt(lin_z, out_age, ssrt_vis, ssrt_valid), 0u, 0u, 0u)
    );
}
