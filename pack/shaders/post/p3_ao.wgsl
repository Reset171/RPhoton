// RPhoton [[post]] compute pass: Half-resolution GTAO / SSAO + world-space bent normal
// with temporal reprojection, depth rejection, and offcenter rejection.
// Ported 1:1 from Photon Shaders: program/d3_ao.fsh, include/lighting/ao/{gtao,ssao}.glsl.

const GTAO_SLICES: i32 = 2;
const GTAO_HORIZON_STEPS: i32 = 3;
const GTAO_FALLOFF_START: f32 = 0.75;
const SSAO_STEPS: i32 = 12;
const SSAO_RADIUS: f32 = 2.0;
const SSAO_MAX_RADIUS_SCREEN: f32 = 0.05;
const SHADOW_SSRT_STEPS: i32 = 10;
const SHADOW_SSRT_Z_TOLERANCE: f32 = 10.0;

// Reversed-Z 1:1 port of Photon include/lighting/shadows/ssrt.glsl.
// Returns vec2(visibility 0..1, sss_depth in blocks or -1.0 when blocked).
fn compute_screen_space_shadow(
    view_texel: vec2<i32>,
    depth: f32,
    view_normal: vec3<f32>,
    dither: f32,
    full_dims: vec2<i32>,
    full_dims_f: vec2<f32>,
    px_size: vec2<f32>
) -> vec2<f32> {
    let view_light_dir = normalize_safe3((frame.view * vec4<f32>(frame.light_direction, 0.0)).xyz);
    let ray_uv = (vec2<f32>(view_texel) + vec2<f32>(0.5)) * px_size;
    let ssrt_view_pos = screen_to_view_pos_mat(frame.projection_inverse, ray_uv, depth, frame.jitter, true);
    let ssrt_lin_z = max0(-ssrt_view_pos.z);

    // Lift start point off sunlit surfaces ONLY when the sun ray moves toward the camera
    // (view_light_dir.z > 0, grazing flat terrain); backlit foliage (NoL <= 0) and rays toward
    // the sun in front of the camera keep zero bias so backlit crowns preserve thin SSS exit depth.
    let facing_sun = smoothstep(0.0, 0.08, dot(view_normal, view_light_dir));
    let toward_cam = smoothstep(0.0, 0.15, view_light_dir.z);
    let normal_bias = (0.04 + 0.002 * ssrt_lin_z) * facing_sun * toward_cam;
    let start_view = ssrt_view_pos + view_normal * normal_bias;
    var step_t = min(1.0, max(0.05, 0.25 * ssrt_lin_z));
    if (view_light_dir.z > 1e-4) {
        step_t = min(step_t, max(0.01, (-start_view.z - 0.05) / view_light_dir.z));
    }

    let ray_origin_screen = view_to_screen_pos_mat(frame.projection, start_view, frame.jitter, true);
    let p1_screen = view_to_screen_pos_mat(
        frame.projection,
        start_view + view_light_dir * step_t,
        frame.jitter,
        true
    );
    let delta_screen = p1_screen - ray_origin_screen;
    if (dot(delta_screen, delta_screen) <= 1e-12) {
        return vec2<f32>(1.0, 0.0);
    }
    let ray_dir_screen = normalize_safe3(delta_screen);

    let box_edge = select(vec3<f32>(0.0), vec3<f32>(1.0), ray_dir_screen >= vec3<f32>(0.0));
    var ray_length = min_of3(abs(box_edge - ray_origin_screen) / max(abs(ray_dir_screen), vec3<f32>(EPS)));
    ray_length = min(ray_length, max(0.1, exp(-max0(length(start_view) * 0.025 - 1.0))));

    const STEP_RATIO: f32 = 2.0;
    let initial_step_scale = (STEP_RATIO - 1.0) / (exp2(f32(SHADOW_SSRT_STEPS)) - 1.0);
    var step_length = ray_length * initial_step_scale;
    var ray_pos = ray_origin_screen + length(px_size) * ray_dir_screen;

    var hit = false;
    var hit_after_sss = false;
    var sss_raymarch = true;
    var exit_pos = ray_origin_screen;

    for (var i: i32 = 0; i < SHADOW_SSRT_STEPS; i = i + 1) {
        step_length *= STEP_RATIO;
        let ray_step = ray_dir_screen * step_length;
        let dithered_pos = ray_pos + dither * ray_step;
        ray_pos += ray_step;

        if (any(dithered_pos < vec3<f32>(0.0)) || any(dithered_pos > vec3<f32>(1.0))) {
            break;
        }

        let sample_t = clamp(vec2<i32>(dithered_pos.xy * full_dims_f), vec2<i32>(0), full_dims - vec2<i32>(1));
        if (all(sample_t == view_texel)) {
            continue;
        }
        let sample_depth = textureLoad(opaque_depth, sample_t, 0);
        var inside = false;
        if (sample_depth > 0.0 && sample_depth > dithered_pos.z) {
            let z_ray = screen_depth_to_linear_z(frame.projection_inverse, dithered_pos.z);
            let z_sample = screen_depth_to_linear_z(frame.projection_inverse, sample_depth);
            inside = ssrt_depth_hit(sample_depth, dithered_pos.z, z_ray, z_sample, SHADOW_SSRT_Z_TOLERANCE);
        }
        hit = inside || hit;

        if (sss_raymarch) {
            if (!inside) {
                exit_pos = dithered_pos;
                sss_raymarch = false;
            }
        } else {
            hit_after_sss = inside || hit_after_sss;
            if (hit) {
                break;
            }
        }
    }

    var sss_depth = 0.0;
    if (hit_after_sss || (hit && sss_raymarch)) {
        sss_depth = -1.0;
    } else if (hit) {
        let exit_view = screen_to_view_pos_mat(
            frame.projection_inverse,
            exit_pos.xy,
            exit_pos.z,
            frame.jitter,
            true
        );
        sss_depth = max0(distance(ssrt_view_pos, exit_view) * 0.2);
    }

    return vec2<f32>(select(1.0, 0.0, hit), sss_depth);
}

fn rt_gi_soft_clamp(rgb: vec3<f32>, knee: f32, ceiling: f32) -> vec3<f32> {
    let lum = dot(rgb, LUMINANCE_REC2020);
    if (lum > knee) {
        let span = max(ceiling - knee, 0.05);
        let excess = lum - knee;
        let mapped = knee + span * (excess / (span + excess));
        return rgb * (mapped / lum);
    }
    return rgb;
}

// Depth- and normal-aware 2x2 bilinear sample of ao_history_previous (no Catmull-Rom ringing
// and no recursive À-Trous diffusion across settled frames; fresh disocclusion is denoised in p3b..p3e).
fn sample_rt_gi_history_bilateral(
    prev_uv: vec2<f32>,
    half_dims: vec2<i32>,
    half_dims_f: vec2<f32>,
    full_dims: vec2<i32>,
    ref_lin_z: f32,
    ref_normal: vec3<f32>,
    cur_uv: vec2<f32>
) -> vec4<f32> {
    let max_t = half_dims - vec2<i32>(1);
    let pos = prev_uv * half_dims_f - vec2<f32>(0.5);
    let i0 = vec2<i32>(floor(pos));
    let f = fract(pos);
    let use_cur_normal = length(prev_uv - cur_uv) < 0.025;
    let z_scale = max(ref_lin_z * 0.08, 0.2);

    var acc = vec4<f32>(0.0);
    var w_sum = 0.0;
    for (var dy: i32 = 0; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = 0; dx <= 1; dx = dx + 1) {
            let tt = clamp(i0 + vec2<i32>(dx, dy), vec2<i32>(0), max_t);
            let m = unpack_ao_meta(textureLoad(ao_meta_previous, tt, 0).x);
            if (m.x <= 0.0 || m.y <= 0.0) {
                continue;
            }
            let bil = select(1.0 - f.x, f.x, dx == 1) * select(1.0 - f.y, f.y, dy == 1);
            let zw = exp2(-4.0 * abs(m.x - ref_lin_z) / z_scale);
            var nw = 1.0;
            if (use_cur_normal) {
                let n_nbr = decode_opaque_surface_normal(tt * 2, full_dims);
                nw = pow4(clamp01(dot(n_nbr, ref_normal)));
            }
            let w = bil * zw * nw;
            acc += max(textureLoad(ao_history_previous, tt, 0), vec4<f32>(0.0)) * w;
            w_sum += w;
        }
    }
    if (w_sum <= 1e-4) {
        return max(textureSampleLevel(ao_history_previous, linear_sampler, prev_uv, 0.0), vec4<f32>(0.0));
    }
    return acc * rcp(w_sum);
}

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
    let inv_radius = rcp(radius);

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
                    len_sq * norm * inv_radius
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

fn compute(input: ComputeInput) {
    let half_dims = vec2<i32>(textureDimensions(ao_history));
    let half_texel = vec2<i32>(input.cell.xy);
    let in_valid = input.in_bounds && half_texel.x < half_dims.x && half_texel.y < half_dims.y;

    let full_dims = vec2<i32>(textureDimensions(opaque_depth));
    let full_dims_f = vec2<f32>(full_dims);
    let half_dims_f = vec2<f32>(half_dims);
    let px_size = vec2<f32>(1.0) / max(full_dims_f, vec2<f32>(1.0));

    let view_texel = clamp(half_texel * 2, vec2<i32>(0), full_dims - vec2<i32>(1));
    // Match exact center of view_texel so depth, normal, and reconstructed world position align
    // (half_texel + 0.5)/half_dims shifts UV +0.5 full-res px and drops flat ground below its top face.
    let uv = (vec2<f32>(view_texel) + vec2<f32>(0.5)) / full_dims_f;
    var depth = 0.0;
    if (in_valid) {
        depth = textureLoad(opaque_depth, view_texel, 0);
    }

    let has_geo = in_valid && depth > 0.0;
    let rt_gi = select(RT_GI_OFF, opt_rt_gi_mode(), rt_is_active());
    let is_rt_gi_full = rt_gi == RT_GI_FULL;

    var lin_z = 0.0;
    var view_pos = vec3<f32>(0.0);
    var scene_pos = vec3<f32>(0.0);
    var world_normal = vec3<f32>(0.0, 1.0, 0.0);
    var view_normal = vec3<f32>(0.0, 1.0, 0.0);
    var ao_val = vec2<f32>(1.0, 0.0);
    var bent_view = vec3<f32>(0.0, 1.0, 0.0);
    var gi_rgb = vec3<f32>(0.0);
    var ssrt_vis = 1.0;
    var ssrt_sss_depth = 0.0;
    var need_ssrt = false;

    if (has_geo) {
        let screen_pos = vec3<f32>(uv, depth);
        view_pos = screen_to_view_pos_mat(frame.projection_inverse, uv, depth, frame.jitter, true);
        scene_pos = (frame.view_inverse * vec4<f32>(view_pos, 1.0)).xyz;
        lin_z = max0(-view_pos.z);

        world_normal = decode_opaque_surface_normal(view_texel, full_dims);
        view_normal = normalize_safe3((frame.view * vec4<f32>(world_normal, 0.0)).xyz);
        bent_view = view_normal;

        let n0 = textureLoad(noise, half_texel & vec2<i32>(511), 0).b;
        let n1 = textureLoad(noise, (half_texel + vec2<i32>(173, 311)) & vec2<i32>(511), 0).b;
        let dither = r2_seed(i32(frame.frame_index), vec2<f32>(n0, n1));
        let ao_mode = opt_shader_ao();

        if (rt_gi != RT_GI_OFF) {
            const RT_AO_RADIUS: f32 = 3.5;
            let samples = clamp(rt_gi_samples, 1, 8);
            let reach = select(RT_AO_RADIUS, min(max(frame.ray_distance * 0.45, 24.0), 48.0), is_rt_gi_full);
            let layers = rt_layer_mask(true, false);
            let origin = rt_ray_origin(scene_pos, world_normal);
            var ray_u = r2_seed(i32(frame.frame_index) * samples, vec2<f32>(n0, n1));
            var ao_acc = 0.0;
            var bent_world = vec3<f32>(0.0);
            let use_col_lights = opt_rt_block_lights();

            for (var i: i32 = 0; i < samples; i = i + 1) {
                let ray_dir = rt_sample_cosine_hemisphere(world_normal, ray_u);
                ray_u = r2_next(ray_u);
                let hit = trace_layers(origin, ray_dir, reach, layers);
                if (hit.distance < 0.0) {
                    ao_acc += 1.0;
                    bent_world += ray_dir;
                } else {
                    let occ = smoothstep(0.0, RT_AO_RADIUS, hit.distance);
                    ao_acc += occ;
                    bent_world += ray_dir * occ;
                    if (is_rt_gi_full) {
                        var direct_vis = 0.0;
                        if (frame.dimension != -1 && dot(hit.normal, frame.light_direction) > 0.0 && hit.light.y > 0.05) {
                            direct_vis = rt_eval_shadow_map_vis(hit.position, hit.normal, hit.light.y);
                        }
                        let bounce = rt_gi_soft_clamp(
                            rt_eval_hit_radiance(hit, direct_vis, use_col_lights),
                            0.75,
                            1.45
                        );
                        gi_rgb += bounce;
                    }
                }
            }
            let inv_samples = rcp(f32(samples));
            ao_val = vec2<f32>(clamp01(ao_acc * inv_samples), 0.0);
            gi_rgb = max0_3(gi_rgb * inv_samples);
            if (!is_rt_gi_full) {
                let bent_norm = normalize_safe3(bent_world);
                if (dot(bent_norm, world_normal) > EPS) {
                    let cur_view_mat = mat3x3<f32>(frame.view[0].xyz, frame.view[1].xyz, frame.view[2].xyz);
                    bent_view = normalize_safe3(cur_view_mat * bent_norm);
                }
            }
        } else if (ao_mode == AO_MODE_SSAO) {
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

        // Compute Photon SHADOW_SSRT beyond near shadow coverage (zero cost on near terrain)
        let rt_full_active = rt_is_active()
            && opt_rt_shadows_mode() == RT_SHADOW_FULL
            && frame.ray_distance > 1.0;
        let rt_full_covers = rt_full_active
            && max(abs(scene_pos.x), abs(scene_pos.z)) < frame.ray_distance * 0.85;
        let near_cutoff = max(min(frame.shadow_distance, frame.render_distance) * 0.72, 16.0);
        let beyond_near = select(
            frame.has_shadow == 0u || length_squared3(scene_pos) > sqr(near_cutoff),
            !rt_full_covers,
            rt_full_active
        );
        need_ssrt = opt_shadow_ssrt() && frame.dimension != -1 && beyond_near;
        if (need_ssrt) {
            let ssrt_dither = r1_seed(i32(frame.frame_index), n0);
            let ssrt_res = compute_screen_space_shadow(
                view_texel, depth, view_normal, ssrt_dither, full_dims, full_dims_f, px_size
            );
            ssrt_vis = ssrt_res.x;
            ssrt_sss_depth = ssrt_res.y;
        }
    }

    if (!in_valid) {
        return;
    }

    if (!has_geo) {
        let sky_clear = select(vec4<f32>(1.0, 0.0, 0.5, 0.5), vec4<f32>(0.0, 0.0, 0.0, 1.0), is_rt_gi_full);
        textureStore(ao_history, half_texel, sky_clear);
        textureStore(ao_meta, half_texel, vec4<u32>(pack_ao_meta(0.0, 0.0), 0u, 0u, 0u));
        return;
    }

    // Cross-tile age-adaptive SVGF À-Trous runs right after p3_ao in p3b..p3e (reusing bloom_0).

    // Temporal accumulation (1:1 with Photon d3_ao.fsh:179-245 + SVGF À-Trous feedback for RT GI)
    let max_accum = select(10.0, 15.5, is_rt_gi_full);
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
        let prev_t = clamp(vec2<i32>(prev_screen.xy * half_dims_f), vec2<i32>(0), half_dims - vec2<i32>(1));
        let ao_m = unpack_ao_meta_full(textureLoad(ao_meta_previous, prev_t, 0).x);
        let hist_lin_z = ao_m.x;
        var pixel_age = min(ao_m.y, max_accum);

        if (hist_lin_z > 0.0 && pixel_age > 0.0) {
            var history: vec4<f32>;
            if (is_rt_gi_full) {
                history = sample_rt_gi_history_bilateral(
                    prev_screen.xy, half_dims, half_dims_f, full_dims, lin_z, world_normal, uv
                );
            } else {
                history = max(
                    catmull_rom_filter_fast_tex(ao_history_previous, linear_sampler, prev_screen.xy, 0.65),
                    vec4<f32>(0.0)
                );
            }
            let view_norm = rcp_length3(view_pos);
            let NoV = abs(dot(view_normal, view_pos)) * view_norm;
            let depth_weight = exp2(-abs(lin_z - hist_lin_z) * DEPTH_REJ_STRENGTH * NoV * view_norm);

            let px_off = vec2<f32>(1.0) - abs(2.0 * fract(half_dims_f * prev_screen.xy) - vec2<f32>(1.0));
            let offcenter_rej = sqrt(max0(px_off.x * px_off.y)) * OFFCENTER_REJ_STRENGTH
                              + (1.0 - OFFCENTER_REJ_STRENGTH);

            pixel_age *= depth_weight * offcenter_rej;
            var history_weight = pixel_age / (pixel_age + 1.0);

            if (need_ssrt) {
                let ssrt_w = min(history_weight, 0.80);
                ssrt_vis = mix(ssrt_vis, ao_m.z, ssrt_w);
                let cur_b = ssrt_sss_depth < 0.0;
                let hist_b = ao_m.w < 0.0;
                if (cur_b && hist_b) {
                    ssrt_sss_depth = -1.0;
                } else {
                    let cur_d = select(ssrt_sss_depth, 4.0, cur_b);
                    let hist_d = select(ao_m.w, 4.0, hist_b);
                    let blended_d = mix(cur_d, hist_d, ssrt_w);
                    ssrt_sss_depth = select(blended_d, -1.0, blended_d > 3.5);
                }
            }

            if (is_rt_gi_full) {
                history_weight = max(history_weight, 0.94 * depth_weight * smoothstep(2.0, 12.0, pixel_age));
                ao_val.x = mix(ao_val.x, clamp01(history.a), history_weight);
                gi_rgb = mix(gi_rgb, max0_3(history.rgb), history_weight);
            } else {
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

                ao_val = mix(ao_val, clamp01_2(history.xy), history_weight);
                bent_view = normalize_safe3(slerp(bent_view, hist_bent_view, history_weight));
            }
            out_age = pixel_age + 1.0;
        }
    }

    if (is_rt_gi_full) {
        textureStore(ao_history, half_texel, vec4<f32>(gi_rgb, ao_val.x));
    } else {
        let enc_bent = clamp01_2(bent_view.xy * 0.5 + vec2<f32>(0.5));
        textureStore(ao_history, half_texel, vec4<f32>(ao_val.x, ao_val.y, enc_bent.x, enc_bent.y));
    }
    textureStore(
        ao_meta,
        half_texel,
        vec4<u32>(pack_ao_meta_full(lin_z, out_age, ssrt_vis, ssrt_sss_depth), 0u, 0u, 0u)
    );
}
