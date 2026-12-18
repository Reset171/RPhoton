// RPhoton [[post]] compute pass 6: Temporal Anti-Aliasing (TAA).
// Ported 1:1 from Photon Shaders program/c4_taa_exposure.fsh.
// Operates in Photon working linear Rec. 2020 HDR and writes `taa_history`
// (rgb = resolved Rec. 2020 HDR, a = pixel_age).

const TAA_OFFCENTER_REJECTION: f32 = 0.25;

fn taa_reinhard(rgb: vec3<f32>) -> vec3<f32> {
    return rgb / (rgb + vec3<f32>(1.0));
}

fn taa_reinhard_inv(rgb: vec3<f32>) -> vec3<f32> {
    return rgb / max(vec3<f32>(1.0) - rgb, vec3<f32>(1e-4));
}

fn taa_min5(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>, e: vec3<f32>) -> vec3<f32> {
    return min(a, min(b, min(c, min(d, e))));
}

fn taa_max5(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>, e: vec3<f32>) -> vec3<f32> {
    return max(a, max(b, max(c, max(d, e))));
}

// Reversed-Z 5x5 cross closest-fragment search (1 near, 0 far -> MAX depth is closest)
fn taa_closest_fragment(texel0: vec2<i32>, dims: vec2<i32>, rcp_dims: vec2<f32>) -> vec3<f32> {
    let max_t = dims - vec2<i32>(1);
    let t1 = clamp(texel0 + vec2<i32>(-2, -2), vec2<i32>(0), max_t);
    let t2 = clamp(texel0 + vec2<i32>( 2, -2), vec2<i32>(0), max_t);
    let t3 = clamp(texel0 + vec2<i32>(-2,  2), vec2<i32>(0), max_t);
    let t4 = clamp(texel0 + vec2<i32>( 2,  2), vec2<i32>(0), max_t);

    let d0 = textureLoad(scene_depth, texel0, 0);
    let d1 = textureLoad(scene_depth, t1, 0);
    let d2 = textureLoad(scene_depth, t2, 0);
    let d3 = textureLoad(scene_depth, t3, 0);
    let d4 = textureLoad(scene_depth, t4, 0);

    var best = select(vec3<f32>(vec2<f32>(t1), d1), vec3<f32>(vec2<f32>(texel0), d0), d0 >= d1);
    let p23 = select(vec3<f32>(vec2<f32>(t3), d3), vec3<f32>(vec2<f32>(t2), d2), d2 >= d3);
    best = select(p23, best, best.z >= p23.z);
    best = select(vec3<f32>(vec2<f32>(t4), d4), best, best.z >= d4);

    return vec3<f32>((best.xy + vec2<f32>(0.5)) * rcp_dims, best.z);
}

// AABB clipping from "Temporal Reprojection Anti-Aliasing in INSIDE" (1:1 with Photon)
fn taa_clip_aabb(history_col: vec3<f32>, min_col: vec3<f32>, max_col: vec3<f32>) -> vec3<f32> {
    let p_clip = 0.5 * (max_col + min_col);
    let e_clip = 0.5 * (max_col - min_col);
    let v_clip = history_col - p_clip;
    let v_unit = v_clip / max(e_clip, vec3<f32>(1e-3));
    let ma_unit = max_of3(abs(v_unit));
    return select(history_col, p_clip + v_clip / ma_unit, ma_unit > 1.0);
}

fn taa_load_working(texel: vec2<i32>, max_t: vec2<i32>) -> vec3<f32> {
    let c = max0_3(textureLoad(previous, clamp(texel, vec2<i32>(0), max_t), 0).rgb);
    return max0_3(rec709_to_working(c));
}

fn taa_neighborhood_clipping(
    texel: vec2<i32>,
    max_t: vec2<i32>,
    current_tm: vec3<f32>,
    history_tm: vec3<f32>,
    distance_factor: f32
) -> vec3<f32> {
    let a = rgb_to_ycocg(taa_reinhard(taa_load_working(texel + vec2<i32>(-1, -1), max_t)));
    let b = rgb_to_ycocg(taa_reinhard(taa_load_working(texel + vec2<i32>( 0, -1), max_t)));
    let c = rgb_to_ycocg(taa_reinhard(taa_load_working(texel + vec2<i32>( 1, -1), max_t)));
    let d = rgb_to_ycocg(taa_reinhard(taa_load_working(texel + vec2<i32>(-1,  0), max_t)));
    let e = rgb_to_ycocg(current_tm);
    let f = rgb_to_ycocg(taa_reinhard(taa_load_working(texel + vec2<i32>( 1,  0), max_t)));
    let g = rgb_to_ycocg(taa_reinhard(taa_load_working(texel + vec2<i32>(-1,  1), max_t)));
    let h = rgb_to_ycocg(taa_reinhard(taa_load_working(texel + vec2<i32>( 0,  1), max_t)));
    let i = rgb_to_ycocg(taa_reinhard(taa_load_working(texel + vec2<i32>( 1,  1), max_t)));

    // Soft min/max (cross + 3x3 average)
    var min_col = taa_min5(b, d, e, f, h);
    min_col = 0.5 * (min_col + taa_min5(min_col, a, c, g, i));

    var max_col = taa_max5(b, d, e, f, h);
    max_col = 0.5 * (max_col + taa_max5(max_col, a, c, g, i));

    // Variance clipping (exact Photon gamma = mix(0.75, 1.25, linear_step(0.25, 1.0, distance_factor)))
    let m1 = (a + b + c + d + e + f + g + h + i) * (1.0 / 9.0);
    let m2 = (a * a + b * b + c * c + d * d + e * e + f * f + g * g + h * h + i * i) * (1.0 / 9.0);
    let gamma = mix(0.75, 1.25, linear_step(0.25, 1.0, distance_factor));
    let sigma = sqrt(max0_3(m2 - m1 * m1));

    min_col = max(min_col, m1 - gamma * sigma);
    max_col = min(max_col, m1 + gamma * sigma);

    let clipped = taa_clip_aabb(rgb_to_ycocg(history_tm), min_col, max_col);
    return max0_3(ycocg_to_rgb(clipped));
}

fn compute(input: ComputeInput) {
    if (!input.in_bounds) {
        return;
    }

    let dims = vec2<i32>(textureDimensions(taa_history));
    let texel = vec2<i32>(input.cell.xy);
    if (texel.x >= dims.x || texel.y >= dims.y) {
        return;
    }

    let max_t = dims - vec2<i32>(1);
    let current_working = taa_load_working(texel, max_t);

    if (!taa || debug_view != 0u) {
        textureStore(taa_history, texel, vec4<f32>(current_working, 1.0));
        return;
    }

    let dims_f = vec2<f32>(dims);
    let rcp_dims = vec2<f32>(1.0) / max(dims_f, vec2<f32>(1.0));
    let uv = (vec2<f32>(texel) + vec2<f32>(0.5)) * rcp_dims;

    // Closest fragment in 5x5 cross for motion vector computation
    let closest = taa_closest_fragment(texel, dims, rcp_dims);
    var prev_uv: vec2<f32>;
    var distance_factor = 1.0;

    if (closest.z <= 0.0) {
        // Sky reprojection (camera rotation only, no translation parallax)
        let ray_dir = horizon_view_direction(closest.xy);
        let prev_clip = frame.previous_view_projection * vec4<f32>(ray_dir, 0.0);
        if (prev_clip.w > 1e-5) {
            let prev_ndc = prev_clip.xy / prev_clip.w;
            let prev_closest = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
            let velocity = closest.xy - prev_closest;
            prev_uv = uv - velocity;
        } else {
            prev_uv = vec2<f32>(-1.0);
        }
    } else {
        // Unjittered current position -> unjittered previous UV -> jitter-free motion vector
        let closest_view = screen_to_view_pos_mat(
            frame.projection_inverse,
            closest.xy,
            closest.z,
            frame.jitter,
            true
        );
        let closest_scene = (frame.view_inverse * vec4<f32>(closest_view, 1.0)).xyz;
        distance_factor = 1.0 - exp2(-0.025 * length(closest_view));

        let cur_unjit_uv = closest.xy - vec2<f32>(frame.jitter.x * 0.5, -frame.jitter.y * 0.5);
        let prev_closest = reproject_world_pos_mat(
            frame.previous_view_projection,
            frame.camera_motion,
            closest_scene,
            frame.previous_jitter,
            false
        ).xy;
        let velocity = cur_unjit_uv - prev_closest;
        prev_uv = uv - velocity;
    }

    let valid_history_frame = (frame.delta_time > 0.0)
        && ((frame.reset_reasons & (REASON_LOAD | REASON_RESET | REASON_WORLD | REASON_TELEPORT | REASON_SIZE)) == 0u);
    let in_bounds_prev = all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv <= vec2<f32>(1.0));

    var history_color = current_working;
    var pixel_age = 1.0;

    if (valid_history_frame && in_bounds_prev) {
        let prev_t = clamp(vec2<i32>(prev_uv * dims_f), vec2<i32>(0), max_t);
        let prev_age = textureLoad(taa_history_previous, prev_t, 0).a;
        if (prev_age > 0.0 && prev_age < 10000.0) {
            let sampled_hist = catmull_rom_filter_fast_tex(taa_history_previous, linear_sampler, prev_uv, 0.6).rgb;
            if (all(sampled_hist >= vec3<f32>(0.0)) && all(sampled_hist < vec3<f32>(65000.0))) {
                history_color = sampled_hist;
                pixel_age = min(prev_age + 1.0, 256.0);
            }
        }
    }

    let blend_weight = mix(0.35, 0.10, distance_factor);
    var alpha = max(rcp(pixel_age), blend_weight);

    let cur_tm = taa_reinhard(current_working);
    var hist_tm = taa_reinhard(history_color);
    hist_tm = taa_neighborhood_clipping(texel, max_t, cur_tm, hist_tm, distance_factor);

    // Offcenter rejection (reduces blur during fast camera motion)
    let pixel_offset = vec2<f32>(1.0) - abs(2.0 * fract(dims_f * clamp01_2(prev_uv)) - vec2<f32>(1.0));
    let offcenter_rej = sqrt(max0(pixel_offset.x * pixel_offset.y)) * TAA_OFFCENTER_REJECTION
        + (1.0 - TAA_OFFCENTER_REJECTION);

    alpha = 1.0 - (1.0 - alpha) * offcenter_rej;
    let resolved_tm = mix(hist_tm, cur_tm, clamp01(alpha));
    let resolved = max0_3(taa_reinhard_inv(clamp(resolved_tm, vec3<f32>(0.0), vec3<f32>(0.9999))));

    let safe_out = select(current_working, resolved, all(resolved >= vec3<f32>(0.0)) && all(resolved < vec3<f32>(65000.0)));
    textureStore(taa_history, texel, vec4<f32>(safe_out, max(pixel_age * offcenter_rej, 1.0)));
}
