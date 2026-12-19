// RPhoton [[post]] compute pass 2:
// Full-resolution temporal upscaling, layer-velocity reprojection, reversed-Z disocclusion,
// and Hybrid Reconstruction Antialiasing neighborhood clamping for clouds.
// Writes `clouds_history` (scale = 1.0) and `clouds_data` (scale = 0.5: x=apparent_dist,
// y=pixel_age, z=ambient_scattering, w=min_2x2_reversed_depth for next-frame disocclusion).
// Ported 1:1 from Photon Shaders program/d2_clouds_upscaling.fsh.

fn min5_v4(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>, e: vec4<f32>) -> vec4<f32> {
    return min(a, min(b, min(c, min(d, e))));
}

fn max5_v4(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>, e: vec4<f32>) -> vec4<f32> {
    return max(a, max(b, max(c, max(d, e))));
}

fn reproject_clouds_uv(uv: vec2<f32>, distance_to_cloud: f32, daylight_cycle_on: f32) -> vec3<f32> {
    let world_dir = horizon_view_direction(uv);
    var cloud_pos = world_dir * distance_to_cloud;

    let air_cloud_pos = vec3<f32>(
        0.0,
        clouds_scale * (frame.camera_position.y - sea_level) + PLANET_RADIUS,
        0.0
    ) + clouds_scale * cloud_pos;
    let r = length(air_cloud_pos);

    var velocity: vec3<f32>;
    if (r < CLOUDS_ALTOCUMULUS_RADIUS) {
        let a = CLOUDS_CUMULUS_WIND_ANGLE * DEGREE;
        velocity = CLOUDS_CUMULUS_WIND_SPEED * vec3<f32>(cos(a), 0.0, sin(a));
    } else if (r < CLOUDS_CIRRUS_RADIUS) {
        let a = CLOUDS_ALTOCUMULUS_WIND_ANGLE * DEGREE;
        velocity = CLOUDS_ALTOCUMULUS_WIND_SPEED * vec3<f32>(cos(a), 0.0, sin(a));
    } else {
        let a = CLOUDS_CIRRUS_WIND_ANGLE * DEGREE;
        velocity = CLOUDS_CIRRUS_WIND_SPEED * vec3<f32>(cos(a), 0.0, sin(a));
    }

    cloud_pos += velocity * frame.delta_time * rcp(clouds_scale) * daylight_cycle_on;

    let prev_clip = frame.previous_view_projection * vec4<f32>(cloud_pos + frame.camera_motion, 1.0);
    if (prev_clip.w <= 1e-6) {
        return vec3<f32>(-1.0, -1.0, -1.0);
    }
    let ndc = prev_clip.xyz / prev_clip.w;
    let prev_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    return vec3<f32>(prev_uv, ndc.z);
}

fn compute(input: ComputeInput) {
    let full_dims = textureDimensions(clouds_history);
    if (!input.in_bounds || input.cell.x >= full_dims.x || input.cell.y >= full_dims.y) {
        return;
    }

    let dst_texel = vec2<i32>(i32(input.cell.x), i32(input.cell.y));
    let full_dims_f = vec2<f32>(full_dims);
    let uv = (vec2<f32>(dst_texel) + vec2<f32>(0.5)) / full_dims_f;

    let half_dims = textureDimensions(clouds_data);
    let write_half = ((input.cell.x & 1u) == 0u) && ((input.cell.y & 1u) == 0u)
        && ((input.cell.x >> 1u) < half_dims.x) && ((input.cell.y >> 1u) < half_dims.y);
    let half_texel = vec2<i32>(i32(input.cell.x >> 1u), i32(input.cell.y >> 1u));

    // Reversed-Z 2x2 minimum (farthest) depth: 0.0 if any pixel in the 2x2 quad sees sky,
    // preventing permanent disocclusion halos along terrain/foliage silhouettes.
    var min_depth_2x2 = 0.0;
    if (write_half) {
        let g_uv = (vec2<f32>(dst_texel) + vec2<f32>(1.0)) / full_dims_f;
        let d2x2 = textureGather(opaque_depth, nearest_sampler, g_uv);
        min_depth_2x2 = min_of4(d2x2);
    }

    if (frame.dimension == -1 || frame.dimension == 1) {
        textureStore(clouds_history, dst_texel, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        if (write_half) {
            textureStore(clouds_data, half_texel, vec4<f32>(32000.0, 0.0, 0.0, min_depth_2x2));
        }
        return;
    }

    let raw_dims = vec2<i32>(textureDimensions(clouds_raw, 0));
    let src_texel = clamp(dst_texel / CLOUDS_TEMPORAL_UPSCALING, vec2<i32>(0), raw_dims - vec2<i32>(1));

    var current = textureLoad(clouds_raw, src_texel, 0);
    let current_data = textureLoad(clouds_raw_data, src_texel, 0).xy;
    let depth = textureLoad(opaque_depth, dst_texel, 0);

    var apparent_distance = current_data.x;
    var ambient_scattering = current_data.y;

    let time_flags = frame_state_buf[FS_TIME_FLAGS];
    let daylight_cycle_on = time_flags.x;
    let world_age_jumped = time_flags.y > 0.5;
    let history_reset = (frame.delta_time <= 0.0)
        || ((frame.reset_reasons & (REASON_LOAD | REASON_RESET | REASON_WORLD | REASON_TELEPORT | REASON_SIZE)) != 0u)
        || world_age_jumped;

    // Closest cloud distance between current frame and 4x4 full-res (2x2 half-res) area of previous frame
    var closest_distance = apparent_distance;
    if (!history_reset) {
        let prev_d = textureGather(0, clouds_data_previous, nearest_sampler, uv);
        let d0 = select(32000.0, prev_d.x, prev_d.x > 0.0);
        let d1 = select(32000.0, prev_d.y, prev_d.y > 0.0);
        let d2 = select(32000.0, prev_d.z, prev_d.z > 0.0);
        let d3 = select(32000.0, prev_d.w, prev_d.w > 0.0);
        closest_distance = min(apparent_distance, min(min(d0, d1), min(d2, d3)));
    }

    // Early exit only when clouds are covered by closer opaque terrain for this pixel
    // AND (for half-res clouds_data owners) the entire 2x2 quad is covered.
    // Otherwise keep running reprojection & pixel_age increment for clouds_data while
    // writing `current` into clouds_history for the terrain pixel itself.
    var terrain_covers_pixel = false;
    if (depth > 0.0) {
        let view_dist_sq = length_squared3(view_position(uv, depth));
        if (view_dist_sq < sqr(closest_distance)) {
            terrain_covers_pixel = true;
        }
    }
    var terrain_covers_quad = terrain_covers_pixel;
    if (write_half) {
        terrain_covers_quad = false;
        if (min_depth_2x2 > 0.0) {
            let quad_uv = (vec2<f32>(dst_texel) + vec2<f32>(1.0)) / full_dims_f;
            let min_dist_sq = length_squared3(view_position(quad_uv, min_depth_2x2));
            if (min_dist_sq < sqr(closest_distance)) {
                terrain_covers_quad = true;
            }
        }
    }
    if (terrain_covers_pixel && (!write_half || terrain_covers_quad)) {
        textureStore(clouds_history, dst_texel, current);
        if (write_half) {
            textureStore(clouds_data, half_texel, vec4<f32>(32000.0, 0.0, 0.0, min_depth_2x2));
        }
        return;
    }

    // Reproject clouds to previous frame (reproject_clouds_uv returns -1.0 when prev_clip.w <= 1e-6;
    // do NOT reject reproj.z < 0.0 because clouds beyond far_plane project to negative reversed-Z!)
    let reproj = reproject_clouds_uv(uv, closest_distance, daylight_cycle_on);
    let previous_uv = reproj.xy;

    var disocclusion = history_reset
        || (previous_uv.x < 0.0 || previous_uv.x > 1.0 || previous_uv.y < 0.0 || previous_uv.y > 1.0);

    var history = current;
    var history_data = vec4<f32>(apparent_distance, 0.0, ambient_scattering, 0.0);

    if (!disocclusion) {
        history = max(
            catmull_rom_filter_fast_tex(clouds_history_previous, linear_sampler, previous_uv, 0.5),
            vec4<f32>(0.0)
        );
        history_data = textureSampleLevel(clouds_data_previous, linear_sampler, previous_uv, 0.0);

        // Previous-frame closest terrain depth check via nearest_sampler (avoid smearing horizon terrain into sky)
        let prev_depth = textureSampleLevel(clouds_data_previous, nearest_sampler, previous_uv, 0.0).w;
        if (prev_depth > 0.0) {
            let prev_view = screen_to_view_pos_mat(
                frame.projection_inverse,
                previous_uv,
                prev_depth,
                vec2<f32>(0.0),
                false
            );
            if (length_squared3(prev_view) < sqr(closest_distance)) {
                disocclusion = true;
            }
        }
        // Guard against zero-initialized history or corrupted values
        if (history_data.y <= 0.0 || !(history.x >= 0.0 && history.y >= 0.0 && history.z >= 0.0 && history.w >= 0.0)) {
            disocclusion = true;
        }
    }

    if (disocclusion) {
        history = current;
    }

    // Neighborhood clamping when moving quickly relative to clouds
    let dt = max(frame.delta_time, 1e-4);
    let velocity_sq = length_squared3(frame.camera_motion) / sqr(dt);
    var velocity_factor = 75.0 * velocity_sq / max(sqr(closest_distance), EPS);
    velocity_factor = velocity_factor / (velocity_factor + 1.0);

    if (velocity_factor > 0.1 && !disocclusion) {
        let max_raw = raw_dims - vec2<i32>(1);
        let a = textureLoad(clouds_raw, clamp(src_texel + vec2<i32>(-1, -1), vec2<i32>(0), max_raw), 0);
        let b = textureLoad(clouds_raw, clamp(src_texel + vec2<i32>( 0, -1), vec2<i32>(0), max_raw), 0);
        let c = textureLoad(clouds_raw, clamp(src_texel + vec2<i32>( 1, -1), vec2<i32>(0), max_raw), 0);
        let d = textureLoad(clouds_raw, clamp(src_texel + vec2<i32>(-1,  0), vec2<i32>(0), max_raw), 0);
        let f = textureLoad(clouds_raw, clamp(src_texel + vec2<i32>( 1,  0), vec2<i32>(0), max_raw), 0);
        let g = textureLoad(clouds_raw, clamp(src_texel + vec2<i32>(-1,  1), vec2<i32>(0), max_raw), 0);
        let h = textureLoad(clouds_raw, clamp(src_texel + vec2<i32>( 0,  1), vec2<i32>(0), max_raw), 0);
        let i_s = textureLoad(clouds_raw, clamp(src_texel + vec2<i32>( 1,  1), vec2<i32>(0), max_raw), 0);
        let e = current;

        var aabb_min = min5_v4(b, d, e, f, h);
        aabb_min = max((aabb_min + min5_v4(aabb_min, a, c, g, i_s)) * 0.5, vec4<f32>(0.0));

        var aabb_max = max5_v4(b, d, e, f, h);
        aabb_max = max((aabb_max + max5_v4(aabb_max, a, c, g, i_s)) * 0.5, vec4<f32>(0.0));

        history = mix(history, clamp(history, aabb_min, aabb_max), velocity_factor);
    }

    let apparent_distance_history = select(history_data.x, apparent_distance, disocclusion);

    // 4x4 checkerboard upscaling
    let offset_0 = dst_texel % CLOUDS_TEMPORAL_UPSCALING;
    let offset_1 = clouds_checkerboard_offset_4x4(frame.frame_index & 15u);
    if ((offset_0.x != offset_1.x || offset_0.y != offset_1.y) && !disocclusion) {
        current = history;
        apparent_distance = min(apparent_distance, apparent_distance_history);
        ambient_scattering = history_data.z;
    }

    let pixel_age = select(max0(history_data.y), 0.0, disocclusion);
    var history_weight = 1.0 - rcp(max(pixel_age - 16.0, 1.0));

    // Offcenter rejection (matches Photon #ifndef TAAU)
    let px_center_off = vec2<f32>(1.0) - abs(fract(previous_uv * full_dims_f) * 2.0 - vec2<f32>(1.0));
    let offcenter_rej = mix(1.0, sqrt(max0(px_center_off.x * px_center_off.y)), history_weight);
    history_weight *= offcenter_rej;

    if (terrain_covers_pixel) {
        textureStore(clouds_history, dst_texel, current);
    } else {
        let out_clouds = max(mix(current, history, history_weight), vec4<f32>(0.0));
        textureStore(clouds_history, dst_texel, vec4<f32>(out_clouds.rgb, clamp01(out_clouds.w)));
    }

    if (write_half) {
        let out_dist = mix(apparent_distance, apparent_distance_history, history_weight);
        let out_age = min(pixel_age + 1.0, CLOUDS_ACCUMULATION_LIMIT);
        let out_amb = mix(ambient_scattering, history_data.z, history_weight);
        textureStore(clouds_data, half_texel, vec4<f32>(clamp(out_dist, 0.0, 32000.0), out_age, clamp(out_amb, 0.0, 32000.0), min_depth_2x2));
    }
}
