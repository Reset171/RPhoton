// RPhoton [[post]] pass 20 (fragment -> previous):
// Camera-velocity Motion Blur (optional, disabled by default).
// Ported 1:1 from Photon Shaders program/c20_motion_blur.fsh.

const MOTION_BLUR_SAMPLES: u32 = 20u;

fn post(input: PostInput) -> vec4<f32> {
    if (!motion_blur_on || debug_view != 0u) {
        return input.color;
    }

    let dims = vec2<i32>(textureDimensions(previous, 0));
    let dims_f = vec2<f32>(dims);
    let max_t = dims - vec2<i32>(1);

    let depth = input.depth;
    var prev_uv = input.uv;
    var valid_prev = true;

    if (depth <= 0.0) {
        let ray_dir = horizon_view_direction(input.uv);
        let prev_clip = frame.previous_view_projection * vec4<f32>(ray_dir, 0.0);
        if (prev_clip.w > 1e-5) {
            let prev_ndc = prev_clip.xy / prev_clip.w;
            prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
        } else {
            valid_prev = false;
        }
    } else {
        let view_pos = screen_to_view_pos_mat(
            frame.projection_inverse,
            input.uv,
            depth,
            frame.jitter,
            true
        );
        let scene_pos = (frame.view_inverse * vec4<f32>(view_pos, 1.0)).xyz;
        let prev_reproj = reproject_world_pos_mat(
            frame.previous_view_projection,
            frame.camera_motion,
            scene_pos,
            frame.previous_jitter,
            false
        );
        if (prev_reproj.x < -1.5 && prev_reproj.y < -1.5) {
            valid_prev = false;
        } else {
            prev_uv = prev_reproj.xy;
        }
    }

    let cur_unjit = select(
        input.uv - vec2<f32>(frame.jitter.x * 0.5, -frame.jitter.y * 0.5),
        input.uv,
        depth <= 0.0
    );
    let velocity = select(
        vec2<f32>(0.0),
        clamp(cur_unjit - prev_uv, vec2<f32>(-0.25), vec2<f32>(0.25)),
        valid_prev
    );
    let increment = (0.5 * MOTION_BLUR_INTENSITY / f32(MOTION_BLUR_SAMPLES)) * velocity;

    var pos = input.uv;
    var color_sum = vec3<f32>(0.0);
    var weight_sum = 0.0;

    for (var i: u32 = 0u; i < MOTION_BLUR_SAMPLES; i = i + 1u) {
        let in_screen = all(pos >= vec2<f32>(0.0)) && all(pos <= vec2<f32>(1.0));
        if (in_screen) {
            let tap = clamp(vec2<i32>(pos * dims_f), vec2<i32>(0), max_t);
            color_sum += textureLoad(previous, tap, 0).rgb;
            weight_sum += 1.0;
        }
        pos += increment;
    }

    let out_rgb = select(input.color.rgb, color_sum * rcp(weight_sum), weight_sum > 0.0);
    return vec4<f32>(clamp01_3(out_rgb), 1.0);
}
