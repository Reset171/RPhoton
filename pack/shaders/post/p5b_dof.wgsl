// RPhoton [[post]] pass 5b: Optional Vogel-disk Depth of Field.
// Fast bypass when dof_on is disabled (Photon default).
// Ported 1:1 from Photon Shaders program/c2_dof.fsh (adapted to reversed-Z depth).

const DOF_SAMPLES: i32 = 16;

fn post(input: PostInput) -> vec4<f32> {
    if (!dof_on || debug_view != 0u) {
        return input.color;
    }

    let texel = vec2<i32>(input.pixel);
    let depth = input.depth;
    let lin_z = linearize_depth_proj(frame.projection_inverse, depth);

    // Focus distance: auto-focus reads smoothed center linear depth from FS_EXPOSURE.w
    var focus_z = dof_focus;
    if (focus_z < 0.0) {
        let exp_state = frame_state_buf[FS_EXPOSURE];
        if (exp_state.y > 0.5 && exp_state.w > 0.05) {
            focus_z = exp_state.w;
        } else {
            let center_t = vec2<i32>(frame.resolution * 0.5);
            let center_d = textureLoad(scene_depth, center_t, 0);
            focus_z = linearize_depth_proj(frame.projection_inverse, center_d);
        }
    }

    // Reconstruct GL-equivalent normalized depth difference for 1:1 Photon CoC scale
    let near_p = 0.05;
    let far_p = max(frame.render_distance, 32.0);
    let gl_d = clamp01((far_p * (lin_z - near_p)) / max(lin_z * (far_p - near_p), EPS));
    let gl_f = clamp01((far_p * (focus_z - near_p)) / max(focus_z * (far_p - near_p), EPS));

    let aspect = frame.resolution.x / max(frame.resolution.y, 1.0);
    let coc = min(abs(gl_d - gl_f), 0.1) * (DOF_INTENSITY * 0.2 / 1.37)
        * vec2<f32>(1.0, aspect) * abs(frame.projection[1].y);

    if (max_of2(coc) < 1e-4) {
        return input.color;
    }

    let blue_n = textureLoad(noise, texel & vec2<i32>(511), 0).b;
    let theta = r1_seed(i32(frame.frame_index), blue_n) * TAU;
    let px = vec2<f32>(1.0) / max(frame.resolution, vec2<f32>(1.0));
    let uv_max = vec2<f32>(1.0) - 2.0 * px;

    var acc = vec3<f32>(0.0);
    for (var i: i32 = 0; i < DOF_SAMPLES; i = i + 1) {
        let off = vogel_disc_sample(i, DOF_SAMPLES, theta);
        let sample_uv = clamp(input.uv + off * coc, vec2<f32>(0.0), uv_max);
        acc += max0_3(textureSampleLevel(previous, linear_sampler, sample_uv, 0.0).rgb);
    }
    return vec4<f32>(acc * rcp(f32(DOF_SAMPLES)), 1.0);
}
