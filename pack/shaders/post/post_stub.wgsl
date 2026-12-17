// RPhoton [[post]] pass (Step 3 scaffold + debug_view inspector for scattering LUT & normals).

fn post(input: PostInput) -> vec4<f32> {
    if (debug_view == DEBUG_SCATTERING_LUT) {
        let sx = clamp(u32(input.uv.x * 32.0), 0u, 31u);
        let sy = clamp(u32(input.uv.y * 64.0), 0u, 63u);
        let sz = 16u;
        let val = scattering_buf[scattering_lut_index(sx, sy, sz)].rgb;
        return vec4<f32>(max0_3(working_to_rec709(val)), 1.0);
    }
    if (debug_view == DEBUG_SURFACE_NORMAL) {
        let surf = surface_at(vec2<i32>(input.pixel));
        if (surf.present) {
            return vec4<f32>(surf.normal * 0.5 + vec3<f32>(0.5), 1.0);
        }
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    if (debug_view == DEBUG_WEATHER) {
        let w = frame_state_buf[FS_WEATHER_STATE];
        return vec4<f32>(clamp01_3(w.xyz), 1.0);
    }
    return vec4<f32>(max0_3(input.color.rgb), 1.0);
}
