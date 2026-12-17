// RPhoton [sky] stage (Step 3 scaffold; full atmosphere, stars, moon, sun, aurora in Step 4).

fn sky(input: SkyInput) -> vec4<f32> {
    let valid = frame_state_buf[FS_WEATHER_MISC2].w;
    let base = input.color.rgb * max(valid, 1.0);
    return vec4<f32>(max0_3(base), 1.0);
}
