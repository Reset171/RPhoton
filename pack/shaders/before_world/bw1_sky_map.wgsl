// RPhoton before_world pass 1:
// Renders 191x108 omnidirectional sky_map (rgba16float) for reflections and SH lighting,
// and stores direct light_color at texel (191, 0) and ambient_color at texel (191, 1).
// Ported 1:1 from Photon Shaders program/d0_sky_map.{vsh,fsh}.

fn compute(input: ComputeInput) {
    if (!input.in_bounds) {
        return;
    }

    let x = input.cell.x;
    let y = input.cell.y;
    let texel = vec2<i32>(i32(x), i32(y));

    if (x == 191u) {
        if (y == 0u) {
            let direct_col = frame_state_buf[FS_LIGHT_DIRECT].rgb;
            textureStore(sky_map, texel, vec4<f32>(max0_3(direct_col), 1.0));
        } else if (y == 1u) {
            var amb = frame_state_buf[FS_LIGHT_AMBIENT].rgb;
            if (frame.dimension != -1 && frame.dimension != 1) {
                // Overworld ambient_color (exact 1:1 with d0_sky_map.vsh:108-156)
                let sky_dir = normalize(vec3<f32>(0.0, 1.0, -0.8));
                let sun_col = frame_state_buf[FS_LIGHT_SUN].rgb;
                let moon_col = frame_state_buf[FS_LIGHT_MOON].rgb;
                let sat_boost = frame_state_buf[FS_TIME_MISC].w;
                let weather_col = amb;

                amb = atmosphere_scattering_sun_moon(
                    sky_dir,
                    sun_col,
                    frame.sun_direction,
                    moon_col,
                    frame.moon_direction,
                    sat_boost,
                    frame.rain,
                    frame.moon_phase
                );
                amb = TAU * amb * 1.13;
                amb = mix(amb, TAU * weather_col, frame.rain);

                let aurora_bot_amt = frame_state_buf[FS_LIGHT_AURORA];
                let aurora_top = frame_state_buf[FS_LIGHT_AURORA_TOP].rgb;
                let aurora_lighting = mix(aurora_bot_amt.rgb, aurora_top, 0.25) * aurora_bot_amt.w;
                amb += AURORA_CLOUD_LIGHTING * aurora_lighting;
            }
            textureStore(sky_map, texel, vec4<f32>(max0_3(amb), 1.0));
        } else {
            textureStore(sky_map, texel, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        }
        return;
    }

    let uv = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5)) / vec2<f32>(192.0, 108.0);
    let ray_dir = unproject_sky(uv);

    var col = vec3<f32>(0.0);
    if (frame.dimension == -1) {
        col = render_nether_sky();
    } else if (frame.dimension == 1) {
        col = render_end_sky(ray_dir, false);
    } else {
        let dither_texel = vec2<f32>(f32(x % 187u), f32(y));
        let dither = interleaved_gradient_noise(dither_texel);
        col = render_overworld_sky(ray_dir, dither, false, false);
    }

    textureStore(sky_map, texel, vec4<f32>(max0_3(col), 1.0));
}
