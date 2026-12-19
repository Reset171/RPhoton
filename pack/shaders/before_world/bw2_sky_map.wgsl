// RPhoton before_world pass 2:
// Renders 383x216 omnidirectional sky_map (rgba16float) WITH volumetric & planar clouds,
// aurora, and crepuscular rays for reflections and SH lighting.
// Stores direct light_color at texel (383, 0) and ambient_color/sky_color at texel (383, 1).
// Ported 1:1 from Photon Shaders program/d0_sky_map.{vsh,fsh}.

fn compute(input: ComputeInput) {
    if (!input.in_bounds) {
        return;
    }

    let x = input.cell.x;
    let y = input.cell.y;
    let texel = vec2<i32>(i32(x), i32(y));

    if (x == u32(SKY_MAP_DATA_X)) {
        if (y == 0u) {
            let direct_col = frame_state_buf[FS_LIGHT_DIRECT].rgb;
            textureStore(sky_map, texel, vec4<f32>(max0_3(direct_col), 1.0));
        } else if (y == 1u) {
            var amb = frame_state_buf[FS_LIGHT_AMBIENT].rgb;
            if (frame.dimension != -1 && frame.dimension != 1) {
                let aurora_bot_amt = frame_state_buf[FS_LIGHT_AURORA];
                let aurora_top = frame_state_buf[FS_LIGHT_AURORA_TOP].rgb;
                let aurora_lit = mix(aurora_bot_amt.rgb, aurora_top, 0.25) * aurora_bot_amt.w;
                amb = compute_overworld_sky_color() + AURORA_CLOUD_LIGHTING * aurora_lit;
            }
            textureStore(sky_map, texel, vec4<f32>(max0_3(amb), 1.0));
        } else {
            textureStore(sky_map, texel, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        }
        return;
    }

    let uv = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5)) / vec2<f32>(SKY_MAP_TEX_W, SKY_MAP_TEX_H);
    let ray_dir = sky_map_dir_from_uv(uv);

    var col = vec3<f32>(0.0);
    if (frame.dimension == -1) {
        col = render_nether_sky();
    } else if (frame.dimension == 1) {
        col = render_end_sky(ray_dir, false);
    } else {
        let sun_col = frame_state_buf[FS_LIGHT_SUN].rgb;
        let moon_col = frame_state_buf[FS_LIGHT_MOON].rgb;
        let sky_col = compute_overworld_sky_color();
        let time_misc = frame_state_buf[FS_TIME_MISC];
        let aurora_bot_amt = frame_state_buf[FS_LIGHT_AURORA];
        let aurora_top = frame_state_buf[FS_LIGHT_AURORA_TOP].rgb;
        let params = unpack_clouds_parameters(
            frame_state_buf[FS_CLOUDS_0],
            frame_state_buf[FS_CLOUDS_1],
            frame_state_buf[FS_CLOUDS_2],
            frame_state_buf[FS_CLOUDS_3],
            frame_state_buf[FS_CLOUDS_4]
        );

        let atmosphere = atmosphere_scattering_sun_moon(
            ray_dir,
            sun_col,
            frame.sun_direction,
            moon_col,
            frame.moon_direction,
            time_misc.w,
            frame.rain,
            frame.moon_phase
        );

        let dither_texel = vec2<f32>(f32(x % 187u), f32(y));
        let dither = interleaved_gradient_noise(dither_texel);

        var c_res = clouds_not_hit();
        if (!blocky_clouds) {
            let air_viewer_pos = vec3<f32>(0.0, PLANET_RADIUS, 0.0);
            c_res = draw_clouds(
                air_viewer_pos,
                ray_dir,
                atmosphere,
                -1.0,
                dither,
                true,
                sun_col,
                moon_col,
                sky_col,
                params
            );
        }

        let aurora = draw_aurora(ray_dir, dither, aurora_bot_amt.w, aurora_bot_amt.rgb, aurora_top, frame.time);
        var clouds_and_aurora = vec4<f32>(
            c_res.scattering.rgb + aurora * c_res.transmittance,
            c_res.transmittance
        );

        let crep = draw_crepuscular_rays(ray_dir, false, 0.5, sun_col, moon_col, params);
        clouds_and_aurora *= crep.w;
        clouds_and_aurora = vec4<f32>(clouds_and_aurora.rgb + crep.rgb, clouds_and_aurora.w);

        col = render_overworld_sky_composed(
            ray_dir,
            atmosphere,
            clouds_and_aurora,
            c_res.apparent_distance,
            false,
            false
        );

        // Apply analytic fog over sky_map (1:1 with Photon d0_sky_map.fsh:160-170)
        let aurora_lit = mix(aurora_bot_amt.rgb, aurora_top, 0.25) * aurora_bot_amt.w;
        let sky_amb = sky_col + AURORA_CLOUD_LIGHTING * aurora_lit;
        let direct_col = frame_state_buf[FS_LIGHT_DIRECT].rgb;
        let fog_params = unpack_fog_parameters(
            frame_state_buf[FS_FOG_RAYLEIGH],
            frame_state_buf[FS_FOG_MIE_SCAT],
            frame_state_buf[FS_FOG_MIE_EXT]
        );
        let sky_fog = air_fog_analytic(
            frame.camera_position,
            frame.camera_position + ray_dir,
            true,
            frame.eye_light_smooth.y,
            frame.eye_light_smooth.y,
            1.0,
            frame.render_distance,
            fog_params,
            frame.light_direction,
            frame.sun_direction.y,
            direct_col,
            sky_amb,
            frame.rain,
            frame.blindness,
            frame.darkness_factor,
            sea_level,
            overworld_fog_intensity
        );
        col = col * sky_fog.transmittance + sky_fog.scattering;
    }

    textureStore(sky_map, texel, vec4<f32>(max0_3(col), 1.0));
}
