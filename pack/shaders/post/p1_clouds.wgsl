// RPhoton [[post]] compute pass 1:
// Quarter-resolution (scale = 0.25) 4x4 checkerboard volumetric & planar clouds,
// crepuscular rays, and aurora raymarcher.
// Writes `clouds_raw` (rgb = scattering, a = transmittance) and
// `clouds_raw_data` (x = apparent_distance / clouds_scale, y = ambient_scattering).
// Ported 1:1 from Photon Shaders program/d1_clouds.{vsh,fsh}.

fn depth_min_4x4_reversed_z(texel: vec2<i32>, full_dims: vec2<f32>) -> f32 {
    let base = vec2<f32>(texel * CLOUDS_TEMPORAL_UPSCALING) + vec2<f32>(2.0);
    let rcp_dims = vec2<f32>(1.0) / full_dims;
    let d0 = textureGather(opaque_depth, nearest_sampler, (base + vec2<f32>(-1.0, -1.0)) * rcp_dims);
    let d1 = textureGather(opaque_depth, nearest_sampler, (base + vec2<f32>( 1.0, -1.0)) * rcp_dims);
    let d2 = textureGather(opaque_depth, nearest_sampler, (base + vec2<f32>(-1.0,  1.0)) * rcp_dims);
    let d3 = textureGather(opaque_depth, nearest_sampler, (base + vec2<f32>( 1.0,  1.0)) * rcp_dims);
    return min(min(min_of4(d0), min_of4(d1)), min(min_of4(d2), min_of4(d3)));
}

fn compute(input: ComputeInput) {
    let raw_dims = textureDimensions(clouds_raw);
    if (!input.in_bounds || input.cell.x >= raw_dims.x || input.cell.y >= raw_dims.y) {
        return;
    }

    let texel = vec2<i32>(i32(input.cell.x), i32(input.cell.y));

    if (frame.dimension == -1 || frame.dimension == 1) {
        textureStore(clouds_raw, texel, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(clouds_raw_data, texel, vec4<f32>(1e6, 0.0, 0.0, 0.0));
        return;
    }

    let full_dims_i = vec2<i32>(textureDimensions(opaque_depth, 0));
    let full_dims_f = vec2<f32>(full_dims_i);

    let cb_offset = clouds_checkerboard_offset_4x4(frame.frame_index & 15u);
    let cb_pos = clamp(
        texel * CLOUDS_TEMPORAL_UPSCALING + cb_offset,
        vec2<i32>(0),
        full_dims_i - vec2<i32>(1)
    );
    let new_uv = (vec2<f32>(cb_pos) + vec2<f32>(0.5)) / full_dims_f;

    // Farthest depth in 4x4 block (reversed-Z: 0.0 = sky, 1.0 = near)
    let depth_farthest = depth_min_4x4_reversed_z(texel, full_dims_f);
    let ray_dir = horizon_view_direction(new_uv);

    let distance_to_terrain = select(
        length(view_position(new_uv, depth_farthest)) * clouds_scale,
        -1.0,
        depth_farthest == 0.0
    );

    let ray_origin = vec3<f32>(
        0.0,
        clouds_scale * (frame.camera_position.y - sea_level) + PLANET_RADIUS,
        0.0
    );

    let sun_col = frame_state_buf[FS_LIGHT_SUN].rgb;
    let moon_col = frame_state_buf[FS_LIGHT_MOON].rgb;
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

    // Exact geometric early-out before atmosphere LUT + cloud layers when looking below
    // cloud shells (into ground/planet or terrain closer than the lowest cloud shell).
    var need_clouds = true;
    if (!blocky_clouds) {
        let r_origin = ray_origin.y;
        let planet_hit = intersect_sphere_ray(ray_origin, ray_dir, min(r_origin - 10.0, PLANET_RADIUS)).y >= 0.0;
        let need_nlc = clouds_noctilucent
            && params.noctilucent_amount >= EPS
            && pulse(frame.sun_direction.y, -0.10, 0.1) >= EPS
            && !(planet_hit && r_origin < CLOUDS_NOCTILUCENT_RADIUS);
        if (distance_to_terrain > 0.0) {
            // Congestus always skips terrain pixels; lowest cloud shell is cumulus.
            let blocked_by_terrain = r_origin < CLOUDS_CUMULUS_RADIUS
                && (planet_hit || distance_to_terrain < intersect_sphere_ray(ray_origin, ray_dir, CLOUDS_CUMULUS_RADIUS).y);
            need_clouds = !blocked_by_terrain || need_nlc;
        } else if (planet_hit) {
            let has_congestus = clouds_cumulus_congestus && params.cumulus_congestus_blend > EPS;
            let min_sky_r = select(CLOUDS_CUMULUS_RADIUS, CLOUDS_CONGESTUS_RADIUS, has_congestus);
            need_clouds = r_origin >= min_sky_r || need_nlc;
        }
    }
    let need_crep = crepuscular_rays_on && !blocky_clouds
        && params.crepuscular_rays_amount >= EPS && distance_to_terrain <= 0.0;
    let need_aurora = aurora_bot_amt.w >= 0.01 && ray_dir.y > 0.001;

    let no_hit_dist = clamp(1e5 * rcp(clouds_scale), 0.0, 32000.0);
    if (!need_clouds && !need_crep && !need_aurora) {
        textureStore(clouds_raw, texel, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(clouds_raw_data, texel, vec4<f32>(no_hit_dist, 0.0, 0.0, 0.0));
        return;
    }

    var dither = textureLoad(noise, cb_pos & vec2<i32>(511), 0).b;
    dither = r1_seed(i32(frame.frame_index / 16u), dither);

    var clouds = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    var apparent_dist = no_hit_dist;
    var ambient_scat = 0.0;

    if (need_clouds) {
        let sky_col = textureLoad(sky_map, vec2<i32>(191, 1), 0).rgb;
        let clear_sky = atmosphere_scattering_sun_moon(
            ray_dir,
            sun_col,
            frame.sun_direction,
            moon_col,
            frame.moon_direction,
            time_misc.w,
            frame.rain,
            frame.moon_phase
        );
        if (blocky_clouds) {
            let terrain_dist_blocks = select(
                length(view_position(new_uv, depth_farthest)),
                frame.render_distance,
                depth_farthest == 0.0
            );
            let light_dither = interleaved_gradient_noise_t(vec2<f32>(cb_pos), frame.frame_index);
            let res = raymarch_blocky_clouds(
                frame.camera_position,
                ray_dir,
                terrain_dist_blocks,
                depth_farthest == 0.0,
                clear_sky,
                sun_col,
                moon_col,
                sky_col,
                time_misc.x,
                dither,
                light_dither
            );
            clouds = vec4<f32>(res.scattering.rgb, res.transmittance);
            apparent_dist = res.apparent_distance;
            ambient_scat = res.scattering.w;
        } else {
            let res = draw_clouds(
                ray_origin,
                ray_dir,
                clear_sky,
                distance_to_terrain,
                dither,
                false,
                sun_col,
                moon_col,
                sky_col,
                params
            );
            clouds = vec4<f32>(res.scattering.rgb, res.transmittance);
            apparent_dist = res.apparent_distance * rcp(clouds_scale);
            ambient_scat = res.scattering.w;
        }
    }

    // Crepuscular rays
    if (need_crep) {
        let crep = draw_crepuscular_rays(
            ray_dir,
            false,
            dither,
            sun_col,
            moon_col,
            params
        );
        clouds *= crep.w;
        clouds = vec4<f32>(clouds.rgb + crep.rgb, clouds.w);
    }

    // Aurora
    if (need_aurora) {
        let aurora = draw_aurora(ray_dir, dither, aurora_bot_amt.w, aurora_bot_amt.rgb, aurora_top, frame.time);
        clouds = vec4<f32>(clouds.rgb + aurora * clouds.w, clouds.w);
    }

    // Sanitize against NaN/Inf before writing into temporal pipeline
    let safe_rgb = clamp(clouds.rgb, vec3<f32>(0.0), vec3<f32>(65000.0));
    let safe_a = clamp01(clouds.w);
    textureStore(clouds_raw, texel, vec4<f32>(safe_rgb, safe_a));
    textureStore(clouds_raw_data, texel, vec4<f32>(clamp(apparent_dist, 0.0, 32000.0), clamp(ambient_scat, 0.0, 32000.0), 0.0, 0.0));
}
