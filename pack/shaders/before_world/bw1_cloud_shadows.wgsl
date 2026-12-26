// RPhoton before_world pass 1:
// Precomputes 512x512 cloud_shadow_map (rgba16float):
// - R: total cloud shadow transmittance (cumulus + altocumulus + cirrus)
// - G: cumulus-only shadow transmittance (used by crepuscular rays)
// - B: local cumulus coverage map (precomputed to accelerate cumulus raymarching)
// Ported 1:1 from Photon Shaders program/p0_clouds_prep.fsh & include/lighting/cloud_shadows.glsl.

fn compute(input: ComputeInput) {
    if (!input.in_bounds) {
        return;
    }

    let texel = vec2<i32>(i32(input.cell.x), i32(input.cell.y));
    if (frame.dimension == -1 || frame.dimension == 1) {
        textureStore(cloud_shadow_map, texel, vec4<f32>(1.0, 1.0, 0.0, 1.0));
        return;
    }

    // 2x2 temporal checkerboard update (4x cheaper steady-state cost; full rebuild on resets/teleports)
    let full_update = frame.reset_reasons != 0u || frame.frame_index == 0u || length_squared3(frame.camera_motion) > 1.0;
    let phase = frame.frame_index & 3u;
    let update_this = ((input.cell.x & 1u) == (phase & 1u))
        && ((input.cell.y & 1u) == ((phase >> 1u) & 1u));
    if (!full_update && !update_this) {
        textureStore(cloud_shadow_map, texel, textureLoad(cloud_shadow_map_previous, texel, 0));
        return;
    }

    let uv = (vec2<f32>(f32(input.cell.x), f32(input.cell.y)) + vec2<f32>(0.5)) / vec2<f32>(512.0, 512.0);
    let params = unpack_clouds_parameters(
        frame_state_buf[FS_CLOUDS_0],
        frame_state_buf[FS_CLOUDS_1],
        frame_state_buf[FS_CLOUDS_2],
        frame_state_buf[FS_CLOUDS_3],
        frame_state_buf[FS_CLOUDS_4]
    );
    let tm = frame_state_buf[FS_TIME_MISC];
    let world_age = tm.x;
    let day_factor = tm.y;
    let camera_xz = frame.camera_position.xz;

    // --- 1. Cloud shadow map (xy) ---
    var shadow = 1.0;
    var shadow_cumulus_only = 1.0;

    if (cloud_shadows && blocky_clouds) {
        let ldir = frame.light_direction;
        if (ldir.y > 0.02) {
            let ro_scene = unproject_cloud_shadow_map(uv, ldir);
            let ro_world = ro_scene + frame.camera_position;
            let hit_y = BLOCKY_CLOUDS_ALTITUDE + 0.5 * BLOCKY_CLOUDS_THICKNESS;
            let t = (hit_y - ro_world.y) / ldir.y;
            if (t > 0.0) {
                let wp = ro_world + ldir * t;
                let dens = blocky_clouds_density(wp, 0.5, world_age);
                let ext_b = mix(0.66, 1.0, smoothstep(0.0, 0.3, abs(frame.sun_direction.y)));
                let inv_ly = rcp(abs(ldir.y) + EPS);
                let dist_fade = exp2(-0.00001 * length(ro_scene.xz));
                shadow *= exp(-dist_fade * 0.25 * ext_b * BLOCKY_CLOUDS_THICKNESS * inv_ly * dens);
                shadow_cumulus_only = shadow;
            }
        }
    } else if (cloud_shadows && !blocky_clouds) {
        let ldir = frame.light_direction;
        let ro_scene = unproject_cloud_shadow_map(uv, ldir);
        let ray_origin = vec3<f32>(
            ro_scene.x * clouds_scale,
            (ro_scene.y + frame.camera_position.y - sea_level) * clouds_scale + PLANET_RADIUS,
            ro_scene.z * clouds_scale
        );
        let distance_fade_strength = 0.00000001 * pulse(ldir.y, -0.01, 0.2);
        let inv_ly = rcp(abs(ldir.y) + EPS);

        if (clouds_cumulus) {
            let ext_c = 0.25 * params.l0_extinction_coeff;
            let t = intersect_sphere_ray(
                ray_origin,
                ldir,
                CLOUDS_CUMULUS_RADIUS + 0.25 * CLOUDS_CUMULUS_THICKNESS
            ).y;
            let pos = ray_origin + ldir * t;
            let dist_fade = exp2(-distance_fade_strength * length(pos.xy));
            let dens = clouds_cumulus_density_direct(pos, params, camera_xz, world_age, false);
            shadow *= exp(-dist_fade * ext_c * CLOUDS_CUMULUS_THICKNESS * inv_ly * dens);
            shadow_cumulus_only = shadow;
        }

        if (clouds_altocumulus) {
            let ext_ac = mix(0.05, 0.1, day_factor) * CLOUDS_ALTOCUMULUS_DENSITY
                * (1.0 - 0.33 * frame.rain);
            let t = intersect_sphere_ray(
                ray_origin,
                ldir,
                CLOUDS_ALTOCUMULUS_RADIUS + 0.5 * CLOUDS_ALTOCUMULUS_THICKNESS
            ).y;
            let pos = ray_origin + ldir * t;
            let dist_fade = exp2(-distance_fade_strength * length(pos.xy));
            let dens = clouds_altocumulus_density(pos, params, camera_xz, world_age, false);
            shadow *= exp(-dist_fade * ext_ac * CLOUDS_ALTOCUMULUS_THICKNESS * inv_ly * dens);
        }

        if (clouds_cirrus) {
            let t = intersect_sphere_ray(ray_origin, ldir, CLOUDS_CIRRUS_RADIUS).y;
            let pos = ray_origin + ldir * t;
            let dist_fade = exp2(-distance_fade_strength * length(pos.xy));
            let dens = clouds_cirrus_density(pos.xz, 0.5, params, camera_xz, world_age, day_factor);
            shadow *= exp(-dist_fade * CLOUDS_CIRRUS_EXTINCTION_COEFF * CLOUDS_CIRRUS_THICKNESS * inv_ly * dens)
                * 0.5 + 0.5;
        }
    }

    // --- 2. Precomputed local cumulus coverage map (z) ---
    let local_cov = render_clouds_cumulus_coverage_map(uv, params, camera_xz, world_age);

    textureStore(cloud_shadow_map, texel, vec4<f32>(shadow, shadow_cumulus_only, local_cov, 1.0));
}
