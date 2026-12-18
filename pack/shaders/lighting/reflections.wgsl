// RPhoton screen-space reflections (SSR) and omnidirectional sky_map reflections.
// Ported 1:1 from Photon Shaders: include/misc/raytracer.glsl & include/lighting/specular_lighting.glsl,
// adapted cleanly for Horizon's reversed-Z Depth32Float buffer (1 near, 0 far/sky).

const SSR_RAY_COUNT: i32 = 4;
const SSR_INTERSECTION_STEPS_SMOOTH: i32 = 16;
const SSR_INTERSECTION_STEPS_ROUGH: i32 = 8;
const SSR_REFINEMENT_STEPS: i32 = 4;

fn raymarch_depth_buffer_revz(
    screen_pos: vec3<f32>,
    view_pos: vec3<f32>,
    view_dir: vec3<f32>,
    dither: f32,
    intersection_steps: i32,
    refinement_steps: i32,
    hit_pos_out: ptr<function, vec3<f32>>
) -> bool {
    if (view_dir.z > 0.0 && view_dir.z >= -view_pos.z) {
        return false;
    }

    let end_screen = view_to_screen_pos_mat(frame.projection, view_pos + view_dir, frame.jitter, true);
    let screen_dir = normalize_safe3(end_screen - screen_pos);
    if (dot(screen_dir, screen_dir) < EPS) {
        return false;
    }

    let abs_sd = max(abs(screen_dir), vec3<f32>(EPS));
    let target_bounds = vec3<f32>(
        select(0.0, 1.0, screen_dir.x >= 0.0),
        select(0.0, 1.0, screen_dir.y >= 0.0),
        select(0.0, 1.0, screen_dir.z >= 0.0)
    );
    let ray_length = min_of3(abs(target_bounds - screen_pos) / abs_sd);
    let step_length = ray_length * rcp(f32(intersection_steps));
    let px_size = vec2<f32>(1.0) / max(frame.resolution, vec2<f32>(1.0));

    var ray_step = screen_dir * step_length;
    var ray_pos = screen_pos + ray_step * dither + screen_dir * length(px_size);

    let depth_tolerance = max(abs(ray_step.z) * 3.0, 0.02 / max(sqr(view_pos.z), 0.25));
    let depth_dims = vec2<i32>(textureDimensions(scene_depth));
    let depth_dims_f = vec2<f32>(depth_dims);
    let max_texel = depth_dims - vec2<i32>(1);

    var hit = false;
    for (var i: i32 = 0; i < intersection_steps; i = i + 1) {
        if (any(ray_pos < vec3<f32>(0.0)) || any(ray_pos > vec3<f32>(1.0))) {
            return false;
        }
        let texel = clamp(vec2<i32>(ray_pos.xy * depth_dims_f), vec2<i32>(0), max_texel);
        let depth = textureLoad(scene_depth, texel, 0);

        // Reversed-Z: nearer surface has LARGER depth than ray_pos.z
        if (depth > ray_pos.z
            && depth > 0.0
            && abs(depth_tolerance - (depth - ray_pos.z)) < depth_tolerance) {
            hit = true;
            break;
        }
        ray_pos += ray_step;
    }

    if (!hit) {
        return false;
    }

    var final_depth = 0.0;
    for (var i: i32 = 0; i < refinement_steps; i = i + 1) {
        ray_step *= 0.5;
        let texel = clamp(vec2<i32>(ray_pos.xy * depth_dims_f), vec2<i32>(0), max_texel);
        let depth = textureLoad(scene_depth, texel, 0);
        if (depth > ray_pos.z
            && depth > 0.0
            && abs(depth_tolerance - (depth - ray_pos.z)) < depth_tolerance) {
            ray_pos -= ray_step;
        } else {
            ray_pos += ray_step;
        }
        final_depth = depth;
    }

    *hit_pos_out = ray_pos;
    return final_depth > 0.0 && final_depth < 1.0;
}

fn get_sky_reflection(ray_dir: vec3<f32>, skylight: f32) -> vec3<f32> {
    let uv = project_sky(ray_dir) * vec2<f32>(191.0 / 192.0, 1.0);
    if (frame.dimension == 0) {
        let sky_falloff = pow12(linear_step(0.0, 0.75, skylight));
        return max0_3(bicubic_filter_tex(sky_map, linear_sampler, uv).rgb) * sky_falloff;
    }
    return max0_3(textureSampleLevel(sky_map, linear_sampler, uv, 0.0).rgb);
}

fn sample_prefiltered_reflection(hit_uv: vec2<f32>, mip_level: f32) -> vec3<f32> {
    if (mip_level <= 0.01) {
        return max0_3(textureSampleLevel(scene_color, linear_sampler, hit_uv, 0.0).rgb);
    }
    let m2 = max0_3(textureSampleLevel(refl_m2, linear_sampler, hit_uv, 0.0).rgb);
    if (mip_level < 2.0) {
        let m0 = max0_3(textureSampleLevel(scene_color, linear_sampler, hit_uv, 0.0).rgb);
        return mix(m0, m2, mip_level * 0.5);
    }
    let m4 = max0_3(textureSampleLevel(refl_m4, linear_sampler, hit_uv, 0.0).rgb);
    return mix(m2, m4, clamp01((mip_level - 2.0) * (1.0 / 3.0)));
}

fn trace_specular_ray(
    screen_pos: vec3<f32>,
    view_pos: vec3<f32>,
    ray_dir: vec3<f32>,
    dither: f32,
    skylight: f32,
    intersection_steps: i32,
    refinement_steps: i32,
    mip_level: f32
) -> vec3<f32> {
    let view_dir = (frame.view * vec4<f32>(ray_dir, 0.0)).xyz;

    var hit_pos = vec3<f32>(0.0);
    var hit = false;
    if (opt_environment_reflections()) {
        hit = raymarch_depth_buffer_revz(
            screen_pos,
            view_pos,
            view_dir,
            dither,
            intersection_steps,
            refinement_steps,
            &hit_pos
        );
    }

    var sky_refl = vec3<f32>(0.0);
    if (sky_reflections) {
        sky_refl = get_sky_reflection(ray_dir, skylight);
    }

    if (hit) {
        let cam_down = clamp01(1.0 - frame.view_inverse[2].y);
        let border_fac = mix(0.01, EPS, pow4(cam_down));
        let border_raw = (hit_pos.x * hit_pos.y - hit_pos.x) * (hit_pos.x * hit_pos.y - hit_pos.y);
        let border_att = dampen(linear_step(0.0, border_fac, border_raw));

        let hit_uv = clamp01_2(hit_pos.xy);
        let refl_lin709 = sample_prefiltered_reflection(hit_uv, mip_level);
        var refl_working = rec709_to_working(refl_lin709);

        if (frame.dimension == 0) {
            let hit_view = screen_to_view_pos_mat(
                frame.projection_inverse,
                hit_pos.xy,
                hit_pos.z,
                frame.jitter,
                true
            );
            let hit_world = (frame.view_inverse * vec4<f32>(hit_view, 1.0)).xyz + frame.camera_position;
            let origin_world = (frame.view_inverse * vec4<f32>(view_pos, 1.0)).xyz + frame.camera_position;
            let fog_sh = select(1.0, 1.0 - sqr(max0(dot(frame.light_direction, ray_dir))), opt_vl_fog());
            let fog_params = unpack_fog_parameters(
                frame_state_buf[FS_FOG_RAYLEIGH],
                frame_state_buf[FS_FOG_MIE_SCAT],
                frame_state_buf[FS_FOG_MIE_EXT]
            );
            let light_col = frame_state_buf[FS_LIGHT_DIRECT].rgb;
            let ambient_col = select(
                textureLoad(sky_map, vec2<i32>(191, 1), 0).rgb,
                sky_sh_buf[9].rgb,
                sh_skylight
            );
            let af = air_fog_analytic(
                origin_world,
                hit_world,
                false,
                frame.eye_light_smooth.y,
                frame.eye_light_smooth.y,
                fog_sh,
                frame.render_distance,
                fog_params,
                frame.light_direction,
                frame.sun_direction.y,
                light_col,
                ambient_col,
                frame.rain,
                frame.blindness,
                frame.darkness_factor,
                sea_level,
                overworld_fog_intensity
            );
            refl_working = refl_working * af.transmittance + af.scattering;
        }

        return mix(sky_refl, refl_working, border_att);
    }

    return sky_refl;
}

fn get_specular_reflections_post(
    pixel_xy: vec2<f32>,
    screen_pos: vec3<f32>,
    view_pos: vec3<f32>,
    normal: vec3<f32>,
    world_dir: vec3<f32>,
    roughness_in: f32,
    f0_in: vec3<f32>,
    is_metal: bool,
    ssr_mult_in: f32,
    skylight: f32,
    is_water: bool
) -> vec3<f32> {
    if (!reflections || ssr_mult_in <= EPS) {
        return vec3<f32>(0.0);
    }

    var roughness = clamp(roughness_in, 0.002, 1.0);
    var f0 = f0_in;
    var ssr_mult = ssr_mult_in;
    let alpha_sq = roughness * roughness;

    let px_i = vec2<i32>(pixel_xy);
    let blue_n = textureLoad(noise, px_i & vec2<i32>(511), 0).b;
    let blue_n2 = textureLoad(noise, (px_i + vec2<i32>(249)) & vec2<i32>(511), 0).b;
    let dither = r1_seed(i32(frame.frame_index), blue_n);
    let tbn = get_tbn_matrix(normal);
    let tangent_dir = world_dir * tbn;

    if (ssr_roughness_support && specular_mapping && !is_water && roughness > 0.05) {
        let raw_nv = dot(normal, -world_dir);
        if (raw_nv <= 1e-3) {
            return vec3<f32>(0.0);
        }
        // Match Photon's colortex5 mipmap filtering (specular_lighting.glsl:320-321)
        let mip_level = min(8.0 * (1.0 - pow8(1.0 - roughness)), 5.0);
        // Stabilize VNDF view direction & dielectric grazing Fresnel against steep bump-map ridges
        let tangent_view = normalize_safe3(vec3<f32>(-tangent_dir.xy, max(-tangent_dir.z, 0.05)));
        let NoV = max(1e-2, raw_nv);
        let nv_fresnel = select(
            max(NoV, mix(0.02, 0.45, linear_step(0.05, 0.25, roughness))),
            NoV,
            is_metal
        );
        var fresnel: vec3<f32>;
        if (is_metal) {
            fresnel = fresnel_schlick(nv_fresnel, f0);
        } else {
            fresnel = fresnel_dielectric(nv_fresnel, f0.x);
        }
        let v1 = v1_smith_ggx(NoV, alpha_sq);
        let bump_fade = linear_step(0.0, 0.18, raw_nv);

        var reflection = vec3<f32>(0.0);
        var ray_seed = r2_seed(i32(frame.frame_index) * SSR_RAY_COUNT, vec2<f32>(blue_n, blue_n2));
        var ray_dither = dither;
        for (var i: i32 = 0; i < SSR_RAY_COUNT; i = i + 1) {
            let h = ray_seed;
            ray_seed = r2_next(ray_seed);
            let micro_n = tbn * sample_ggx_vndf(tangent_view, vec2<f32>(roughness), h);
            let ray_dir = reflect(world_dir, micro_n);
            let NoL = dot(normal, ray_dir);
            if (NoL < EPS) {
                ray_dither = r1_next(ray_dither);
                continue;
            }
            let radiance = trace_specular_ray(
                screen_pos,
                view_pos,
                ray_dir,
                ray_dither,
                skylight,
                SSR_INTERSECTION_STEPS_ROUGH,
                SSR_REFINEMENT_STEPS,
                mip_level
            );
            ray_dither = r1_next(ray_dither);
            let v2 = v2_smith_ggx(NoL, NoV, alpha_sq);
            reflection += radiance * fresnel * (2.0 * NoL * v2 / max(v1, EPS));
        }
        reflection *= rcp(f32(SSR_RAY_COUNT)) * bump_fade;
        if (!(reflection.x >= 0.0 && reflection.y >= 0.0 && reflection.z >= 0.0)) {
            return vec3<f32>(0.0);
        }
        return reflection * ssr_mult;
    } else if (!ssr_roughness_support && roughness > 0.05) {
        f0 *= 1.0 - sqr(roughness);
        ssr_mult *= sqr(1.0 - roughness);
    }

    // Smooth mirror-like reflection
    let ray_dir = reflect(world_dir, normal);
    let NoL = dot(normal, ray_dir);
    let raw_nv = clamp01(dot(normal, -world_dir));
    if (NoL < EPS || raw_nv <= 1e-3) {
        return vec3<f32>(0.0);
    }

    let nv_fresnel = select(
        raw_nv,
        max(raw_nv, mix(0.02, 0.45, linear_step(0.05, 0.25, roughness))),
        !is_metal && roughness > 0.05
    );
    var fresnel: vec3<f32>;
    if (is_metal) {
        fresnel = fresnel_schlick(nv_fresnel, f0);
    } else {
        fresnel = fresnel_dielectric(nv_fresnel, f0.x);
    }
    let bump_fade = select(1.0, linear_step(0.0, 0.18, raw_nv), roughness > 0.05);

    var refl = trace_specular_ray(
        screen_pos,
        view_pos,
        ray_dir,
        dither,
        skylight,
        SSR_INTERSECTION_STEPS_SMOOTH,
        SSR_REFINEMENT_STEPS,
        0.0
    );
    refl *= fresnel * bump_fade;
    if (!(refl.x >= 0.0 && refl.y >= 0.0 && refl.z >= 0.0)) {
        return vec3<f32>(0.0);
    }
    return refl * ssr_mult;
}
