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
    scene_pos: vec3<f32>,
    surf_normal: vec3<f32>,
    ray_dir: vec3<f32>,
    dither: f32,
    skylight: f32,
    intersection_steps: i32,
    refinement_steps: i32,
    mip_level: f32
) -> vec3<f32> {
    var sky_refl = vec3<f32>(0.0);
    if (sky_reflections) {
        sky_refl = get_sky_reflection(ray_dir, skylight);
    }

    let rt_mode = select(RT_REFL_OFF, opt_rt_reflections_mode(), rt_is_active());
    if (rt_mode != RT_REFL_OFF) {
        let origin = rt_ray_origin(scene_pos, surf_normal);
        let reach = clamp(f32(rt_reflection_distance), 16.0, max(frame.ray_distance, 32.0));
        let layers = rt_layer_mask(rt_mode == RT_REFL_FULL, true);
        let hit = trace_layers(origin, ray_dir, reach, layers);
        if (hit.distance < 0.0) {
            return sky_refl;
        }

        var rt_col = rt_eval_traced_hit(hit, scene_pos, ray_dir, sky_refl);
        if (mip_level > 0.5) {
            let l_rt = dot(rt_col, LUMINANCE_REC2020);
            if (l_rt > 2.0) {
                rt_col *= (2.0 + log2(1.0 + l_rt - 2.0)) / l_rt;
            }
        }

        // Hybrid screen reuse when the RT hit lies visibly on screen (preserves mip-5 prefilter & VL/entities)
        if (!hit.entity && !hit.translucent) {
            var h_uv = vec2<f32>(0.0);
            var hlin_z = 0.0;
            if (rt_project_screen_pos(hit.position, &h_uv, &hlin_z)) {
                let sd = depth_at(h_uv);
                if (sd > 0.0) {
                    let slin_z = screen_depth_to_linear_z(frame.projection_inverse, sd);
                    if (abs(slin_z - hlin_z) < max(0.75, hlin_z * 0.06)) {
                        let border_att = rt_screen_border_weight(h_uv);
                        let scr_lin709 = sample_prefiltered_reflection(h_uv, mip_level);
                        let scr_working = rt_apply_reflection_fog(
                            rec709_to_working(scr_lin709),
                            scene_pos,
                            hit.position,
                            ray_dir
                        );
                        return mix(rt_col, scr_working, border_att);
                    }
                }
            }
        }
        return rt_col;
    }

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

    if (hit) {
        let cam_down = clamp01(1.0 - frame.view_inverse[2].y);
        let border_fac = mix(0.01, EPS, pow4(cam_down));
        let border_raw = (hit_pos.x * hit_pos.y - hit_pos.x) * (hit_pos.x * hit_pos.y - hit_pos.y);
        let border_att = dampen(linear_step(0.0, border_fac, border_raw));

        let hit_uv = clamp01_2(hit_pos.xy);
        let refl_lin709 = sample_prefiltered_reflection(hit_uv, mip_level);
        var refl_working = rt_apply_reflection_fog(
            rec709_to_working(refl_lin709),
            scene_pos,
            (frame.view_inverse * vec4<f32>(
                screen_to_view_pos_mat(frame.projection_inverse, hit_pos.xy, hit_pos.z, frame.jitter, true),
                1.0
            )).xyz,
            ray_dir
        );
        if (mip_level > 0.5) {
            let l_ssr = dot(refl_working, LUMINANCE_REC2020);
            if (l_ssr > 2.0) {
                refl_working *= (2.0 + log2(1.0 + l_ssr - 2.0)) / l_ssr;
            }
        }

        return mix(sky_refl, refl_working, border_att);
    }

    return sky_refl;
}

fn get_specular_reflections_post(
    pixel_xy: vec2<f32>,
    screen_pos: vec3<f32>,
    view_pos: vec3<f32>,
    scene_pos: vec3<f32>,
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

    let rt_refl = rt_is_active() && opt_rt_reflections_mode() != RT_REFL_OFF;
    let rough_pass = ssr_roughness_support && specular_mapping && !is_water && roughness > 0.05;
    if (!rough_pass && !ssr_roughness_support && roughness > 0.05) {
        f0 *= 1.0 - sqr(roughness);
        ssr_mult *= sqr(1.0 - roughness);
    }

    let raw_nv = clamp01(dot(normal, -world_dir));
    if (raw_nv <= 1e-3) {
        return vec3<f32>(0.0);
    }

    let mip_level = select(0.0, min(8.0 * (1.0 - pow8(1.0 - roughness)), 5.0), rough_pass);
    let tangent_view = normalize_safe3(vec3<f32>(-tangent_dir.xy, max(-tangent_dir.z, 0.05)));
    let NoV = max(1e-2, raw_nv);
    let nv_fresnel = select(
        raw_nv,
        max(NoV, mix(0.02, 0.45, linear_step(0.05, 0.25, roughness))),
        !is_metal && roughness > 0.05
    );
    var fresnel: vec3<f32>;
    if (is_metal) {
        fresnel = fresnel_schlick(nv_fresnel, f0);
    } else {
        fresnel = fresnel_dielectric(nv_fresnel, f0.x);
    }
    let v1 = v1_smith_ggx(NoV, alpha_sq);
    let bump_fade = select(1.0, linear_step(0.0, 0.18, raw_nv), roughness > 0.05);

    let sample_count = select(1, select(SSR_RAY_COUNT, clamp(rt_reflection_samples, 1, 8), rt_refl), rough_pass);
    let steps = select(SSR_INTERSECTION_STEPS_SMOOTH, SSR_INTERSECTION_STEPS_ROUGH, rough_pass);
    var ray_seed = r2_seed(i32(frame.frame_index) * sample_count, vec2<f32>(blue_n, blue_n2));
    var ray_dither = dither;
    var reflection = vec3<f32>(0.0);

    // Unified single-call loop ensures only ONE written trace_layers call on Vulkan.
    // Narrow the stochastic VNDF cone to match the prefiltered mip pyramid (prevents salt-and-pepper sand
    // on un-denoised 2-4 spp rough RT/SSR hits while keeping crisp mirrors for roughness <= 0.05).
    let sample_roughness = roughness * 0.35;
    for (var i: i32 = 0; i < sample_count; i = i + 1) {
        var ray_dir = reflect(world_dir, normal);
        if (rough_pass) {
            let micro_n = tbn * sample_ggx_vndf(tangent_view, vec2<f32>(sample_roughness), ray_seed);
            ray_seed = r2_next(ray_seed);
            ray_dir = reflect(world_dir, micro_n);
        }
        let NoL = dot(normal, ray_dir);
        if (NoL < EPS) {
            ray_dither = r1_next(ray_dither);
            continue;
        }
        let radiance = trace_specular_ray(
            screen_pos,
            view_pos,
            scene_pos,
            normal,
            ray_dir,
            ray_dither,
            skylight,
            steps,
            SSR_REFINEMENT_STEPS,
            mip_level
        );
        ray_dither = r1_next(ray_dither);
        let brdf_weight = select(
            1.0,
            min(2.0 * NoL * v2_smith_ggx(NoL, NoV, alpha_sq) / max(v1, EPS), 1.5),
            rough_pass
        );
        reflection += radiance * fresnel * brdf_weight;
    }

    reflection *= rcp(f32(sample_count)) * bump_fade;
    if (!(reflection.x >= 0.0 && reflection.y >= 0.0 && reflection.z >= 0.0)) {
        return vec3<f32>(0.0);
    }
    return reflection * ssr_mult;
}
