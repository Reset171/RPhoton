// RPhoton shared Hardware Ray Tracing helpers for Horizon Shader API 0.2.
// Included in [material], [entity], p3_ao, and p5_composite (never in [vertex] / [sky]).
// Keeps RT trace call sites minimal (Vulkan traversal rule) and degrades to 0 when
// frame.has_ray_tracing == 0u (controlled by Horizon's Ray Tracing setting).

fn rt_is_active() -> bool {
    return frame.has_ray_tracing == 1u;
}

fn rt_layer_mask(include_entities: bool, include_translucent: bool) -> u32 {
    var layers = RAY_SOLID;
    if (include_translucent) {
        layers |= RAY_TRANSLUCENT;
    }
    if (include_entities) {
        layers |= RAY_ENTITY;
    }
    return layers;
}

fn rt_ray_origin(scene_pos: vec3<f32>, geom_normal: vec3<f32>) -> vec3<f32> {
    let dist = length(scene_pos);
    return scene_pos + geom_normal * (0.015 + 0.0005 * dist);
}

fn rt_ray_block_entry(origin: vec3<f32>, direction: vec3<f32>, center: vec3<f32>) -> f32 {
    let tiny = vec3<f32>(1e-6);
    let inv_d = vec3<f32>(1.0) / select(direction, tiny, abs(direction) < tiny);
    let a = (center - vec3<f32>(0.5) - origin) * inv_d;
    let b = (center + vec3<f32>(0.5) - origin) * inv_d;
    let near_t = min(a, b);
    return max(max(near_t.x, near_t.y), near_t.z);
}

fn rt_sample_cosine_hemisphere(normal: vec3<f32>, u: vec2<f32>) -> vec3<f32> {
    let r = sqrt(clamp01(u.x));
    let phi = TAU * u.y;
    let sin_phi = sin(phi);
    let cos_phi = cos(phi);
    let local = vec3<f32>(r * cos_phi, r * sin_phi, sqrt(max0(1.0 - u.x)));
    return get_tbn_matrix(normal) * local;
}

fn rt_sun_cone_dir(base_dir: vec3<f32>, cone_angle_rad: f32, u: vec2<f32>) -> vec3<f32> {
    if (cone_angle_rad <= 1e-5) {
        return base_dir;
    }
    let cos_max = cos(min(cone_angle_rad, 0.25));
    let cos_theta = mix(cos_max, 1.0, clamp01(u.x));
    let sin_theta = sqrt(max0(1.0 - cos_theta * cos_theta));
    let phi = TAU * u.y;
    let tbn = get_tbn_matrix(base_dir);
    return normalize_safe3(
        tbn[0] * (cos(phi) * sin_theta) + tbn[1] * (sin(phi) * sin_theta) + tbn[2] * cos_theta
    );
}

fn rt_eval_hit_sky_ambient(normal: vec3<f32>, skylight: f32, dir_lighting: f32) -> vec3<f32> {
    let is_overworld = frame.dimension == 0;
    var amb = vec3<f32>(0.0);
    if (is_overworld && sh_skylight) {
        let sh = Sh3(
            mat3x3<f32>(sky_sh_buf[0].rgb, sky_sh_buf[1].rgb, sky_sh_buf[2].rgb),
            mat3x3<f32>(sky_sh_buf[3].rgb, sky_sh_buf[4].rgb, sky_sh_buf[5].rgb),
            mat3x3<f32>(sky_sh_buf[6].rgb, sky_sh_buf[7].rgb, sky_sh_buf[8].rgb)
        );
        let up_col = max0_3(sky_sh_buf[9].rgb);
        let eval_col = max0_3(sh_evaluate_irradiance(sh, normal, 1.0));
        amb = mix(up_col, eval_col, sqr(skylight));
    } else {
        let raw_amb = textureLoad(sky_map, vec2<i32>(191, 1), 0).rgb;
        amb = raw_amb * select(1.0, skylight_i, is_overworld);
    }
    if (frame.dimension == -1) {
        amb = 16.0 * dir_lighting * mix(amb, vec3<f32>(dot(amb, LUMINANCE_REC2020)), 0.5);
    }
    return amb * select(1.0, sqr(skylight), is_overworld);
}

fn rt_eval_hit_emission(hit: RayHit, alb_working: vec3<f32>) -> vec3<f32> {
    if (hit.entity || !hardcoded_emission && !specular_mapping) {
        return vec3<f32>(0.0);
    }
    var em_factor = 0.0;
    if (specular_mapping && block_pbr_maps()) {
        let spec_a = hit_specular_map(hit).a;
        if (spec_a > EPS && spec_a < 0.999) {
            // Match direct surface (material_pbr.wgsl + diffuse.wgsl): albedo^2 * spec_a * 40 * emission_strength * RCP_PI
            return alb_working * alb_working * (spec_a * 40.0 * emission_strength * RCP_PI);
        }
    }
    if (em_factor <= EPS && hardcoded_emission && hit.emission > EPS) {
        let lum_boost = smoothstep(0.12, 0.72, max_of3(alb_working));
        let is_fluid_lava = hit.fluid == 2u || hit.material == MAT_LIGHT_LAVA;
        em_factor = hit.emission * select(0.12 + 0.88 * lum_boost, 0.65, is_fluid_lava);
    }
    if (em_factor <= EPS) {
        return vec3<f32>(0.0);
    }
    return alb_working * (em_factor * 40.0 * emission_strength * RCP_PI);
}

fn rt_eval_hit_colored_emitters(scene_pos: vec3<f32>, hit_normal: vec3<f32>, dir_lighting: f32) -> vec3<f32> {
    if (ray_light_count() == 0u) {
        return vec3<f32>(0.0);
    }
    let cell_range = ray_lights_near(scene_pos);
    let count = min(cell_range.y, 8u);
    if (count == 0u) {
        return vec3<f32>(0.0);
    }
    var acc_709 = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let li = ray_light_at(cell_range.x + i);
        let rl = ray_light(li);
        if (rl.level <= 0.0) {
            continue;
        }
        let to_l = rl.position - scene_pos;
        let dist_sq = dot(to_l, to_l);
        if (dist_sq >= rl.level * rl.level) {
            continue;
        }
        let facing_unnorm = dot(hit_normal, to_l);
        if (facing_unnorm <= 0.0) {
            continue;
        }
        let inv_dist = inverseSqrt(max(dist_sq, EPS));
        let dist = dist_sq * inv_dist;
        let facing = facing_unnorm * inv_dist;
        let ndl = facing * 0.75 + 0.25;
        let att = sqr(clamp01(1.0 - dist / rl.level)) / (1.0 + 0.35 * dist_sq);
        acc_709 += (max0_3(rl.color) / lpv_level_comp(rl.level)) * (att * ndl);
    }
    return rec709_to_working(acc_709) * (3.8 * blocklight_i * dir_lighting);
}

// Compute physical Rec.2020 HDR radiance leaving a RayHit surface.
// `direct_vis` is provided by the caller (e.g. RT shadow ray in GI pass or shadow_map in composite).
fn rt_eval_hit_radiance(
    hit: RayHit,
    direct_vis: f32,
    use_colored_lights: bool
) -> vec3<f32> {
    var alb_lin709 = max0_3(hit.albedo.rgb * hit.tint.rgb);
    if (white_world) {
        alb_lin709 = vec3<f32>(1.0);
    }
    var alb_working = rec709_to_working(alb_lin709);

    let hit_light = clamp01_2(hit.light);
    let hit_ao = select(1.0, clamp(hit.ao, 0.15, 1.0), !hit.entity);
    let dir_lighting = (0.9 + 0.1 * hit.normal.x) * (0.8 + 0.2 * abs(hit.normal.y));
    let time_noon = frame_state_buf[FS_TIME_WEIGHTS].y;

    var lighting = vec3<f32>(0.0);

    // Direct sun/moon/End light
    if (frame.dimension != -1) {
        let NoL = max0(dot(hit.normal, frame.light_direction));
        let light_col = frame_state_buf[FS_LIGHT_DIRECT].rgb;
        let diffuse = lift(NoL, 0.25 * rcp(max(shading_strength, 0.01))) * direct_vis;
        let bounced = 0.033 * (1.0 - direct_vis) * (1.0 - 0.1 * max0(hit.normal.y))
                    * pow4(hit_light.y) * BOUNCED_LIGHT_I;
        lighting += (vec3<f32>(diffuse) + vec3<f32>(bounced)) * light_col;
    }

    // Skylight / Nether / End ambient
    lighting += rt_eval_hit_sky_ambient(hit.normal, hit_light.y, dir_lighting) * hit_ao;

    // Vanilla blocklight + optional colored emitter grid (no nested trace inside reflection eval)
    let bl_color = get_blocklight_color_base(blocklight_i);
    let bl_falloff = get_blocklight_falloff(
        hit_light.x,
        hit_light.y,
        hit_ao,
        time_noon,
        frame.darkness_factor,
        frame.time
    );
    var block_l = (bl_falloff * dir_lighting) * (BLOCKLIGHT_SCALE * bl_color);
    if (use_colored_lights && hit_light.x > 0.01) {
        let colored = rt_eval_hit_colored_emitters(hit.position, hit.normal, dir_lighting)
            * smoothstep(0.0, 0.125, hit_light.x);
        let vanilla_contrib = exp2(-4.0 * max_of3(colored));
        block_l = colored + block_l * vanilla_contrib;
    }
    lighting += block_l;

    // Overworld cave floor + night vision
    if (frame.dimension == 0) {
        lighting += 0.15 * CAVE_LIGHTING_I * dir_lighting * hit_ao * (1.0 - hit_light.y * hit_light.y)
                  * (1.0 - 0.7 * frame.darkness_factor);
        lighting += frame.night_vision * 1.5 * dir_lighting * hit_ao;
    }

    let lit = max0_3(lighting) * alb_working * RCP_PI;
    let emission = rt_eval_hit_emission(hit, alb_working);
    return lit + emission;
}

fn rt_eval_shadow_map_vis(scene_pos: vec3<f32>, hit_normal: vec3<f32>, skylight: f32) -> f32 {
    if (frame.dimension == -1) {
        return 0.0;
    }
    let map_fallback = smoothstep(13.5 / 15.0, 14.5 / 15.0, skylight);
    if (!shadows || frame.has_shadow == 0u) {
        return map_fallback;
    }
    let p = shadow_position(scene_pos + hit_normal * 0.08 + frame.light_direction * 0.08);
    if (any(p.xy < vec2<f32>(0.01)) || any(p.xy > vec2<f32>(0.99))) {
        return map_fallback;
    }
    return textureSampleCompareLevel(shadow_map, shadow_sampler, p.xy, clamp01(p.z));
}

fn rt_apply_reflection_fog(
    refl_working: vec3<f32>,
    origin_scene: vec3<f32>,
    hit_scene: vec3<f32>,
    ray_dir: vec3<f32>
) -> vec3<f32> {
    if (frame.dimension != 0) {
        return refl_working;
    }
    let origin_world = origin_scene + frame.camera_position;
    let hit_world = hit_scene + frame.camera_position;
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
    return refl_working * af.transmittance + af.scattering;
}

// Lightweight animated wave normal for off-screen RT water hits (matches Photon water motion).
fn rt_water_wave_normal(scene_pos: vec3<f32>, flat_normal: vec3<f32>) -> vec3<f32> {
    if (!water_waves || abs(flat_normal.y) <= 0.5) {
        return flat_normal;
    }
    let wp = scene_pos.xz + frame.camera_position.xz;
    let t = frame.time * 1.4;
    let amp = 0.055 * clamp(water_wave_strength, 0.0, 2.0);
    let gx = cos(dot(wp, vec2<f32>(1.35, 0.52)) + t) * 1.35
           + cos(dot(wp, vec2<f32>(-0.85, 1.92)) - t * 1.25) * -0.85
           + cos(dot(wp, vec2<f32>(2.40, -1.10)) + t * 1.80) * 1.15;
    let gz = cos(dot(wp, vec2<f32>(1.35, 0.52)) + t) * 0.52
           + cos(dot(wp, vec2<f32>(-0.85, 1.92)) - t * 1.25) * 1.92
           + cos(dot(wp, vec2<f32>(2.40, -1.10)) + t * 1.80) * -0.55;
    let up_sign = select(-1.0, 1.0, flat_normal.y >= 0.0);
    return normalize_safe3(vec3<f32>(-gx * amp, up_sign, -gz * amp));
}

// Physically shaded off-screen water hit (Beer-Lambert absorption, upward sky reflection & sun glint).
fn rt_eval_water_hit(
    hit: RayHit,
    origin_scene: vec3<f32>,
    ray_dir: vec3<f32>,
    w_normal: vec3<f32>,
    w_sky_refl: vec3<f32>
) -> vec3<f32> {
    let sky_vis = clamp01(hit.light.y);
    let biome_tint = rec709_to_working(max0_3(hit.albedo.rgb * hit.tint.rgb));
    let deep_body = exp(-water_base_absorption_coeff() * 3.5) * 0.42;
    let body_col = mix(deep_body, deep_body * max(biome_tint * 2.2, vec3<f32>(0.25)), 0.35);

    let amb = rt_eval_hit_sky_ambient(w_normal, sky_vis, 1.0);
    var water_lit = body_col * amb * 0.55;

    var spec_col = vec3<f32>(0.0);
    if (frame.dimension != -1) {
        let light_col = frame_state_buf[FS_LIGHT_DIRECT].rgb;
        var vis = 0.0;
        if (sky_vis > 0.05) {
            vis = rt_eval_shadow_map_vis(hit.position, hit.normal, sky_vis);
        }
        let NoL = max0(dot(w_normal, frame.light_direction));
        let NoV = clamp01(dot(w_normal, -ray_dir));
        let LoV = dot(frame.light_direction, -ray_dir);
        let half_norm = inverseSqrt(max(2.0 * LoV + 2.0, EPS));
        let LoH = LoV * half_norm + half_norm;
        let is_night = frame.dimension == 0 && is_night_light(frame.light_direction, frame.sun_direction);
        let light_rad = select(sun_angular_radius, moon_angular_radius, is_night) * DEGREE;
        let skip_new_moon = is_night && (frame.moon_phase & 7u) == 4u;
        water_lit += body_col * light_col * (vis * pow4(sky_vis) * (0.18 + 0.25 * NoL));
        spec_col = eval_specular_highlight_raw(
            vec3<f32>(0.0),
            vec3<f32>(0.02),
            vec3<f32>(0.0),
            0.015,
            false,
            false,
            NoL,
            NoV,
            LoV,
            LoH,
            light_rad,
            skip_new_moon
        ) * light_col * vis;
    }

    let fres = fresnel_dielectric(clamp01(dot(-ray_dir, w_normal)), 0.02).x;
    let w_col = mix(water_lit, w_sky_refl, fres) + spec_col;
    return rt_apply_reflection_fog(w_col, origin_scene, hit.position, ray_dir);
}

// Compute physically shaded reflection/refraction radiance for a RayHit in Rec.2020 working space.
fn rt_eval_traced_hit(
    hit: RayHit,
    origin_scene: vec3<f32>,
    ray_dir: vec3<f32>,
    sky_refl: vec3<f32>
) -> vec3<f32> {
    if (hit.translucent && !hit.entity) {
        if (hit.fluid == 1u) {
            let w_normal = rt_water_wave_normal(hit.position, hit.normal);
            return rt_eval_water_hit(hit, origin_scene, ray_dir, w_normal, sky_refl);
        }
        var glass_vis = 0.0;
        if (frame.dimension != -1 && dot(hit.normal, frame.light_direction) > 0.0 && hit.light.y > 0.05) {
            glass_vis = rt_eval_shadow_map_vis(hit.position, hit.normal, hit.light.y);
        }
        let glass_lit = rt_eval_hit_radiance(hit, glass_vis, false);
        let glass_tint = rec709_to_working(max0_3(hit.albedo.rgb * hit.tint.rgb));
        let alpha = clamp(hit.albedo.a, 0.08, 0.92);
        let pass_tint = mix(vec3<f32>(1.0), glass_tint, alpha);
        let combined = sky_refl * pass_tint + glass_lit * alpha;
        return rt_apply_reflection_fog(combined, origin_scene, hit.position, ray_dir);
    }

    var direct_vis = 0.0;
    if (frame.dimension != -1 && dot(hit.normal, frame.light_direction) > 0.0 && hit.light.y > 0.05) {
        direct_vis = rt_eval_shadow_map_vis(hit.position, hit.normal, hit.light.y);
    }
    let rad = rt_eval_hit_radiance(hit, direct_vis, opt_rt_block_lights());
    return rt_apply_reflection_fog(rad, origin_scene, hit.position, ray_dir);
}

fn rt_project_screen_pos(
    scene_pos: vec3<f32>,
    scr_uv_out: ptr<function, vec2<f32>>,
    lin_z_out: ptr<function, f32>
) -> bool {
    let h_view = (frame.view * vec4<f32>(scene_pos, 1.0)).xyz;
    if (h_view.z >= -0.05) {
        return false;
    }
    let h_scr = view_to_screen_pos_mat(frame.projection, h_view, frame.jitter, true);
    if (any(h_scr.xy < vec2<f32>(0.01)) || any(h_scr.xy > vec2<f32>(0.99))) {
        return false;
    }
    *scr_uv_out = h_scr.xy;
    *lin_z_out = -h_view.z;
    return true;
}

fn rt_screen_border_weight(uv: vec2<f32>) -> f32 {
    let cam_down = clamp01(1.0 - frame.view_inverse[2].y);
    let border_fac = mix(0.03, 0.005, pow4(cam_down));
    let border_raw = (uv.x * uv.y - uv.x) * (uv.x * uv.y - uv.y);
    return dampen(linear_step(0.0, border_fac, border_raw));
}
