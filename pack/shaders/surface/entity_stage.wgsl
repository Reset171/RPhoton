// RPhoton [entity] stage (surface = true):
// Full 1:1 Photon Shaders lighting for entities, block entities, and items:
// damage/TNT overlay in sRGB, entity material IDs, soft shadows, cloud shadows,
// SH skylight, colored blocklight, GGX highlight, border/common fog, and surface export.

struct EntityHistory {
    ao: f32,
    ambient_sss: f32,
    bent_normal: vec3<f32>,
    indirect_gi: vec3<f32>,
    ssrt_vis: f32,
    ssrt_sss: f32,
    ssrt_valid: bool,
};

fn sample_entity_ao(scene_pos: vec3<f32>, normal: vec3<f32>) -> EntityHistory {
    var out = EntityHistory(1.0, 0.0, normal, vec3<f32>(0.0), 1.0, 0.0, false);

    let rt_gi_mode_eff = select(RT_GI_OFF, opt_rt_gi_mode(), rt_is_active());
    let want_ao = opt_shader_ao() != AO_MODE_NONE || rt_gi_mode_eff != RT_GI_OFF;
    let want_ssrt = opt_shadow_ssrt() && frame.dimension != -1;
    if ((!want_ao && !want_ssrt) || frame.reset_reasons != 0u) {
        return out;
    }

    let prev_screen = reproject_world_pos_mat(
        frame.previous_view_projection,
        frame.camera_motion,
        scene_pos,
        frame.previous_jitter,
        false
    );
    if (any(prev_screen.xy < vec2<f32>(0.0)) || any(prev_screen.xy > vec2<f32>(1.0))) {
        return out;
    }

    let cur_view = (frame.view * vec4<f32>(scene_pos, 1.0)).xyz;
    let cur_lin_z = max0(-cur_view.z);

    let half_dims = vec2<i32>(textureDimensions(ao_history_previous, 0));
    let max_t = half_dims - vec2<i32>(1);
    let t = clamp(vec2<i32>(prev_screen.xy * vec2<f32>(half_dims)), vec2<i32>(0), max_t);
    let m = unpack_ao_meta_full(textureLoad(ao_meta_previous, t, 0).x);
    if (m.x <= 0.0 || m.y <= 0.0 || abs(m.x - cur_lin_z) > max(0.35, cur_lin_z * 0.05)) {
        return out;
    }

    out.ssrt_vis = m.z;
    out.ssrt_sss = m.w;
    out.ssrt_valid = true;

    if (!want_ao) {
        return out;
    }

    let a = textureLoad(ao_history_previous, t, 0);
    if (rt_gi_mode_eff == RT_GI_FULL) {
        out.ao = clamp01(a.a);
        out.indirect_gi = max0_3(a.rgb) * rt_gi_intensity;
        return out;
    }

    out.ao = clamp01(a.x);
    out.ambient_sss = clamp01(a.y);
    let bent_xy = clamp01_2(a.zw) * 2.0 - vec2<f32>(1.0);
    let bent_z = sqrt(clamp01(1.0 - dot(bent_xy, bent_xy)));
    let prev_view_mat = mat3x3<f32>(
        frame_state_buf[FS_PREV_VIEW_0].xyz,
        frame_state_buf[FS_PREV_VIEW_1].xyz,
        frame_state_buf[FS_PREV_VIEW_2].xyz
    );
    var bent = normalize_safe3(vec3<f32>(bent_xy, bent_z) * prev_view_mat);
    out.bent_normal = select(bent, normal, dot(bent, normal) < EPS);
    return out;
}

fn entity(input: EntityInput) -> Surface {
    let scene_pos = input.position;
    let world_pos = scene_pos + frame.camera_position;
    let normal = normalize_safe3(input.normal);
    let world_dir = normalize_safe3(scene_pos);

    let base_lin709 = max0_3(input.albedo.rgb * input.tint.rgb);
    var albedo_srgb = pow(clamp01_3(base_lin709), vec3<f32>(1.0 / 2.2));
    if (white_world) {
        albedo_srgb = vec3<f32>(1.0);
    }

    // Hurt / TNT / creeper overlay mixed in sRGB (1:1 with Photon gbuffers_all_solid.fsh:425)
    if (input.overlay.a > EPS) {
        let ov_srgb = pow(clamp01_3(input.overlay.rgb), vec3<f32>(1.0 / 2.2));
        albedo_srgb = mix(albedo_srgb, ov_srgb, clamp01(input.overlay.a));
    }

    let is_particle = input.kind == 4u;

    // 1:1 with Photon gbuffers_all_solid.vsh:134-139:
    // Full block-light entity layers (burning entity flames, fireballs) use MAT_LIGHT_FIRE
    // even when the parent entity carries its own [[entity_materials]] ID (e.g. zombie = 15).
    var mat_id = input.entity_material;
    if (!is_particle && input.light.x > 0.99) {
        mat_id = MAT_LIGHT_FIRE;
    }

    var mat = material_from(
        albedo_srgb,
        mat_id,
        world_pos,
        normal,
        frame.camera_position,
        hardcoded_specular,
        hardcoded_emission,
        hardcoded_sss
    );

    // Emissive full-light layers fallback (when hardcoded_emission is off)
    if (input.full_light && mat_id == 0u && max_of3(mat.emission) < EPS) {
        mat.emission = 0.65 * sqrt(max0_3(mat.albedo));
    }

    let light_levels = clamp01_2(input.light);

    var hist = EntityHistory(1.0, 0.0, normal, vec3<f32>(0.0), 1.0, 0.0, false);
    if (!input.translucent && !is_particle) {
        hist = sample_entity_ao(scene_pos, normal);
    }
    let ao = hist.ao;

    // Photon renders particles with #define NO_NORMAL (NoL = 1.0) so billboards never turn black facing away from sun.
    let NoL = select(dot(normal, frame.light_direction), 1.0, is_particle);
    let LoV = dot(frame.light_direction, -world_dir);

    let cloud_sh = get_cloud_shadows(scene_pos);
    var shadows_col = vec3<f32>(1.0);
    var shadow_dist_fade = 1.0;
    var diffuse_fade = 1.0;
    var sss_depth = 0.0;

    if (frame.dimension != -1) {
        shadows_col = vec3<f32>(0.0);
        if (NoL > 1e-3 || mat.sss_amount > 1e-3) {
            var sh_near = vec3<f32>(0.0);
            var sss_d_near = 0.0;
            if (shadows && (frame.has_shadow == 1u || (rt_is_active() && opt_rt_shadows_mode() != RT_SHADOW_OFF))) {
                sh_near = get_filtered_shadows(
                    scene_pos,
                    normal,
                    input.screen,
                    light_levels.y,
                    cloud_sh,
                    mat.sss_amount,
                    &shadow_dist_fade,
                    &sss_d_near
                );
            }
            let dsh = blend_distant_shadow_ssrt(
                sh_near, sss_d_near, shadow_dist_fade, light_levels.y,
                hist.ssrt_vis, hist.ssrt_sss, hist.ssrt_valid, false
            );
            shadows_col = dsh.shadows_col;
            sss_depth = dsh.sss_depth;
            diffuse_fade = dsh.diffuse_fade;
        }
    }

    var color = get_diffuse_lighting(
        mat,
        scene_pos,
        normal,
        normal,
        hist.bent_normal,
        shadows_col,
        light_levels,
        ao,
        hist.ambient_sss,
        sss_depth,
        cloud_sh,
        diffuse_fade,
        input.colored_light,
        NoL,
        LoV
    );
    color += hist.indirect_gi * mat.albedo * select(1.0, 0.5, mat.is_metal);

    if (frame.dimension != -1 && !is_particle && NoL > EPS && max_of3(shadows_col) > 0.0 && cloud_sh > 0.0 && ao > 0.0) {
        let NoV = clamp01(dot(normal, -world_dir));
        let half_norm = inverseSqrt(max(2.0 * LoV + 2.0, EPS));
        let LoH = LoV * half_norm + half_norm;
        let is_night = frame.dimension == 0 && is_night_light(frame.light_direction, frame.sun_direction);
        let light_rad = select(sun_angular_radius, moon_angular_radius, is_night) * DEGREE;
        let skip_new_moon = is_night && (frame.moon_phase & 7u) == 4u;
        let light_col = frame_state_buf[FS_LIGHT_DIRECT].rgb;
        let spec_hl = eval_specular_highlight_raw(
            mat.albedo,
            mat.f0,
            mat.f82,
            mat.roughness,
            mat.is_metal,
            mat.is_hardcoded_metal,
            NoL,
            NoV,
            LoV,
            LoH,
            light_rad,
            skip_new_moon
        );
        color += spec_hl * light_col * shadows_col * cloud_sh * ao;
    }

    color = apply_surface_border_and_common_fog(color, scene_pos, world_dir);

    if (!is_particle) {
        let smoothness = clamp01(1.0 - sqrt(clamp01(mat.roughness)));
        let packed_f0 = select(mat.f0, mat.f0 * mat.albedo, mat.is_hardcoded_metal);
        let surf_data = pack_surface_data(light_levels, mat.ssr_multiplier, mat.is_metal, packed_f0);
        set_surface(normal, smoothness, surf_data);
    }

    let out_lin709 = max0_3(working_to_rec709(color));
    return Surface(vec4<f32>(out_lin709, input.albedo.a * input.tint.a));
}
