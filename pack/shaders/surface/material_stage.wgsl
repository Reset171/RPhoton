// RPhoton [material] & [displacement] stage:
// Full 1:1 Photon Shaders PBR surface classification, LabPBR normal/specular maps,
// rain puddles, temporally accumulated GTAO/SSAO bilateral upsampling, PCSS/VPS + colored shadows,
// cloud shadows, SH skylight, colored blocklight, GGX area highlight, and border/common fog.

// Kept-resource-free relief displacement (runs in vertex shader & shadow pass too)
fn displacement(input: DisplacementInput) -> f32 {
    if (!pom || input.material == MAT_LIGHT_LAVA || input.material == MAT_WATER) {
        return 0.0;
    }
    return (1.0 - input.height) * pom_depth * 0.25;
}

// Reproject current world position and bilaterally upsample previous-frame half-res AO & bent normal
fn sample_surface_ao(
    scene_pos: vec3<f32>,
    normal: vec3<f32>,
    ao_out: ptr<function, f32>,
    ambient_sss_out: ptr<function, f32>,
    bent_normal_out: ptr<function, vec3<f32>>
) {
    *ao_out = 1.0;
    *ambient_sss_out = 0.0;
    *bent_normal_out = normal;

    if (opt_shader_ao() == AO_MODE_NONE || frame.reset_reasons != 0u) {
        return;
    }

    let prev_screen = reproject_world_pos_mat(
        frame.previous_view_projection,
        frame.camera_motion,
        scene_pos,
        frame.previous_jitter,
        false
    );
    if (any(prev_screen.xy < vec2<f32>(0.0)) || any(prev_screen.xy > vec2<f32>(1.0))) {
        return;
    }

    let cur_view = (frame.view * vec4<f32>(scene_pos, 1.0)).xyz;
    let cur_lin_z = max0(-cur_view.z);

    let half_dims = vec2<i32>(textureDimensions(ao_history_previous, 0));
    let half_dims_f = vec2<f32>(half_dims);
    let max_t = half_dims - vec2<i32>(1);
    let half_pos = prev_screen.xy * half_dims_f - vec2<f32>(0.5);
    let i0 = vec2<i32>(floor(half_pos));
    let f = fract(half_pos);

    let t00 = clamp(i0, vec2<i32>(0), max_t);
    let t10 = clamp(i0 + vec2<i32>(1, 0), vec2<i32>(0), max_t);
    let t01 = clamp(i0 + vec2<i32>(0, 1), vec2<i32>(0), max_t);
    let t11 = clamp(i0 + vec2<i32>(1, 1), vec2<i32>(0), max_t);

    let a00 = textureLoad(ao_history_previous, t00, 0);
    let a10 = textureLoad(ao_history_previous, t10, 0);
    let a01 = textureLoad(ao_history_previous, t01, 0);
    let a11 = textureLoad(ao_history_previous, t11, 0);

    let m00 = unpack_ao_meta(textureLoad(ao_meta_previous, t00, 0).x);
    let m10 = unpack_ao_meta(textureLoad(ao_meta_previous, t10, 0).x);
    let m01 = unpack_ao_meta(textureLoad(ao_meta_previous, t01, 0).x);
    let m11 = unpack_ao_meta(textureLoad(ao_meta_previous, t11, 0).x);

    let w00 = select(0.0, exp2(-10.0 * abs(m00.x - cur_lin_z)) * (1.0 - f.x) * (1.0 - f.y), m00.y > 0.0);
    let w10 = select(0.0, exp2(-10.0 * abs(m10.x - cur_lin_z)) * (f.x - f.x * f.y), m10.y > 0.0);
    let w01 = select(0.0, exp2(-10.0 * abs(m01.x - cur_lin_z)) * (f.y - f.x * f.y), m01.y > 0.0);
    let w11 = select(0.0, exp2(-10.0 * abs(m11.x - cur_lin_z)) * (f.x * f.y), m11.y > 0.0);

    let w_sum = w00 + w10 + w01 + w11;
    if (w_sum <= 1e-4) {
        return;
    }

    let upscaled = (a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11) * rcp(w_sum);
    *ao_out = clamp01(upscaled.x);
    *ambient_sss_out = clamp01(upscaled.y);

    let bent_xy = clamp01_2(upscaled.zw) * 2.0 - vec2<f32>(1.0);
    let bent_z = sqrt(clamp01(1.0 - dot(bent_xy, bent_xy)));
    let prev_view_mat = mat3x3<f32>(
        frame_state_buf[FS_PREV_VIEW_0].xyz,
        frame_state_buf[FS_PREV_VIEW_1].xyz,
        frame_state_buf[FS_PREV_VIEW_2].xyz
    );
    var bent = normalize_safe3(vec3<f32>(bent_xy, bent_z) * prev_view_mat);
    if (dot(bent, normal) < EPS) {
        bent = normal;
    }
    *bent_normal_out = bent;
}

fn material(input: MaterialInput) -> Surface {
    let scene_pos = input.position;
    let world_pos = scene_pos + frame.camera_position;
    let flat_normal = normalize_safe3(input.normal);
    let world_dir = normalize_safe3(scene_pos);

    // Horizon API 0.2 albedo & tint are linear BT.709 (pow 2.2); recover sRGB for Photon's HSL & vanilla AO
    let albedo_lin709 = max0_3(input.albedo.rgb * input.tint.rgb);
    var albedo_srgb = pow(clamp01_3(albedo_lin709), vec3<f32>(1.0 / 2.2));
    if (white_world) {
        albedo_srgb = vec3<f32>(1.0);
    }

    // Vanilla AO (1:1 with Photon gbuffers_all_solid.{vsh,fsh}: disabled on leaves, lifted when shader AO is on)
    if (vanilla_ao && !input.translucent) {
        var vao = select(pow(clamp01(input.ao), 1.0 / 2.2), 1.0, input.ao < 0.00631);
        if (input.material == MAT_LEAVES) {
            vao = 1.0;
        }
        let ao_active = opt_shader_ao() != AO_MODE_NONE;
        let vao_str = select(1.0, 0.9, ao_active) * VANILLA_AO_INTENSITY;
        let vao_lift = select(0.0, 0.5 * (1.0 - ((1.0 - VANILLA_AO_INTENSITY) * 0.5)), ao_active);
        albedo_srgb *= lift(vao, vao_lift) * vao_str + (1.0 - vao_str);
    }

    var mat = material_from(
        albedo_srgb,
        input.material,
        world_pos,
        flat_normal,
        frame.camera_position,
        hardcoded_specular,
        hardcoded_emission,
        hardcoded_sss
    );

    var normal = flat_normal;
    var light_levels = clamp01_2(input.light);

    // Resource pack LabPBR normal & specular maps
    if (block_pbr_maps()) {
        if (normal_mapping) {
            let nm_raw = block_normal_map(input.uv);
            let nm_dec = decode_labpbr_normal(nm_raw.xyz);
            let t_vec = normalize_safe3(input.tangent.xyz);
            let b_vec = normalize_safe3(cross(flat_normal, t_vec) * input.tangent.w);
            let tbn = mat3x3<f32>(t_vec, b_vec, flat_normal);
            normal = normalize_safe3(tbn * nm_dec.xyz);
            light_levels *= mix(0.7, 1.0, nm_dec.w);
        }
        if (specular_mapping) {
            let sm_raw = block_specular_map(input.uv);
            mat = decode_labpbr_specular(sm_raw, mat);
        }
    }

    // Rain puddles on solid upward-facing Overworld terrain
    if (frame.dimension == 0 && !input.translucent) {
        let may_rain = frame_state_buf[FS_BIOME_MISC].x;
        let _puddle = apply_rain_puddles(
            world_pos,
            scene_pos,
            flat_normal,
            light_levels,
            input.material,
            frame.wetness,
            frame.rain,
            may_rain,
            frame.time,
            &normal,
            &mat
        );
    }

    // Temporally accumulated GTAO / SSAO + bent normal
    var ao = 1.0;
    var ambient_sss = 0.0;
    var bent_normal = normal;
    if (!input.translucent) {
        sample_surface_ao(scene_pos, normal, &ao, &ambient_sss, &bent_normal);
    }

    // Lighting dot products
    let NoL = dot(normal, frame.light_direction);
    let NoV = clamp01(dot(normal, -world_dir));
    let LoV = dot(frame.light_direction, -world_dir);
    let half_norm = inverseSqrt(max(2.0 * LoV + 2.0, EPS));
    let LoH = LoV * half_norm + half_norm;

    // Cloud shadows & direct shadows (Overworld & End)
    let cloud_sh = get_cloud_shadows(scene_pos);
    var shadows_col = vec3<f32>(1.0);
    var shadow_dist_fade = 1.0;
    var sss_depth = 0.0;

    if (frame.dimension != -1) {
        shadows_col = vec3<f32>(0.0);
        if (NoL > 1e-3 || mat.sss_amount > 1e-3) {
            var sh_near = vec3<f32>(0.0);
            var sss_d_near = 0.0;
            if (shadows && frame.has_shadow == 1u) {
                sh_near = get_filtered_shadows(
                    scene_pos,
                    flat_normal,
                    input.screen,
                    light_levels.y,
                    cloud_sh,
                    mat.sss_amount,
                    &shadow_dist_fade,
                    &sss_d_near
                );
            }
            let sh_distant = get_lightmap_shadows(light_levels.y);
            shadows_col = mix(sh_near, vec3<f32>(sh_distant), clamp01(shadow_dist_fade));
            sss_depth = mix(sss_d_near, 0.0, clamp01(shadow_dist_fade));
        }
    }

    // Diffuse lighting
    var color = get_diffuse_lighting(
        mat,
        scene_pos,
        normal,
        flat_normal,
        bent_normal,
        shadows_col,
        light_levels,
        ao,
        ambient_sss,
        sss_depth,
        cloud_sh,
        shadow_dist_fade,
        input.colored_light,
        NoL,
        LoV
    );

    // Specular highlight
    if (frame.dimension != -1) {
        let is_night = frame.dimension == 0 && frame.day_time >= 0.5;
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

    // Border fog & common fog (SSR in post is scaled by border_fog * common_fog_alpha for exact equivalence)
    color = apply_surface_border_and_common_fog(color, scene_pos, world_dir);

    // Store surface normal, smoothness, and packed metadata for p3_ao and p4 SSR/Purkinje
    let smoothness = clamp01(1.0 - sqrt(clamp01(mat.roughness)));
    let surf_data = pack_surface_data(light_levels, mat.ssr_multiplier, mat.is_metal, mat.f0);
    set_surface(normal, smoothness, surf_data);

    let out_lin709 = max0_3(working_to_rec709(color));
    return Surface(vec4<f32>(out_lin709, input.albedo.a));
}
