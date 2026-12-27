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

struct SurfaceHistory {
    ao: f32,
    ambient_sss: f32,
    bent_normal: vec3<f32>,
    indirect_gi: vec3<f32>,
    ssrt_vis: f32,
    ssrt_sss: f32,
    ssrt_valid: bool,
};

// Reproject current world position and bilaterally upsample previous-frame half-res AO, bent normal & SSRT
fn sample_surface_ao(scene_pos: vec3<f32>, normal: vec3<f32>) -> SurfaceHistory {
    var out = SurfaceHistory(1.0, 0.0, normal, vec3<f32>(0.0), 1.0, 0.0, false);

    let rt_gi_mode_eff = select(RT_GI_OFF, opt_rt_gi_mode(), rt_is_active());
    let want_ao = opt_shader_ao() != AO_MODE_NONE || rt_gi_mode_eff != RT_GI_OFF;
    let want_ssrt = opt_shadow_ssrt() && frame.dimension != -1;
    if ((!want_ao && !want_ssrt) || frame.reset_reasons != 0u) {
        return out;
    }

    let prev_screen = reproject_world_pos_mat(
        frame.previous_view_projection, frame.camera_motion, scene_pos, frame.previous_jitter, false
    );
    if (any(prev_screen.xy < vec2<f32>(0.0)) || any(prev_screen.xy > vec2<f32>(1.0))) {
        return out;
    }

    let cur_lin_z = max0(-(frame.view * vec4<f32>(scene_pos, 1.0)).z);
    let dz_scale = max(1.0, cur_lin_z * 0.015);
    let half_dims = vec2<i32>(textureDimensions(ao_history_previous, 0));
    let max_t = half_dims - vec2<i32>(1);
    let half_pos = prev_screen.xy * vec2<f32>(half_dims) - vec2<f32>(0.5);
    let i0 = vec2<i32>(floor(half_pos));
    let f = fract(half_pos);

    var upscaled = vec4<f32>(0.0);
    var w_sum = 0.0;
    var ssrt_vis_sum = 0.0;
    var sss_sum = 0.0;
    var sss_w = 0.0;
    var blk_w = 0.0;
    var best_dz = 1e9;
    var best_hist = vec4<f32>(1.0, 0.0, 0.5, 0.5);
    var best_meta = vec4<f32>(0.0, 0.0, 1.0, 0.0);

    for (var dy: i32 = 0; dy < 2; dy = dy + 1) {
        for (var dx: i32 = 0; dx < 2; dx = dx + 1) {
            let tt = clamp(i0 + vec2<i32>(dx, dy), vec2<i32>(0), max_t);
            let m = unpack_ao_meta_full(textureLoad(ao_meta_previous, tt, 0).x);
            if (m.x <= 0.0 || m.y <= 0.0) { continue; }
            let h = textureLoad(ao_history_previous, tt, 0);
            let dz = abs(m.x - cur_lin_z);
            if (dz < best_dz) {
                best_dz = dz;
                best_hist = h;
                best_meta = m;
            }
            let bil = select(1.0 - f.x, f.x, dx == 1) * select(1.0 - f.y, f.y, dy == 1);
            let w = exp2(-10.0 * dz / dz_scale) * bil;
            upscaled += h * w;
            w_sum += w;
            ssrt_vis_sum += m.z * w;
            if (m.w < 0.0) { blk_w += w; } else { sss_sum += m.w * w; sss_w += w; }
        }
    }

    if (w_sum > 1e-4) {
        let inv_w = rcp(w_sum);
        upscaled *= inv_w;
        out.ssrt_vis = clamp01(ssrt_vis_sum * inv_w);
        out.ssrt_sss = select(sss_sum / max(sss_w, EPS), -1.0, blk_w >= sss_w);
        out.ssrt_valid = true;
    } else if (best_dz < max(2.0, cur_lin_z * 0.15)) {
        // Photon d4_deferred_shading.fsh:436 nearest-geometry fallback on thin distant foliage
        upscaled = best_hist;
        out.ssrt_vis = best_meta.z;
        out.ssrt_sss = best_meta.w;
        out.ssrt_valid = true;
    } else {
        return out;
    }

    if (!want_ao) { return out; }
    if (rt_gi_mode_eff == RT_GI_FULL) {
        out.ao = clamp01(upscaled.a);
        out.indirect_gi = max0_3(upscaled.rgb) * rt_gi_intensity;
        return out;
    }

    out.ao = clamp01(upscaled.x);
    out.ambient_sss = clamp01(upscaled.y);
    let bent_xy = clamp01_2(upscaled.zw) * 2.0 - vec2<f32>(1.0);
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

fn shade_translucent_material(input: MaterialInput, portal_lod: f32) -> Surface {
    let scene_pos = input.position;
    let world_pos = scene_pos + frame.camera_position;
    let is_water = input.material == MAT_WATER || input.fluid == 1u;
    let world_dir = normalize_safe3(scene_pos);
    var flat_normal = normalize_safe3(input.normal);
    // Horizon's fluid mesher emits water back-faces with QuadLook.face = Up (+Y);
    // flip to face the camera so underwater water-surface waves, reflections & refraction match Photon 1:1.
    if (is_water && dot(flat_normal, world_dir) > 0.0) {
        flat_normal = -flat_normal;
    }
    let view_pos = (frame.view * vec4<f32>(scene_pos, 1.0)).xyz;
    let view_dist = length(view_pos);
    let front_clip = frame.projection * vec4<f32>(view_pos, 1.0);
    let front_depth = clamp01(front_clip.z / max(front_clip.w, EPS));
    let screen_pos = vec3<f32>(input.screen, front_depth);

    let full_dims = vec2<i32>(textureDimensions(opaque_depth));
    let full_dims_f = vec2<f32>(full_dims);
    let max_t = full_dims - vec2<i32>(1);
    let px_t = clamp(vec2<i32>(input.screen * full_dims_f), vec2<i32>(0), max_t);
    let back_depth = textureLoad(opaque_depth, px_t, 0);
    let back_is_sky = back_depth <= 0.0;

    var back_world_pos: vec3<f32>;
    var layer_dist: f32;
    if (back_is_sky) {
        back_world_pos = frame.camera_position + world_dir * frame.render_distance;
        layer_dist = max0(frame.render_distance - view_dist);
    } else {
        let back_view = screen_to_view_pos_mat(
            frame.projection_inverse,
            input.screen,
            back_depth,
            frame.jitter,
            true
        );
        let back_scene = (frame.view_inverse * vec4<f32>(back_view, 1.0)).xyz;
        back_world_pos = back_scene + frame.camera_position;
        layer_dist = distance(scene_pos, back_scene);
    }

    let light_col = frame_state_buf[FS_LIGHT_DIRECT].rgb;
    var ambient_col = frame_state_buf[FS_LIGHT_AMBIENT].rgb;
    if (frame.dimension == 0) {
        ambient_col = select(
            textureLoad(sky_map, vec2<i32>(SKY_MAP_DATA_X, 1), 0).rgb,
            sky_sh_buf[9].rgb,
            sh_skylight
        );
    }

    var light_levels = clamp01_2(input.light);
    var normal = flat_normal;
    var normal_tangent = vec3<f32>(0.0, 0.0, 1.0);
    var frag_alpha = input.albedo.a;
    var mat: Material;

    if (is_water) {
        let albedo_tex_srgb = vec4<f32>(
            pow(clamp01_3(input.albedo.rgb), vec3<f32>(1.0 / 2.2)),
            input.albedo.a
        );
        let tint_srgb = pow(clamp01_3(input.tint.rgb), vec3<f32>(1.0 / 2.2));
        mat = get_water_material(
            albedo_tex_srgb,
            tint_srgb,
            world_dir,
            flat_normal,
            layer_dist,
            light_levels,
            ambient_col,
            &frag_alpha
        );

        if (water_waves) {
            var tbn_fixed: mat3x3<f32>;
            if (abs(flat_normal.y) > 0.99) {
                tbn_fixed = mat3x3<f32>(
                    vec3<f32>(1.0, 0.0, 0.0),
                    vec3<f32>(0.0, 0.0, 1.0),
                    vec3<f32>(0.0, select(-1.0, 1.0, flat_normal.y >= 0.0), 0.0)
                );
            } else {
                let t_vec = normalize_safe3(input.tangent.xyz);
                let b_vec = normalize_safe3(cross(flat_normal, t_vec) * input.tangent.w);
                tbn_fixed = mat3x3<f32>(t_vec, b_vec, flat_normal);
            }

            var w_coord = -(world_pos * tbn_fixed).xy;
            let vert_side = abs(flat_normal.y) < EPS;
            let flowing = abs(flat_normal.y) < 0.99 || vert_side;
            var flow_dir = vec2<f32>(0.0);
            if (vert_side) {
                flow_dir = (vec3<f32>(0.0, 1.0, 0.0) * tbn_fixed).xy;
            } else if (flowing) {
                flow_dir = normalize_safe2(flat_normal.xz);
            }

            if (opt_water_parallax()) {
                let dir_tan = world_dir * tbn_fixed;
                w_coord = get_water_parallax_coord(dir_tan, w_coord, flow_dir, flowing);
            }

            normal_tangent = get_water_normal(
                scene_pos,
                flat_normal,
                w_coord,
                flow_dir,
                light_levels.y,
                flowing
            );
            normal = normalize_safe3(tbn_fixed * normal_tangent);
        }
    } else {
        let albedo_lin709 = max0_3(input.albedo.rgb * input.tint.rgb);
        var albedo_srgb = pow(clamp01_3(albedo_lin709), vec3<f32>(1.0 / 2.2));
        if (white_world) {
            albedo_srgb = vec3<f32>(1.0);
        }

        if (fancy_nether_portal && input.material == MAT_LIGHT_NETHER_PORTAL) {
            let portal = draw_nether_portal(
                input.uv,
                portal_lod,
                input.screen * full_dims_f,
                world_dir,
                flat_normal,
                input.tangent,
                layer_dist
            );
            albedo_srgb = portal.rgb;
            frag_alpha = portal.a;
        }

        mat = material_from(
            albedo_srgb,
            input.material,
            world_pos,
            flat_normal,
            frame.camera_position,
            hardcoded_specular,
            hardcoded_emission,
            hardcoded_sss
        );

        if (block_pbr_maps()) {
            if (normal_mapping) {
                let nm_raw = block_normal_map(input.uv);
                let nm_dec = decode_labpbr_normal(nm_raw.xyz);
                normal_tangent = nm_dec.xyz;
                let t_vec = normalize_safe3(input.tangent.xyz);
                let b_vec = normalize_safe3(cross(flat_normal, t_vec) * input.tangent.w);
                let tbn = mat3x3<f32>(t_vec, b_vec, flat_normal);
                normal = normalize_safe3(tbn * normal_tangent);
                light_levels *= mix(0.7, 1.0, nm_dec.w);
            }
            if (specular_mapping) {
                mat = decode_labpbr_specular(block_specular_map(input.uv), mat);
            }
        }
    }

    let NoL = dot(normal, frame.light_direction);
    let NoV = clamp01(dot(normal, -world_dir));
    let LoV = dot(frame.light_direction, -world_dir);
    let half_norm = inverseSqrt(max(2.0 * LoV + 2.0, EPS));
    let LoH = LoV * half_norm + half_norm;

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
                let sh_scene_pos = scene_pos + flat_normal * select(0.0, 0.045, is_water && water_displacement);
                sh_near = get_filtered_shadows(
                    sh_scene_pos, flat_normal, input.screen, light_levels.y, cloud_sh,
                    mat.sss_amount, &shadow_dist_fade, &sss_d_near
                );
            }
            let dsh = blend_distant_shadow_ssrt(
                sh_near, sss_d_near, shadow_dist_fade, light_levels.y, 1.0, 0.0, false, false
            );
            shadows_col = dsh.shadows_col;
            sss_depth = dsh.sss_depth;
            diffuse_fade = dsh.diffuse_fade;
        }
    }

    var frag_rgb = get_diffuse_lighting(
        mat, scene_pos, normal, flat_normal, flat_normal, shadows_col, light_levels,
        1.0, 0.0, sss_depth, cloud_sh, diffuse_fade, input.colored_light, NoL, LoV
    ) * frag_alpha;

    if (frame.dimension != -1) {
        let is_night = frame.dimension == 0 && is_night_light(frame.light_direction, frame.sun_direction);
        let light_rad = select(sun_angular_radius, moon_angular_radius, is_night) * DEGREE;
        let skip_new_moon = is_night && (frame.moon_phase & 7u) == 4u;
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
        frag_rgb += spec_hl * light_col * shadows_col * cloud_sh;
    }

    if (mat.ssr_multiplier > EPS && reflections && (opt_environment_reflections() || sky_reflections)) {
        frag_rgb += get_translucent_reflections(
            mat,
            screen_pos,
            view_pos,
            world_pos,
            normal,
            flat_normal,
            world_dir,
            light_levels.y,
            light_col,
            ambient_col,
            is_water
        );
    }

    var tr_col = vec4<f32>(frag_rgb, frag_alpha);
    if (is_water) {
        tr_col = water_absorption_approx(
            tr_col,
            input.tint.rgb,
            light_col,
            ambient_col,
            light_levels,
            sss_depth,
            layer_dist,
            LoV,
            frame.eye_in != 1u || dot(flat_normal, world_dir) >= 0.0,
            cloud_sh
        );
        if (snells_window && frame.eye_in == 1u) {
            tr_col.a = mix(tr_col.a, 1.0, fresnel_dielectric_n(NoV, AIR_IOR / WATER_IOR).x);
        }
    }

    let biome_cave = frame_state_buf[FS_BIOME_W1].z;
    let nether_amb = frame_state_buf[FS_LIGHT_AMBIENT].rgb;
    let cf = eval_common_fog(
        view_dist,
        false,
        frame.eye_in,
        frame.blindness,
        frame.darkness_factor,
        biome_cave,
        frame.dimension,
        nether_amb
    );
    tr_col = vec4<f32>(tr_col.rgb * cf.a + cf.rgb, clamp01(tr_col.a));

    let bf = select(
        1.0,
        border_fog_factor(scene_pos, world_dir, frame.render_distance, frame.dimension == -1),
        border_fog
    );

    if (is_water) {
        // RT physical Snell refraction + screen reuse fallback (with Photon analytic water/air fog)
        var refr_uv = input.screen;
        var rt_refr_col = vec3<f32>(0.0);
        var use_rt_refr_col = false;
        let oc_dims = vec2<i32>(textureDimensions(opaque_color));
        var refr_back_world = back_world_pos;
        var refr_back_is_sky = back_is_sky;

        if (water_refraction && rt_is_active() && opt_rt_refraction()) {
            let eta = select(AIR_IOR / WATER_IOR, WATER_IOR / AIR_IOR, frame.eye_in == 1u);
            let refr_dir = refract(world_dir, normal, eta);
            if (dot(refr_dir, refr_dir) > 0.01) {
                let refr_origin = scene_pos - flat_normal * 0.025;
                let reach = clamp(f32(rt_reflection_distance), 16.0, min(max(frame.ray_distance, 32.0), 128.0));
                let layers = rt_layer_mask(opt_rt_reflections_mode() == RT_REFL_FULL, false);
                let hit = trace_layers(refr_origin, refr_dir, reach, layers);
                if (hit.distance >= 0.0) {
                    refr_back_world = hit.position + frame.camera_position;
                    refr_back_is_sky = false;
                    var used_screen = false;
                    if (!hit.entity) {
                        var h_uv = vec2<f32>(0.0);
                        var hlin_z = 0.0;
                        if (rt_project_screen_pos(hit.position, &h_uv, &hlin_z)) {
                            let cand_t = clamp(vec2<i32>(h_uv * full_dims_f), vec2<i32>(0), max_t);
                            let depth_refr = textureLoad(opaque_depth, cand_t, 0);
                            if (depth_refr > 0.0) {
                                let slin_z = screen_depth_to_linear_z(frame.projection_inverse, depth_refr);
                                if (abs(slin_z - hlin_z) < max(0.55, hlin_z * 0.045)) {
                                    refr_uv = h_uv;
                                    used_screen = true;
                                }
                            }
                        }
                    }
                    if (!used_screen) {
                        var dv = 0.0;
                        if (frame.dimension != -1 && dot(hit.normal, frame.light_direction) > 0.0 && hit.light.y > 0.05) {
                            dv = rt_eval_shadow_map_vis(hit.position, hit.normal, hit.light.y);
                        }
                        rt_refr_col = rt_eval_hit_radiance(hit, dv, opt_rt_block_lights());
                        // water_absorption_approx() already applies absorption for `layer_dist`; only absorb extra refracted depth.
                        if (frame.eye_in == 0u) {
                            let extra_depth = clamp(hit.distance - layer_dist, 0.0, 4.5);
                            rt_refr_col *= exp(-water_base_absorption_coeff() * extra_depth);
                        }
                        use_rt_refr_col = true;
                    }
                } else {
                    refr_back_world = frame.camera_position + refr_dir * frame.render_distance;
                    refr_back_is_sky = true;
                    rt_refr_col = get_translucent_sky_reflection(refr_dir, light_levels.y);
                    use_rt_refr_col = true;
                }
            }
        } else if (water_refraction) {
            let cand_uv = input.screen + normal_tangent.xy * rcp(max(view_dist, 1.0))
                * min(layer_dist, 8.0) * (0.1 * REFRACTION_INTENSITY);
            let cand_t = clamp(vec2<i32>(clamp01_2(cand_uv) * full_dims_f), vec2<i32>(0), max_t);
            let depth_refr = textureLoad(opaque_depth, cand_t, 0);
            if (depth_refr <= front_depth && all(cand_uv >= vec2<f32>(0.0)) && all(cand_uv <= vec2<f32>(1.0))) {
                refr_uv = cand_uv;
            }
        }

        let refr_t = clamp(
            vec2<i32>(clamp01_2(refr_uv) * vec2<f32>(oc_dims)),
            vec2<i32>(0),
            oc_dims - vec2<i32>(1)
        );
        let orig_working = rec709_to_working(
            max0_3(textureLoad(opaque_color, refr_t, 0).rgb)
        );
        var bg_working = select(orig_working, rt_refr_col, use_rt_refr_col);

        if (frame.dimension == 0) {
            let fog_params = unpack_fog_parameters(
                frame_state_buf[FS_FOG_RAYLEIGH],
                frame_state_buf[FS_FOG_MIE_SCAT],
                frame_state_buf[FS_FOG_MIE_EXT]
            );
            let af_behind = air_fog_analytic(
                world_pos,
                refr_back_world,
                refr_back_is_sky,
                frame.eye_light_smooth.y,
                frame.eye_light_smooth.y,
                1.0,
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
            bg_working = bg_working * af_behind.transmittance + af_behind.scattering;
        }

        var final_working = bg_working * (1.0 - tr_col.a) + tr_col.rgb;
        final_working = mix(orig_working, final_working, bf);
        return Surface(vec4<f32>(max0_3(working_to_rec709(final_working)), 1.0));
    }

    // Stained glass, ice, slime, honey, Nether portal: algebraically exact hardware SrcAlpha blend
    // Clamp to finite fp16 ceiling so bright specular glints at border_fog -> 0 never produce Inf.
    let out_a = clamp(tr_col.a * bf, 0.01, 1.0);
    let raw_lin709 = max0_3(working_to_rec709(tr_col.rgb * bf)) * rcp(out_a);
    let out_lin709 = select(
        vec3<f32>(0.0),
        min(raw_lin709, vec3<f32>(60000.0)),
        raw_lin709 >= vec3<f32>(0.0)
    );
    return Surface(vec4<f32>(out_lin709, out_a));
}

fn material(input: MaterialInput) -> Surface {
    let tex_lod = block_texture_lod();
    if (input.translucent) {
        return shade_translucent_material(input, tex_lod);
    }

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
    if (vanilla_ao && input.material != MAT_LEAVES && input.ao >= 0.00631 && input.ao < 0.999999) {
        let vao = pow(clamp01(input.ao), 1.0 / 2.2);
        let ao_active = opt_shader_ao() != AO_MODE_NONE;
        let vao_str = select(1.0, 0.9, ao_active) * VANILLA_AO_INTENSITY;
        let vao_lift = select(0.0, 0.5 * (1.0 - ((1.0 - VANILLA_AO_INTENSITY) * 0.5)), ao_active);
        albedo_srgb *= lift(vao, vao_lift) * vao_str + (1.0 - vao_str);
    }

    let eff_mat_id = resolve_sprite_material_id(input.material, flat_normal, input.emission);
    var mat = material_from(
        albedo_srgb,
        eff_mat_id,
        world_pos,
        flat_normal,
        frame.camera_position,
        hardcoded_specular,
        hardcoded_emission,
        hardcoded_sss
    );
    mat.emission = gate_shared_emitter_emission(eff_mat_id, input.emission, mat.emission);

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
    if (frame.dimension == 0 && rain_puddles) {
        let wetness_eff = frame_state_buf[FS_WEATHER_STATE].w;
        if (wetness_eff > EPS) {
            let may_rain = frame_state_buf[FS_BIOME_MISC].x;
            let _puddle = apply_rain_puddles(
                world_pos,
                scene_pos,
                flat_normal,
                light_levels,
                input.material,
                wetness_eff,
                frame.rain,
                may_rain,
                frame.time,
                &normal,
                &mat
            );
        }
    }

    // Temporally accumulated GTAO / SSAO / RT AO + Indirect GI + SHADOW_SSRT
    let hist = sample_surface_ao(scene_pos, normal);
    let ao = hist.ao;

    // Lighting dot products
    let NoL = dot(normal, frame.light_direction);
    let LoV = dot(frame.light_direction, -world_dir);

    // Cloud shadows & direct shadows (Overworld & End)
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
                    scene_pos, flat_normal, input.screen, light_levels.y, cloud_sh,
                    mat.sss_amount, &shadow_dist_fade, &sss_d_near
                );
            }
            let dsh = blend_distant_shadow_ssrt(
                sh_near, sss_d_near, shadow_dist_fade, light_levels.y,
                hist.ssrt_vis, hist.ssrt_sss, hist.ssrt_valid, mat.sheen_amount > 0.75
            );
            shadows_col = dsh.shadows_col;
            sss_depth = dsh.sss_depth;
            diffuse_fade = dsh.diffuse_fade;
        }
    }

    // Diffuse lighting
    var color = get_diffuse_lighting(
        mat, scene_pos, normal, flat_normal, hist.bent_normal, shadows_col, light_levels,
        ao, hist.ambient_sss, sss_depth, cloud_sh, diffuse_fade, input.colored_light, NoL, LoV
    );
    color += hist.indirect_gi * mat.albedo * select(1.0, 0.5, mat.is_metal);

    // Specular highlight
    if (frame.dimension != -1 && NoL > EPS && max_of3(shadows_col) > 0.0 && cloud_sh > 0.0 && ao > 0.0) {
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

    // Border fog & common fog (SSR in post is scaled by border_fog * common_fog_alpha for exact equivalence)
    color = apply_surface_border_and_common_fog(color, scene_pos, world_dir);

    // Store surface normal, smoothness, and packed metadata for p3_ao and p4 SSR/Purkinje
    let smoothness = clamp01(1.0 - sqrt(clamp01(mat.roughness)));
    let packed_f0 = select(mat.f0, mat.f0 * mat.albedo, mat.is_hardcoded_metal);
    let surf_data = pack_surface_data(light_levels, mat.ssr_multiplier, mat.is_metal, packed_f0);
    set_surface(normal, smoothness, surf_data);

    let out_lin709 = max0_3(working_to_rec709(color));
    return Surface(vec4<f32>(out_lin709, input.albedo.a));
}
