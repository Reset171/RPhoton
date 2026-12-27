// RPhoton diffuse lighting, subsurface scattering, SH skylight, colored blocklight
// (Tier 1 3D light grid + Tier 2 Ultra RT stained-glass light rays), and simple/border fog.
// Ported 1:1 from Photon Shaders: include/lighting/diffuse_lighting.glsl,
// include/lighting/colors/blocklight_color.glsl, include/lighting/lpv/blocklight.glsl,
// and include/fog/simple_fog.glsl.

const NIGHT_VISION_SCALE: f32 = 1.5;
const METAL_DIFFUSE_AMOUNT: f32 = 0.5;
// --- Pure lighting & fog functions (directly verified in GPU parity probes) ---
// (get_blocklight_color_base & get_blocklight_falloff live in shared/color.wgsl;
//  SSS_DENSITY, sss_approx_vps & sss_approx_blur live in lighting/bsdf.wgsl)

fn get_skylight_falloff(skylight: f32, is_overworld: bool) -> f32 {
    return select(1.0, sqr(skylight), is_overworld);
}

// --- Hardware RT stained-glass transmission step (Tier 2 Colored Lights & RT Sun Shadows) ---
// Used strictly inside fragment material()/entity() when rt_common + ray_step are enabled.

struct RayState {
    tint: vec3<f32>,
    blocked: bool,
    hit_dist: f32,
    in_water: bool,
    water_dist: f32,
    water_tint: vec3<f32>,
    early_exit: bool,
};

fn ray_step(c: RayCandidate, state: ptr<function, RayState>) -> u32 {
    if (c.layer == RAY_SOLID || c.layer == RAY_ENTITY) {
        if (candidate_stops(c)) {
            (*state).blocked = true;
            if ((*state).early_exit) {
                return RAY_STOP | RAY_END;
            }
            (*state).hit_dist = min((*state).hit_dist, c.distance);
            return RAY_STOP;
        }
        return RAY_PASS;
    }
    if (c.layer == RAY_TRANSLUCENT) {
        if (candidate_fluid(c) == 1u) {
            if (c.distance > 0.05) {
                (*state).in_water = true;
                if (c.distance < (*state).water_dist) {
                    (*state).water_dist = c.distance;
                    (*state).water_tint = candidate_tint(c).rgb;
                }
            }
            return RAY_PASS;
        }
        let mid = candidate_material(c);
        if (mid == MAT_TINTED_GLASS) {
            (*state).blocked = true;
            if ((*state).early_exit) {
                return RAY_STOP | RAY_END;
            }
            (*state).hit_dist = min((*state).hit_dist, c.distance);
            return RAY_STOP;
        }
        if (opt_shadow_color() && mid >= MAT_TINT_GLASS_MIN && mid <= MAT_TINT_GLASS_MAX) {
            let alb = candidate_albedo(c);
            let srgb_c = pow(clamp01_3(alb.rgb), vec3<f32>(1.0 / 2.2));
            let glass_tint = rec709_to_working(srgb_eotf_inv(mix(vec3<f32>(1.0), srgb_c, clamp01(alb.a))));
            // Idempotent minimum avoids double-attenuation if hardware visits a pane twice
            (*state).tint = min((*state).tint, glass_tint);
        }
    }
    return RAY_PASS;
}

// --- Full Stage Lighting (Blocklight, SH Skylight, Diffuse, Border/Common Fog) ---

// Optional Custom tab dynamic lights using Horizon's frame.dynamic_lights (up to 16 nearest
// held/dropped glowing items and burning entities). Disabled by default for 1:1 Photon parity.
fn eval_dynamic_lights(
    scene_pos: vec3<f32>,
    flat_normal: vec3<f32>,
    bl_color: vec3<f32>,
    ao: f32,
    directional_lighting: f32
) -> vec3<f32> {
    if (!custom_dynamic_lights || frame.dynamic_light_count == 0u) {
        return vec3<f32>(0.0);
    }
    let count = min(frame.dynamic_light_count, 16u);
    var accum = 0.0;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let dl = frame.dynamic_lights[i];
        let level = dl.w;
        if (level <= 0.0) {
            continue;
        }
        let to_l = dl.xyz - scene_pos;
        let dist_sq = dot(to_l, to_l);
        if (dist_sq >= level * level) {
            continue;
        }
        let inv_dist = inverseSqrt(max(dist_sq, EPS));
        let dist = dist_sq * inv_dist;
        let facing = clamp01(dot(flat_normal, to_l * inv_dist) * 0.5 + 0.5);
        let ndl = facing * 0.75 + 0.25;
        let att = sqr(clamp01(1.0 - dist / level));
        accum += att * ndl;
    }
    if (accum <= 0.0) {
        return vec3<f32>(0.0);
    }
    let dark_mul = mix(1.0, dampen(abs(cos(2.0 * frame.time))) * 0.67 + 0.2, frame.darkness_factor) * 0.75 + 0.25;
    return bl_color * (BLOCKLIGHT_SCALE * 0.85 * ao * directional_lighting * dark_mul * accum);
}

fn get_block_lighting(
    scene_pos: vec3<f32>,
    flat_normal: vec3<f32>,
    light_levels: vec2<f32>,
    ao: f32,
    directional_lighting: f32,
    colored_light_in: vec3<f32>
) -> vec3<f32> {
    let time_noon = frame_state_buf[FS_TIME_WEIGHTS].y;
    let bl_color = get_blocklight_color_base(blocklight_i);
    let bl_falloff = get_blocklight_falloff(
        light_levels.x,
        light_levels.y,
        ao,
        time_noon,
        frame.darkness_factor,
        frame.time
    );
    let mc_blocklight = (bl_falloff * directional_lighting) * (BLOCKLIGHT_SCALE * bl_color);

    var dark_mul = 1.0;
    if (frame.darkness_factor > 0.0) {
        dark_mul = mix(1.0, dampen(abs(cos(2.0 * frame.time))) * 0.67 + 0.2, frame.darkness_factor) * 0.75 + 0.25;
    }

    if (!opt_colored_lights() && !opt_rt_block_lights()) {
        var out_bl = mc_blocklight;
        if (handheld_lighting) {
            let dyn_working = rec709_to_working(max0_3(colored_light_in));
            if (max_of3(dyn_working) > EPS) {
                out_bl += dyn_working * (BLOCKLIGHT_SCALE * 0.65 * blocklight_i * ao * directional_lighting * dark_mul);
            }
        }
        out_bl += eval_dynamic_lights(scene_pos, flat_normal, bl_color, ao, directional_lighting);
        return out_bl;
    }

    // Fast exit beyond 64-block LPV/RT light grid radius (dist_fade == 1.0 -> pure mc_blocklight)
    let scene_max = max_of3(abs(scene_pos));
    if (scene_max >= 64.0) {
        return mc_blocklight;
    }

    // Tier 1: Horizon [[lights]] 3D grid + [[particle_lights]] / held dynamic colored light
    // Skip 3D grid lookup when vanilla blocklight == 0 (occ == 0 & mc_blocklight == 0 -> bit-exact).
    var lpv_blocklight = vec3<f32>(0.0);
    var grid_weight = 0.0;
    if (light_levels.x > 0.0) {
        let grid_sample = block_light_color(scene_pos + flat_normal * 0.5);
        grid_weight = smoothstep(0.0, 0.06, grid_sample.a);
        if (grid_weight > EPS) {
            let grid_working = rec709_to_working(max0_3(grid_sample.rgb));
            let occ = smoothstep(0.0, 0.125, light_levels.x);
            let density_boost = 1.0 + 0.45 * clamp01(grid_sample.a);
            let lpv_decay = 7.0 * density_boost * exp(-5.0 * (1.0 - light_levels.x)) * occ;
            lpv_blocklight = grid_working * (lpv_decay * ao * directional_lighting * blocklight_i);
        }
    }

    // Tier 2 (Custom RT Block Lights / Ultra + hardware RT): hardware-accelerated occlusion against solid walls.
    // Skip pixels with zero vanilla blocklight (outside emitter reach or behind opaque walls).
    var rt_used = false;
    if (rt_is_active() && opt_rt_block_lights() && light_levels.x > 0.002 && ray_light_count() > 0u) {
        let cell_range = ray_lights_near(scene_pos);
        let count = min(cell_range.y, 12u);
        if (count > 0u) {
            rt_used = true;
            var rt_accum_709 = vec3<f32>(0.0);
            var traced: u32 = 0u;
            let origin = scene_pos + flat_normal * 0.03;
            for (var i: u32 = 0u; i < count; i = i + 1u) {
                if (traced >= 8u) {
                    break;
                }
                let li = ray_light_at(cell_range.x + i);
                let rl = ray_light(li);
                if (rl.level <= 0.0) {
                    continue;
                }
                let to_l = rl.position - origin;
                let dist_sq = dot(to_l, to_l);
                if (dist_sq >= rl.level * rl.level) {
                    continue;
                }
                let facing_unnorm = dot(flat_normal, to_l);
                if (facing_unnorm <= 0.0) {
                    continue;
                }
                let inv_dist = inverseSqrt(max(dist_sq, EPS));
                let dist = dist_sq * inv_dist;
                let dir = to_l * inv_dist;
                let facing = facing_unnorm * inv_dist;
                let ndl = facing * 0.75 + 0.25;
                let att = sqr(clamp01(1.0 - dist / rl.level)) / (1.0 + 0.35 * dist_sq);
                let weight = att * ndl;
                if (weight < 0.003) {
                    continue;
                }
                traced = traced + 1u;
                let reach = rt_ray_block_entry(origin, dir, rl.position) - 0.01;
                if (reach <= 0.0 || !trace_any(origin, dir, reach)) {
                    rt_accum_709 += (max0_3(rl.color) / lpv_level_comp(rl.level)) * weight;
                }
            }
            let rt_accum = rec709_to_working(rt_accum_709) * (4.5 * blocklight_i);
            let rt_mix = select(0.65, 0.75, !opt_colored_lights());
            lpv_blocklight = mix(lpv_blocklight, rt_accum * ao * directional_lighting, rt_mix);
        }
    }

    // Keep linear mc_blocklight fallback only where neither the [[lights]] grid nor RT covered the cell
    // (e.g. modded lamps absent from [[lights]]) so colored lamps stay saturated without orange bleed.
    if (light_levels.x > 0.0) {
        lpv_blocklight = mix(mc_blocklight, lpv_blocklight, max(grid_weight, select(0.0, 1.0, rt_used)));
    }

    if (handheld_lighting) {
        let dyn_working = rec709_to_working(max0_3(colored_light_in));
        if (max_of3(dyn_working) > EPS) {
            lpv_blocklight += dyn_working * (BLOCKLIGHT_SCALE * 0.65 * blocklight_i * ao * directional_lighting);
        }
    }

    lpv_blocklight *= dark_mul;
    let dyn_lights = eval_dynamic_lights(scene_pos, flat_normal, bl_color, ao, directional_lighting);
    lpv_blocklight += dyn_lights;

    let dist_fade = linear_step(0.75, 1.0, scene_max * (1.0 / 64.0));
    return mix(lpv_blocklight, mc_blocklight + dyn_lights, dist_fade);
}

fn get_sky_lighting(
    mat: Material,
    bent_normal: vec3<f32>,
    light_levels: vec2<f32>,
    ao: f32,
    ambient_sss: f32,
    directional_lighting: f32
) -> vec3<f32> {
    let is_overworld = frame.dimension == 0;
    if (is_overworld && light_levels.y <= 0.0) {
        return vec3<f32>(0.0);
    }
    var skylight = vec3<f32>(0.0);
    var skylight_up = vec3<f32>(0.0);

    if (is_overworld && sh_skylight) {
        let sh = Sh3(
            mat3x3<f32>(sky_sh_buf[0].rgb, sky_sh_buf[1].rgb, sky_sh_buf[2].rgb),
            mat3x3<f32>(sky_sh_buf[3].rgb, sky_sh_buf[4].rgb, sky_sh_buf[5].rgb),
            mat3x3<f32>(sky_sh_buf[6].rgb, sky_sh_buf[7].rgb, sky_sh_buf[8].rgb)
        );
        skylight_up = max0_3(sky_sh_buf[9].rgb);
        skylight = max0_3(sh_evaluate_irradiance(sh, bent_normal, ao));
        skylight = mix(skylight_up, skylight, sqr(light_levels.y));
    } else {
        let amb = textureLoad(sky_map, vec2<i32>(SKY_MAP_DATA_X, 1), 0).rgb;
        skylight = amb * ao * select(1.0, skylight_i, is_overworld);
        skylight_up = skylight;
    }

    // Skylight SSS
    skylight = mix(skylight, 0.5 * skylight_up * ao, mat.sss_amount);
    skylight += ambient_sss * skylight_up * mat.sss_amount * 2.0;

    if (frame.dimension == -1) {
        skylight = 16.0 * directional_lighting
                 * mix(skylight, vec3<f32>(dot(skylight, LUMINANCE_REC2020)), 0.5);
    }

    return skylight * get_skylight_falloff(light_levels.y, is_overworld);
}

fn get_diffuse_lighting(
    mat: Material,
    scene_pos: vec3<f32>,
    normal: vec3<f32>,
    flat_normal: vec3<f32>,
    bent_normal: vec3<f32>,
    shadows_col: vec3<f32>,
    light_levels: vec2<f32>,
    ao: f32,
    ambient_sss: f32,
    sss_depth_in: f32,
    cloud_shadows_val: f32,
    shadow_distance_fade: f32,
    colored_light_in: vec3<f32>,
    NoL: f32,
    LoV: f32
) -> vec3<f32> {
    var lighting = vec3<f32>(0.0);

    let directional_lighting = (0.9 + 0.1 * normal.x) * (0.8 + 0.2 * abs(flat_normal.y))
                             + 2.0 * ambient_sss * mat.sss_amount;

    let sss_blocked = sss_depth_in < 0.0 || light_levels.y < 0.1;
    let sss_depth = max0(sss_depth_in);

    // Direct sun/moon/End light
    if (frame.dimension != -1) {
        let light_color = frame_state_buf[FS_LIGHT_DIRECT].rgb;
        let use_vps = opt_shadow_vps();

        if (shadows) {
            var diffuse = vec3<f32>(
                lift(max0(NoL), 0.25 * rcp(max(shading_strength, 0.01)))
                * (1.0 - 0.5 * mat.sss_amount)
            );
            var bounced = vec3<f32>(0.0);
            if (min_of3(shadows_col) < 1.0 && light_levels.y > 0.0) {
                bounced = 0.033 * (vec3<f32>(1.0) - shadows_col) * (1.0 - 0.1 * max0(normal.y))
                        * pow1d5(ao + EPS) * pow4(light_levels.y) * BOUNCED_LIGHT_I;
            }

            var sss = vec3<f32>(0.0);
            if (!sss_blocked && mat.sss_amount >= EPS) {
                if (use_vps) {
                    sss = sss_approx_vps(
                        mat.albedo,
                        mat.sss_amount,
                        mat.sheen_amount,
                        mix(sss_depth, 0.0, shadow_distance_fade),
                        LoV,
                        sss_intensity,
                        sss_sheen
                    );
                } else {
                    sss = sss_approx_blur(
                        mat.albedo,
                        mat.sheen_amount,
                        LoV,
                        shadows_col.x,
                        sss_intensity
                    );
                }
                sss *= mix(
                    1.0,
                    (ao + PI * ambient_sss) * (clamp01(NoL) * 0.8 + 0.2),
                    clamp01(shadow_distance_fade)
                );
            }

            if (ao_in_sunlight) {
                diffuse *= sqr(ao);
            }

            if (use_vps) {
                lighting += diffuse * shadows_col + bounced + sss;
            } else {
                lighting += mix(diffuse, sss, mat.sss_amount) * shadows_col + bounced;
            }
        } else {
            let sss = vec3<f32>(0.08 * (5.0 * sss_intensity) * PI)
                    + 0.5 * mat.sheen_amount * rcp3(mat.albedo + vec3<f32>(EPS))
                    * henyey_greenstein_phase(-LoV, 0.5)
                    * linear_step(-0.8, -0.2, -LoV);
            var diffuse = vec3<f32>(lift(max0(NoL), 0.5 * rcp(max(shading_strength, 0.01))) * 0.6 + 0.4)
                        * (shadows_col * 0.8 + vec3<f32>(0.2));
            diffuse = diffuse + max0_3(sss * lift(mat.sss_amount, 5.0));
            diffuse *= (0.9 + 0.1 * normal.x) * (0.8 + 0.2 * abs(flat_normal.y));
            diffuse *= ao * pow4(light_levels.y) * (dampen(frame.light_direction.y) * 0.5 + 0.5);
            lighting += diffuse;
        }

        lighting *= light_color * cloud_shadows_val;
    }

    // Skylight / Nether / End ambient
    lighting += get_sky_lighting(mat, bent_normal, light_levels, ao, ambient_sss, directional_lighting);

    // Blocklight
    lighting += get_block_lighting(
        scene_pos,
        flat_normal,
        light_levels,
        ao,
        directional_lighting,
        colored_light_in
    );

    // Emission
    lighting += mat.emission * (40.0 * emission_strength);

    // Overworld cave lighting & night vision
    if (frame.dimension == 0) {
        lighting += 0.15 * CAVE_LIGHTING_I * directional_lighting * ao
                  * (1.0 - light_levels.y * light_levels.y)
                  * (1.0 - 0.7 * frame.darkness_factor);
        lighting += frame.night_vision * NIGHT_VISION_SCALE * directional_lighting * ao;
    }

    return max0_3(lighting) * mat.albedo * RCP_PI
         * select(1.0, METAL_DIFFUSE_AMOUNT, mat.is_metal);
}

fn apply_surface_border_and_common_fog(
    col_in: vec3<f32>,
    scene_pos: vec3<f32>,
    world_dir: vec3<f32>
) -> vec3<f32> {
    var col = col_in;
    let biome_cave = frame_state_buf[FS_BIOME_W1].z;
    let view_dist = length(scene_pos);

    if (border_fog) {
        var bf_col = vec3<f32>(0.0);
        if (frame.dimension == 0) {
            let sun_col = frame_state_buf[FS_LIGHT_SUN].rgb;
            let moon_col = frame_state_buf[FS_LIGHT_MOON].rgb;
            let sat_boost = frame_state_buf[FS_TIME_MISC].w;
            let atmo = atmosphere_scattering_sun_moon(
                world_dir,
                sun_col,
                frame.sun_direction,
                moon_col,
                frame.moon_direction,
                sat_boost,
                frame.rain,
                frame.moon_phase
            );
            let h_dir = normalize(vec3<f32>(world_dir.x, min(world_dir.y, -0.1), world_dir.z));
            let h_uv = sky_map_uv_from_dir(h_dir);
            let h_col = textureSampleLevel(sky_map, galaxy_top_sampler, h_uv, 0.0).rgb;

            var h_fac = linear_step(0.1, 1.0, exp(-75.0 * sqr(frame.sun_direction.y + 0.0496)));
            h_fac = clamp01(h_fac + step(0.01, frame.rain));
            h_fac = max(h_fac, dampen(linear_step(0.15, 0.05, world_dir.y)));

            bf_col = mix(atmo, h_col, sqr(h_fac)) * (1.0 - biome_cave);
        } else {
            let s_uv = sky_map_uv_from_dir(world_dir);
            bf_col = textureSampleLevel(sky_map, galaxy_top_sampler, s_uv, 0.0).rgb;
        }
        let bf = border_fog_factor(scene_pos, world_dir, frame.render_distance, frame.dimension == -1);
        col = mix(bf_col, col, bf);
    }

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
    return col * cf.a + cf.rgb;
}
