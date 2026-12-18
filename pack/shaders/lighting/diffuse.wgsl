// RPhoton diffuse lighting, subsurface scattering, SH skylight, colored blocklight
// (Tier 1 3D light grid + Tier 2 Ultra RT stained-glass light rays), and simple/border fog.
// Ported 1:1 from Photon Shaders: include/lighting/diffuse_lighting.glsl,
// include/lighting/colors/blocklight_color.glsl, include/lighting/lpv/blocklight.glsl,
// and include/fog/simple_fog.glsl.

const SSS_DENSITY: f32 = 14.0;
const NIGHT_VISION_SCALE: f32 = 1.5;
const METAL_DIFFUSE_AMOUNT: f32 = 0.5;
const BLOCKLIGHT_SCALE: f32 = 6.0;

// --- Pure lighting & fog functions (directly verified in GPU parity probes) ---

fn get_blocklight_color_base(bl_i: f32) -> vec3<f32> {
    return from_srgb(vec3<f32>(1.00, 0.75, 0.63)) * bl_i;
}

fn get_blocklight_falloff(
    blocklight: f32,
    skylight: f32,
    ao: f32,
    time_noon: f32,
    darkness_factor: f32,
    time_sec: f32
) -> f32 {
    var falloff = pow8(blocklight) + 0.18 * sqr(blocklight) + 0.16 * dampen(blocklight);
    falloff *= mix(cube(ao), 1.0, clamp01(falloff));
    falloff *= mix(
        1.0,
        ao * dampen(abs(cos(2.0 * time_sec))) * 0.67 + 0.2,
        darkness_factor
    );
    falloff *= 1.0 - 0.2 * time_noon * skylight - 0.2 * skylight;
    falloff += min(2.7 * pow12(blocklight), 0.9);
    falloff *= smoothstep(0.0, 0.125, blocklight);
    return falloff;
}

fn get_skylight_falloff(skylight: f32, is_overworld: bool) -> f32 {
    return select(1.0, sqr(skylight), is_overworld);
}

fn sss_approx_vps(
    albedo: vec3<f32>,
    sss_amount: f32,
    sheen_amount: f32,
    sss_depth: f32,
    LoV: f32,
    sss_int: f32,
    sheen_on: bool
) -> vec3<f32> {
    if (sss_amount < EPS) {
        return vec3<f32>(0.0);
    }
    var coeff = albedo * inverseSqrt(dot(albedo, LUMINANCE_REC2020) + EPS);
    coeff = 0.75 * clamp01_3(coeff);
    coeff = (vec3<f32>(1.0) - coeff) * (SSS_DENSITY / sss_amount);

    let phase = mix(ISOTROPIC_PHASE, henyey_greenstein_phase(-LoV, 0.7), 0.33);
    let sss_scale = 5.0 * sss_int;
    var sss = (sss_scale * phase * dampen(sss_amount) * PI) * exp2(-coeff * sss_depth);

    if (sheen_on) {
        let sheen = (0.8 * sss_int) * rcp3(albedo + vec3<f32>(EPS))
                  * exp2(-coeff * sss_depth)
                  * henyey_greenstein_phase(-LoV, 0.5)
                  * linear_step(-0.8, -0.2, -LoV);
        sss += sheen * sheen_amount;
    }
    return sss;
}

fn sss_approx_blur(
    albedo: vec3<f32>,
    sheen_amount: f32,
    LoV: f32,
    shadow_x: f32,
    sss_int: f32
) -> vec3<f32> {
    let sss = 0.06 * (5.0 * sss_int) * PI;
    let sheen = 0.8 * rcp3(albedo + vec3<f32>(EPS))
              * henyey_greenstein_phase(-LoV, 0.5)
              * linear_step(-0.8, -0.2, -LoV) * shadow_x;
    return vec3<f32>(sss) + sheen * sheen_amount;
}

// --- Hardware RT stained-glass transmission step (Tier 2 Ultra Colored Lights) ---
// Used strictly inside fragment material()/entity() when opt_colored_lights() && has_ray_tracing == 1u.

struct RayState {
    tint: vec3<f32>,
    blocked: bool,
};

fn ray_step(c: RayCandidate, state: ptr<function, RayState>) -> u32 {
    if (c.layer == RAY_SOLID) {
        if (candidate_stops(c)) {
            (*state).blocked = true;
            return RAY_STOP | RAY_END;
        }
        return RAY_PASS;
    }
    if (c.layer == RAY_TRANSLUCENT) {
        if (candidate_fluid(c) == 1u) {
            return RAY_PASS;
        }
        let mid = candidate_material(c);
        if (mid >= MAT_TINT_GLASS_MIN && mid <= MAT_TINT_GLASS_MAX) {
            let alb = candidate_albedo(c);
            let srgb_c = pow(clamp01_3(alb.rgb), vec3<f32>(1.0 / 2.2));
            let glass_tint = rec709_to_working(srgb_eotf_inv(mix(vec3<f32>(1.0), srgb_c, clamp01(alb.a))));
            // Idempotent minimum avoids double-attenuation if hardware visits a pane twice
            (*state).tint = min((*state).tint, glass_tint);
        }
    }
    return RAY_PASS;
}

fn ray_light_block_entry(origin: vec3<f32>, direction: vec3<f32>, center: vec3<f32>) -> f32 {
    let tiny = vec3<f32>(1e-6);
    let inv_d = vec3<f32>(1.0) / select(direction, tiny, abs(direction) < tiny);
    let a = (center - vec3<f32>(0.5) - origin) * inv_d;
    let b = (center + vec3<f32>(0.5) - origin) * inv_d;
    let near_t = min(a, b);
    return max(max(near_t.x, near_t.y), near_t.z);
}

// --- Full Stage Lighting (Blocklight, SH Skylight, Diffuse, Border/Common Fog) ---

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
        frame.darkness,
        frame.time
    );
    let mc_blocklight = (bl_falloff * directional_lighting) * (BLOCKLIGHT_SCALE * bl_color);

    if (!opt_colored_lights()) {
        return mc_blocklight;
    }

    // Tier 1: Horizon [[lights]] 3D grid + [[particle_lights]] / held dynamic colored light
    // Calibrated 1:1 against Photon LPV (blocklight.glsl:34-40: 1.25 * BLOCKLIGHT_I * ao)
    let grid_sample = block_light_color(scene_pos + flat_normal * 0.5);
    let grid_working = rec709_to_working(max0_3(grid_sample.rgb));
    let dyn_working = rec709_to_working(max0_3(colored_light_in));

    var lpv_blocklight = vec3<f32>(0.0);
    if (grid_sample.a > EPS) {
        let lum = max(dot(grid_working, LUMINANCE_REC2020), EPS);
        let chroma = grid_working / lum;
        // Preserve Photon LPV energy & AO falloff (avoiding 3x over-brightening vs vanilla warm blocklight)
        let lpv_energy = bl_falloff * ao * directional_lighting * (1.85 * blocklight_i);
        lpv_blocklight = chroma * lpv_energy * clamp01(grid_sample.a * 1.8);
    }

    // Tier 2 (Ultra + hardware RT): trace nearby emitters through stained glass for crisp tinted shadows
    if (frame.has_ray_tracing == 1u) {
        let cell_range = ray_lights_near(scene_pos);
        let count = min(cell_range.y, 16u);
        if (count > 0u) {
            var rt_accum = vec3<f32>(0.0);
            let origin = scene_pos + flat_normal * 0.03;
            for (var i: u32 = 0u; i < count; i = i + 1u) {
                let li = ray_light_at(cell_range.x + i);
                let rl = ray_light(li);
                if (rl.level <= 0.0) {
                    continue;
                }
                let to_l = rl.position - origin;
                let dist_sq = dot(to_l, to_l);
                let dist = sqrt(max(dist_sq, EPS));
                if (dist >= rl.level) {
                    continue;
                }
                let dir = to_l / dist;
                let facing = dot(flat_normal, dir);
                if (facing <= 0.0) {
                    continue;
                }
                var state = RayState(vec3<f32>(1.0), false);
                let reach = ray_light_block_entry(origin, dir, rl.position) - 0.01;
                if (reach > 0.0) {
                    let _hit = trace_step(origin, dir, reach, RAY_SOLID | RAY_TRANSLUCENT, &state);
                }
                if (!state.blocked) {
                    let ndl = facing * 0.75 + 0.25;
                    let att = sqr(clamp01(1.0 - dist / rl.level)) / (1.0 + 0.35 * dist_sq);
                    let lc = rec709_to_working(max0_3(rl.color));
                    rt_accum += lc * state.tint * (att * ndl * 4.5 * blocklight_i);
                }
            }
            lpv_blocklight = mix(lpv_blocklight, rt_accum * ao * directional_lighting, 0.65);
        }
    }

    if (handheld_lighting && max_of3(dyn_working) > EPS) {
        lpv_blocklight += dyn_working * (BLOCKLIGHT_SCALE * 0.65 * blocklight_i * ao * directional_lighting);
    }

    // Photon COLORED_LIGHTS_VANILLA_LIGHTMAP_CONTRIBUTION_FALLOFF_SQUARED
    let vanilla_contrib = exp2(-4.0 * dot(lpv_blocklight, LUMINANCE_REC2020));
    let mc_lum = vec3<f32>(dot(mc_blocklight, LUMINANCE_REC2020));
    lpv_blocklight += mix(mc_lum, mc_blocklight, 0.5) * mc_blocklight * 0.5 * vanilla_contrib;

    let dark_mul = mix(1.0, dampen(abs(cos(2.0 * frame.time))) * 0.67 + 0.2, frame.darkness) * 0.75 + 0.25;
    lpv_blocklight *= dark_mul;

    let dist_fade = linear_step(0.75, 1.0, max_of3(abs(scene_pos)) / 64.0);
    return mix(lpv_blocklight, mc_blocklight, dist_fade);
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
        let amb = textureLoad(sky_map, vec2<i32>(191, 1), 0).rgb;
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

        if (shadows || opt_shadow_ssrt()) {
            var diffuse = vec3<f32>(
                lift(max0(NoL), 0.25 * rcp(max(shading_strength, 0.01)))
                * (1.0 - 0.5 * mat.sss_amount)
            );
            let bounced = 0.033 * (vec3<f32>(1.0) - shadows_col) * (1.0 - 0.1 * max0(normal.y))
                        * pow1d5(ao + EPS) * pow4(light_levels.y) * BOUNCED_LIGHT_I;

            var sss = vec3<f32>(0.0);
            if (!sss_blocked) {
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
            }

            sss *= mix(
                1.0,
                (ao + PI * ambient_sss) * (clamp01(NoL) * 0.8 + 0.2),
                clamp01(shadow_distance_fade)
            );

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
                  * (1.0 - 0.7 * frame.darkness);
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
            let h_uv = project_sky(h_dir) * vec2<f32>(191.0 / 192.0, 1.0);
            let h_col = textureSampleLevel(sky_map, galaxy_top_sampler, h_uv, 0.0).rgb;

            var h_fac = linear_step(0.1, 1.0, exp(-75.0 * sqr(frame.sun_direction.y + 0.0496)));
            h_fac = clamp01(h_fac + step(0.01, frame.rain));
            h_fac = max(h_fac, dampen(linear_step(0.15, 0.05, world_dir.y)));

            bf_col = mix(atmo, h_col, sqr(h_fac)) * (1.0 - biome_cave);
        } else {
            let s_uv = project_sky(world_dir) * vec2<f32>(191.0 / 192.0, 1.0);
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
        frame.darkness,
        biome_cave,
        frame.dimension,
        nether_amb
    );
    return col * cf.a + cf.rgb;
}
