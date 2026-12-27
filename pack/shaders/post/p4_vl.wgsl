// RPhoton [[post]] compute pass: Half-res (960x540) Volumetric Lighting & Fog.
// Writes vl_scat (scattering RGB) and vl_trans (transmittance RGB + bloomy_fog alpha).
// Ported 1:1 from Photon Shaders: program/c0_vl.fsh, include/fog/overworld/raymarched.glsl,
// include/fog/water_fog_vl.glsl, include/fog/end_fog_vl.glsl, and include/fog/lpv_fog.glsl.

const VL_WATER_MAX_RAY_LEN: f32 = 50.0;
const VL_WATER_MIN_STEPS: u32 = 16u;
const VL_WATER_MAX_STEPS: u32 = 25u;
const VL_END_MIN_STEPS: u32 = 16u;
const VL_END_MAX_STEPS: u32 = 25u;

fn vl_shadow_clip_to_uv(clip_xy: vec2<f32>) -> vec2<f32> {
    let dxy = shadow_distort(clip_xy);
    return vec2<f32>(dxy.x * 0.5 + 0.5, 0.5 - dxy.y * 0.5);
}

fn vl_shadow_depth_span() -> f32 {
    let m = frame.shadow_view_proj;
    return rcp(max(length(vec3<f32>(m[0].z, m[1].z, m[2].z)), 1e-6));
}

fn vl_translucent_shadow_tint(sc: vec4<f32>) -> vec3<f32> {
    if (sc.a >= 0.995) {
        if (min_of3(sc.rgb) >= 0.995) {
            return vec3<f32>(1.0);
        }
        let pure_tint = clamp01_3(max0_3(sc.rgb) * 2.75);
        let abs_coeff = biome_water_coeff(rec709_to_working(pure_tint), biome_water_color);
        return clamp01_3(exp(-abs_coeff * 5.0));
    }
    if (sc.a <= 0.01) {
        return vec3<f32>(1.0);
    }
    let sc_srgb = pow(clamp01_3(sc.rgb), vec3<f32>(1.0 / 2.2));
    return rec709_to_working(srgb_eotf_inv(mix(vec3<f32>(1.0), sc_srgb, sc.a)));
}

fn vl_plane_bounds(eye_y: f32, dir_y: f32, vol_bot: f32, vol_top: f32, far_dist: f32) -> vec2<f32> {
    if (abs(dir_y) < 1e-5) {
        if (eye_y >= vol_bot && eye_y <= vol_top) {
            return vec2<f32>(0.0, far_dist);
        }
        return vec2<f32>(0.0, -1.0);
    }
    let d_bot = (vol_bot - eye_y) / dir_y;
    let d_top = (vol_top - eye_y) / dir_y;
    if (eye_y < vol_bot) {
        return vec2<f32>(d_bot, select(d_top, -1.0, dir_y < 0.0));
    }
    if (eye_y < vol_top) {
        return vec2<f32>(0.0, select(d_top, d_bot, dir_y < 0.0));
    }
    return vec2<f32>(d_top, select(-1.0, d_bot, dir_y < 0.0));
}

// 1:1 with Photon include/fog/overworld/raymarched.glsl
fn raymarch_air_fog_vl(
    world_start: vec3<f32>,
    world_end: vec3<f32>,
    is_sky: bool,
    skylight: f32,
    dither: f32,
    fog_params: OverworldFogParameters,
    light_col: vec3<f32>,
    ambient_col: vec3<f32>
) -> FogResult {
    let diff = world_end - world_start;
    let len_sq = length_squared3(diff);
    let norm = inverseSqrt(max(len_sq, EPS));
    var ray_length = len_sq * norm;
    let world_dir = diff * norm;

    let vol_bot = sea_level - 24.0;
    let bounds = vl_plane_bounds(frame.camera_position.y, world_dir.y, vol_bot, AIR_FOG_VOLUME_TOP, frame.render_distance);
    if (bounds.y < 0.0) {
        return FogResult(vec3<f32>(0.0), vec3<f32>(1.0));
    }

    ray_length = select(ray_length, bounds.y, is_sky);
    ray_length = clamp(ray_length - bounds.x, 0.0, frame.render_distance);
    if (ray_length <= EPS) {
        return FogResult(vec3<f32>(0.0), vec3<f32>(1.0));
    }

    let step_count = min(
        u32(f32(AIR_FOG_MIN_STEPS) + AIR_FOG_STEP_GROWTH * ray_length),
        AIR_FOG_MAX_STEPS
    );
    let step_length = ray_length * rcp(f32(step_count));
    let world_step = world_dir * step_length;
    var world_pos = world_start + world_dir * (bounds.x + step_length * dither);

    let sh_start = (frame.shadow_view_proj * vec4<f32>(world_start - frame.camera_position, 1.0)).xyz;
    let sh_dir = (frame.shadow_view_proj * vec4<f32>(world_dir, 0.0)).xyz;
    let sh_step = sh_dir * step_length;
    var sh_pos = sh_start + sh_dir * (bounds.x + step_length * dither);

    let has_sh = shadows && frame.has_shadow == 1u;
    let colored_shafts = has_sh && opt_air_fog_colored_shafts() && opt_shadow_color();
    let sh_dims = vec2<i32>(textureDimensions(shadow_map));
    let sh_dims_f = vec2<f32>(sh_dims);
    let sh_max_t = sh_dims - vec2<i32>(1);

    const WIND_XZ: vec2<f32> = vec2<f32>(0.0003, 0.00021);
    let wind_off = WIND_XZ * frame.time;

    var transmittance = vec3<f32>(1.0);
    var light_sun_r = vec3<f32>(0.0);
    var light_sun_m = vec3<f32>(0.0);
    var light_sky_r = vec3<f32>(0.0);
    var light_sky_m = vec3<f32>(0.0);

    for (var i: u32 = 0u; i < step_count; i = i + 1u) {
        var sh_col = vec3<f32>(1.0);
        if (has_sh) {
            let sz = sh_pos.z;
            if (sz >= 0.0 && sz <= 1.0) {
                let suv = vl_shadow_clip_to_uv(sh_pos.xy);
                let in_sh = all(suv >= vec2<f32>(0.0)) && all(suv <= vec2<f32>(1.0));
                if (in_sh) {
                    let st = clamp(vec2<i32>(suv * sh_dims_f), vec2<i32>(0), sh_max_t);
                    let depth1 = textureLoad(shadow_map, st, 0);
                    let vis = step(sz, depth1);
                    if (colored_shafts && vis > 0.0) {
                        let depth0 = textureLoad(shadow_map_translucent, st, 0);
                        if (depth0 <= sz) {
                            let sc = textureLoad(shadow_color, st, 0);
                            sh_col = select(vec3<f32>(1.0), vl_translucent_shadow_tint(sc), sc.a > 0.01);
                        }
                    } else {
                        sh_col = vec3<f32>(vis);
                    }
                }
            }
        }

        var c_noise = 0.5;
        if (air_fog_cloudy_noise) {
            c_noise = textureSampleLevel(noise, noise_sampler, 0.001 * world_pos.xz + wind_off, 0.0).w;
        }
        let density = air_fog_density_raw(
            world_pos.y,
            sea_level,
            overworld_fog_intensity,
            c_noise,
            air_fog_cloudy_noise
        ) * step_length;

        let step_od = fog_params.rayleigh_scattering_coeff * density.x
            + fog_params.mie_extinction_coeff * density.y;
        let step_t = exp(-step_od);
        let step_tf = (vec3<f32>(1.0) - step_t) / max(step_od, vec3<f32>(EPS));
        let vis_scat = step_tf * transmittance;

        light_sun_r += vis_scat * density.x * sh_col;
        light_sun_m += vis_scat * density.y * sh_col;
        light_sky_r += vis_scat * density.x;
        light_sky_m += vis_scat * density.y;

        transmittance *= step_t;
        if (max_of3(transmittance) < 0.01) {
            break;
        }
        world_pos += world_step;
        sh_pos += sh_step;
    }

    light_sun_r *= fog_params.rayleigh_scattering_coeff;
    light_sun_m *= fog_params.mie_scattering_coeff;
    light_sky_r *= fog_params.rayleigh_scattering_coeff;
    light_sky_m *= fog_params.mie_scattering_coeff;

    if (!is_sky) {
        let sky_fall = max(skylight, frame.eye_light_smooth.y);
        light_sky_r *= sky_fall;
        light_sky_m *= sky_fall;
    }

    let LoV = dot(world_dir, frame.light_direction);
    var scattering = 2.0 * (light_sky_r + light_sky_m) * ISOTROPIC_PHASE * ambient_col;

    var scat_amt = 1.0;
    var aniso = 1.0;
    let rain_fade = 1.0 - 0.9 * frame.rain;
    for (var j: i32 = 0; j < 4; j = j + 1) {
        let mie_phase = 0.7 * henyey_greenstein_phase(LoV, 0.5 * aniso)
            + 0.3 * henyey_greenstein_phase(LoV, -0.2 * aniso);
        scattering += scat_amt
            * (light_sun_r * ISOTROPIC_PHASE + light_sun_m * mie_phase)
            * light_col * rain_fade;
        scat_amt *= 0.5;
        aniso *= 0.7;
    }

    scattering *= clamp01(1.0 - frame.blindness - frame.darkness_factor);
    let evening_glow = 0.75 * linear_step(0.05, 1.0, exp(-300.0 * sqr(frame.sun_direction.y + 0.02)));
    scattering += scattering * evening_glow;

    return FogResult(max0_3(scattering), clamp01_3(transmittance));
}

// 1:1 with Photon include/fog/water_fog_vl.glsl
fn raymarch_water_fog_vl(
    world_start: vec3<f32>,
    world_end: vec3<f32>,
    is_sky: bool,
    dither: f32,
    light_col: vec3<f32>,
    ambient_col: vec3<f32>
) -> FogResult {
    const CAUSTICS_DIR_0: vec2<f32> = vec2<f32>(0.87758256, 0.47942554); // cos(0.5), sin(0.5)
    const CAUSTICS_DIR_1: vec2<f32> = vec2<f32>(-0.98999250, 0.14112001); // cos(3.0), sin(3.0)

    let abs_coeff = water_underwater_absorption_coeff();
    let scat_coeff = vec3<f32>(WATER_SCATTERING_UW_VAL);
    let ext_coeff = max(abs_coeff + scat_coeff, vec3<f32>(EPS));

    let diff = world_end - world_start;
    var ray_length = length(diff);
    let world_dir = select(vec3<f32>(0.0, 1.0, 0.0), diff * rcp(ray_length), ray_length > EPS);
    if (is_sky || ray_length > VL_WATER_MAX_RAY_LEN) {
        ray_length = VL_WATER_MAX_RAY_LEN;
    }

    let step_count = min(u32(f32(VL_WATER_MIN_STEPS) + 0.5 * ray_length), VL_WATER_MAX_STEPS);
    let step_length = ray_length * rcp(f32(step_count));
    let world_step = world_dir * step_length;
    var world_pos = world_start + world_dir * (step_length * dither);

    let sh_step = (frame.shadow_view_proj * vec4<f32>(world_step, 0.0)).xyz;
    var sh_pos = (frame.shadow_view_proj * vec4<f32>(world_pos - frame.camera_position, 1.0)).xyz;

    let m = frame.shadow_view_proj;
    let light_r = normalize_safe3(vec3<f32>(m[0].x, m[1].x, m[2].x));
    let light_u = normalize_safe3(vec3<f32>(m[0].y, m[1].y, m[2].y));
    let wp_mod = world_pos - 512.0 * floor(world_pos / 512.0);
    var caustics_pos = vec2<f32>(dot(light_r, wp_mod), dot(light_u, wp_mod));
    let caustics_step = vec2<f32>(dot(light_r, world_step), dot(light_u, world_step));

    let t = frame.time * 0.25;
    let LoV = dot(world_dir, frame.light_direction);
    let step_trans = exp(-ext_coeff * step_length);
    let depth_span = vl_shadow_depth_span();
    let has_sh = shadows && frame.has_shadow == 1u && frame.dimension != -1;
    let sh_dims = vec2<i32>(textureDimensions(shadow_map));
    let sh_dims_f = vec2<f32>(sh_dims);
    let sh_max_t = sh_dims - vec2<i32>(1);

    let wp0 = 0.7 * henyey_greenstein_phase(LoV, 0.5) + 0.3 * ISOTROPIC_PHASE;
    let wp1 = 0.7 * henyey_greenstein_phase(LoV, 0.25) + 0.3 * ISOTROPIC_PHASE;
    let wp2 = 0.7 * henyey_greenstein_phase(LoV, 0.125) + 0.3 * ISOTROPIC_PHASE;
    let wp3 = 0.7 * henyey_greenstein_phase(LoV, 0.0625) + 0.3 * ISOTROPIC_PHASE;

    var scattering = vec3<f32>(0.0);
    var transmittance = vec3<f32>(1.0);

    for (var i: u32 = 0u; i < step_count; i = i + 1u) {
        var sh_vis = 1.0;
        var dist_traveled = 0.0;
        var dist_sky = 15.0 - 15.0 * frame.eye_light_smooth.y + max0(frame.camera_position.y - world_pos.y);

        if (has_sh) {
            let sz = sh_pos.z;
            if (sz >= 0.0 && sz <= 1.0) {
                let suv = vl_shadow_clip_to_uv(sh_pos.xy);
                if (all(suv >= vec2<f32>(0.0)) && all(suv <= vec2<f32>(1.0))) {
                    let st = clamp(vec2<i32>(suv * sh_dims_f), vec2<i32>(0), sh_max_t);
                    let depth0 = textureLoad(shadow_map_translucent, st, 0);
                    let depth1 = textureLoad(shadow_map, st, 0);
                    sh_vis = step(sz, depth1);
                    dist_traveled = 0.5 * abs(depth0 - sz) * depth_span;
                    dist_sky = min(dist_traveled * max0(frame.light_direction.y), dist_sky);
                }
            }
        }

        var light_t = exp(-ext_coeff * dist_traveled) * sh_vis;
        var sky_t = exp(-ext_coeff * dist_sky);

        var caustics = 0.67 * textureSampleLevel(noise, noise_sampler, (caustics_pos + CAUSTICS_DIR_0 * t) * 0.02, 0.0).y;
        caustics += 0.33 * textureSampleLevel(noise, noise_sampler, (caustics_pos + CAUSTICS_DIR_1 * t) * 0.04, 0.0).y;
        caustics = linear_step(0.4, 0.5, caustics) + 0.15;

        let lc = light_col * caustics * transmittance;
        let ac = ambient_col * (ISOTROPIC_PHASE * transmittance);
        let lt1 = sqrt(max0_3(light_t));
        let st1 = sqrt(max0_3(sky_t));
        let lt2 = sqrt(max0_3(lt1));
        let st2 = sqrt(max0_3(st1));
        let lt3 = sqrt(max0_3(lt2));
        let st3 = sqrt(max0_3(st2));
        scattering += lc * (wp0 * light_t + 0.5 * wp1 * lt1 + 0.25 * wp2 * lt2 + 0.125 * wp3 * lt3);
        scattering += ac * (sky_t + 0.5 * st1 + 0.25 * st2 + 0.125 * st3);

        transmittance *= step_trans;
        world_pos += world_step;
        sh_pos += sh_step;
        caustics_pos += caustics_step;
    }

    scattering *= (vec3<f32>(1.0) - step_trans) * scat_coeff / ext_coeff;
    transmittance = pow(clamp01_3(transmittance), vec3<f32>(0.75));
    return FogResult(max0_3(scattering), clamp01_3(transmittance));
}

// 1:1 with Photon include/fog/end_fog_vl.glsl
fn end_fog_emission_vl(world_pos: vec3<f32>) -> vec3<f32> {
    let main_col = from_srgb(vec3<f32>(0.75, 0.33, 1.00)) * END_AMBIENT_I;
    const ALT_COL: vec3<f32> = vec3<f32>(0.125, 0.5, 0.25);
    const WIND0: vec3<f32> = vec3<f32>(0.01, 0.001, 0.005);
    const WIND1: vec3<f32> = vec3<f32>(-0.035, -0.005, -0.005);

    let base_n = textureSampleLevel(worley_3d, worley_3d_sampler, 0.02 * world_pos + WIND0 * frame.time, 0.0).y;
    let detail_n = textureSampleLevel(worley_3d, worley_3d_sampler, 0.04 * world_pos + WIND1 * frame.time, 0.0).y * 0.8 - 0.4;
    let color_n = textureSampleLevel(worley_3d, worley_3d_sampler, 0.02 * world_pos + vec3<f32>(0.2), 0.0).y;

    let dens = max0(linear_step(0.6, 0.9, base_n) + detail_n);
    let cmix = linear_step(0.5, 0.7, color_n);

    let view_dist = distance(world_pos, frame.camera_position);
    let fade_near = 1.0 - exp2(-0.1 * view_dist);
    let fade_far = exp2(-0.05 * view_dist);
    let fade_height = exp2(-0.05 * max0(frame.camera_position.y - 120.0)) * linear_step(0.0, 64.0, world_pos.y);

    return mix(main_col, ALT_COL, cmix) * (dens * fade_near * fade_far * fade_height);
}

fn raymarch_end_fog_vl(
    world_start: vec3<f32>,
    world_end: vec3<f32>,
    is_sky: bool,
    dither: f32,
    light_col: vec3<f32>,
    ambient_col: vec3<f32>
) -> FogResult {
    let end_col = from_srgb(vec3<f32>(0.75, 0.33, 1.00));
    const DENS_SCALE: f32 = 0.01;
    let abs_coeff = exp2(-end_col) * DENS_SCALE;
    let scat_coeff = vec3<f32>(DENS_SCALE);
    let ext_coeff = abs_coeff + scat_coeff;

    let diff = world_end - world_start;
    var ray_length = length(diff);
    let world_dir = select(vec3<f32>(0.0, 1.0, 0.0), diff * rcp(ray_length), ray_length > EPS);

    let bounds = vl_plane_bounds(frame.camera_position.y, world_dir.y, 0.0, 256.0, frame.render_distance);
    if (bounds.y < 0.0) {
        return FogResult(vec3<f32>(0.0), vec3<f32>(1.0));
    }

    ray_length = select(ray_length, bounds.y, is_sky);
    ray_length = clamp(ray_length - bounds.x, 0.0, frame.render_distance);
    if (ray_length <= EPS) {
        return FogResult(vec3<f32>(0.0), vec3<f32>(1.0));
    }

    let step_count = min(u32(f32(VL_END_MIN_STEPS) + 0.5 * ray_length), VL_END_MAX_STEPS);
    let step_length = ray_length * rcp(f32(step_count));
    let world_step = world_dir * step_length;
    var world_pos = world_start + world_dir * (bounds.x + step_length * dither);

    let sh_dir = (frame.shadow_view_proj * vec4<f32>(world_dir, 0.0)).xyz;
    let sh_step = sh_dir * step_length;
    var sh_pos = (frame.shadow_view_proj * vec4<f32>(world_start - frame.camera_position, 1.0)).xyz
        + sh_dir * (bounds.x + step_length * dither);

    let LoV = dot(world_dir, frame.light_direction);
    let has_sh = shadows && frame.has_shadow == 1u;
    let sh_dims = vec2<i32>(textureDimensions(shadow_map));
    let sh_dims_f = vec2<f32>(sh_dims);
    let sh_max_t = sh_dims - vec2<i32>(1);

    let end_sun_phase = (0.7 * henyey_greenstein_phase(LoV, 0.5) + 0.3 * ISOTROPIC_PHASE)
        + 0.5 * (0.7 * henyey_greenstein_phase(LoV, 0.25) + 0.3 * ISOTROPIC_PHASE)
        + 0.25 * (0.7 * henyey_greenstein_phase(LoV, 0.125) + 0.3 * ISOTROPIC_PHASE)
        + 0.125 * (0.7 * henyey_greenstein_phase(LoV, 0.0625) + 0.3 * ISOTROPIC_PHASE);
    let end_sun_term = light_col * end_sun_phase;
    let end_amb_term = ambient_col * (1.875 * ISOTROPIC_PHASE);

    var scattering = vec3<f32>(0.0);
    var transmittance = vec3<f32>(1.0);

    for (var i: u32 = 0u; i < step_count; i = i + 1u) {
        var sh_vis = 1.0;
        if (has_sh) {
            let sz = sh_pos.z;
            if (sz >= 0.0 && sz <= 1.0) {
                let suv = vl_shadow_clip_to_uv(sh_pos.xy);
                if (all(suv >= vec2<f32>(0.0)) && all(suv <= vec2<f32>(1.0))) {
                    let st = clamp(vec2<i32>(suv * sh_dims_f), vec2<i32>(0), sh_max_t);
                    sh_vis = step(sz, textureLoad(shadow_map, st, 0));
                }
            }
        }

        let dens = end_fog_density(world_pos.y) * step_length;
        let step_od = ext_coeff * dens;
        let step_t = exp(-step_od);
        let step_tf = (vec3<f32>(1.0) - step_t) / max(step_od, vec3<f32>(EPS));
        let vis_scat = step_tf * transmittance;

        scattering += (end_sun_term * sh_vis + end_amb_term) * (dens * vis_scat);

        if (end_glow) {
            scattering += 4.0 * end_fog_emission_vl(world_pos) * step_length * transmittance;
        }

        transmittance *= step_t;
        world_pos += world_step;
        sh_pos += sh_step;
    }

    scattering *= scat_coeff;
    transmittance = pow(clamp01_3(transmittance), vec3<f32>(0.75));
    return FogResult(max0_3(scattering), clamp01_3(transmittance));
}

fn compute(input: ComputeInput) {
    if (!input.in_bounds) {
        return;
    }

    let vl_dims = vec2<i32>(textureDimensions(vl_scat));
    let fog_texel = vec2<i32>(input.cell.xy);
    if (fog_texel.x >= vl_dims.x || fog_texel.y >= vl_dims.y) {
        return;
    }

    if (!opt_vl_fog() && !bloomy_fog) {
        textureStore(vl_scat, fog_texel, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(vl_trans, fog_texel, vec4<f32>(1.0, 1.0, 1.0, 1.0));
        return;
    }

    let uv = (vec2<f32>(fog_texel) + vec2<f32>(0.5)) / vec2<f32>(vl_dims);
    let full_dims = vec2<i32>(textureDimensions(scene_depth));
    let view_texel = clamp(vec2<i32>(uv * vec2<f32>(full_dims)), vec2<i32>(0), full_dims - vec2<i32>(1));
    let depth0 = textureLoad(scene_depth, view_texel, 0);
    let is_sky = depth0 <= 0.0;

    var skylight = 1.0;
    if (!is_sky && frame.dimension == 0 && frame.eye_in == 0u && opt_vl_fog()) {
        let bg_surf = bitcast<vec4<f32>>(textureLoad(scene_surface, view_texel, 0));
        // scene_surface layout: x=normal, y=smoothness, z=packed data ([1.0, 2.0)), w=depth
        if (bg_surf.w > 0.0 && bg_surf.z >= 1.0 && bg_surf.z < 2.0) {
            skylight = unpack_surface_data(bg_surf.z).light_levels.y;
        }
    }

    let world_start = frame.camera_position;
    var world_end: vec3<f32>;
    var view_dist: f32;
    if (is_sky) {
        let ray_dir = horizon_view_direction(uv);
        world_end = world_start + ray_dir * frame.render_distance;
        view_dist = frame.render_distance;
    } else {
        let view_pos = screen_to_view_pos_mat(frame.projection_inverse, uv, depth0, frame.jitter, true);
        let scene_pos = (frame.view_inverse * vec4<f32>(view_pos, 1.0)).xyz;
        world_end = scene_pos + frame.camera_position;
        view_dist = length(view_pos);
    }

    let blue_n = textureLoad(noise, fog_texel & vec2<i32>(511), 0).b;
    let dither = r1_seed(i32(frame.frame_index), blue_n);

    let light_col = frame_state_buf[FS_LIGHT_DIRECT].rgb;
    var ambient_col = frame_state_buf[FS_LIGHT_AMBIENT].rgb;
    if (frame.dimension == 0) {
        if (sh_skylight) {
            ambient_col = sky_sh_buf[9].rgb;
        } else {
            ambient_col = textureLoad(sky_map, vec2<i32>(191, 1), 0).rgb;
        }
    }

    if (!opt_vl_fog()) {
        // Volumetric fog disabled, but bloomy_fog is enabled: compute analytic bloomy fog weight
        // (1:1 with Photon c1_blend_layers.fsh:451-514) without running the volumetric raymarch.
        var bf_alpha = 1.0;
        let world_dir = normalize_safe3(world_end - world_start);
        if (frame.eye_in == 1u) {
            let LoV = dot(world_dir, frame.light_direction);
            let wf = water_fog_simple(
                light_col,
                ambient_col,
                water_base_absorption_coeff(),
                vec2<f32>(0.0, frame.eye_light_smooth.y),
                view_dist,
                LoV,
                15.0 * frame.eye_light_smooth.y,
                blocklight_i
            );
            bf_alpha = sqrt(clamp01(dot(wf.transmittance, vec3<f32>(1.0 / 3.0))));
        } else if (frame.dimension == -1) {
            bf_alpha = spherical_fog(view_dist, 0.0, 0.0025 * nether_fog_intensity) * 0.33 + 0.67;
        } else if (frame.dimension == 0) {
            let fog_params = unpack_fog_parameters(
                frame_state_buf[FS_FOG_RAYLEIGH],
                frame_state_buf[FS_FOG_MIE_SCAT],
                frame_state_buf[FS_FOG_MIE_EXT]
            );
            let diff = world_end - world_start;
            let raw_len = length(diff);
            let r_dir = select(vec3<f32>(0.0, 1.0, 0.0), diff * rcp(raw_len), raw_len > EPS);
            let r_len = select(raw_len, frame.render_distance, is_sky);
            let airmass = air_fog_analytic_airmass(world_start, r_dir, r_len, sea_level, overworld_fog_intensity);
            let od = fog_params.rayleigh_scattering_coeff * airmass.x
                + fog_params.mie_extinction_coeff * airmass.y;
            bf_alpha = clamp01(dot(exp(-od), LUMINANCE_REC2020));
        }
        textureStore(vl_scat, fog_texel, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(vl_trans, fog_texel, vec4<f32>(1.0, 1.0, 1.0, bf_alpha));
        return;
    }

    var res = FogResult(vec3<f32>(0.0), vec3<f32>(1.0));
    let fog_params = unpack_fog_parameters(
        frame_state_buf[FS_FOG_RAYLEIGH],
        frame_state_buf[FS_FOG_MIE_SCAT],
        frame_state_buf[FS_FOG_MIE_EXT]
    );
    if (frame.eye_in == 0u) {
        if (frame.dimension == 0) {
            res = raymarch_air_fog_vl(world_start, world_end, is_sky, skylight, dither, fog_params, light_col, ambient_col);
        } else if (frame.dimension == 1) {
            res = raymarch_end_fog_vl(world_start, world_end, is_sky, dither, light_col, ambient_col);
        }
    } else if (frame.eye_in == 1u) {
        res = raymarch_water_fog_vl(world_start, world_end, is_sky, dither, light_col, ambient_col);
    }

    // Colored blocklight volumetric fog (1:1 with Photon include/fog/lpv_fog.glsl)
    if (lpv_vl_on) {
        res.scattering += get_lpv_fog_scattering(world_start, world_end, dither, fog_params, ambient_col);
    }

    // Bloomy fog weight (1:1 with Photon c1_blend_layers.fsh:445-514)
    var bf_alpha = clamp01(dot(res.transmittance, LUMINANCE_REC2020));
    if (frame.eye_in == 1u) {
        bf_alpha = sqrt(bf_alpha);
    } else if (frame.dimension == -1) {
        bf_alpha = spherical_fog(view_dist, 0.0, 0.0025 * nether_fog_intensity) * 0.33 + 0.67;
    } else if (frame.dimension == 1) {
        bf_alpha = bf_alpha * 0.5 + 0.5;
    }

    textureStore(vl_scat, fog_texel, vec4<f32>(max0_3(res.scattering), 1.0));
    textureStore(vl_trans, fog_texel, vec4<f32>(clamp01_3(res.transmittance), bf_alpha));
}
