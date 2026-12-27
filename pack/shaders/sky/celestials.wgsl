// RPhoton sky celestials, aurora, rainbows, galaxy, sun, moon, LUT sampling,
// and unified Overworld/Nether/End sky rendering.
// Ported 1:1 from Photon Shaders: sky.glsl, stars.glsl, aurora.glsl, rainbow.glsl.

// --- Runtime-indexed lookup table (var<private> per Horizon API 0.2 Vulkan guideline) ---

var<private> RAINBOW_COLORS_LAB: array<vec3<f32>, 9> = array<vec3<f32>, 9>(
    vec3<f32>(0.0, 0.0, 0.0),
    vec3<f32>(1.9204079,  8.6156529,   3.0349932),
    vec3<f32>(5.1505955,  2.0166723,   7.7518017),
    vec3<f32>(8.3748964, -4.5569349,  12.4584607),
    vec3<f32>(6.4603751, -13.1979612,  9.4336169),
    vec3<f32>(2.5902925,  0.6233706,  -9.6384645),
    vec3<f32>(0.6521799,  4.5827589, -12.4708986),
    vec3<f32>(2.5725879, 13.1984118,  -9.4357577),
    vec3<f32>(0.0, 0.0, 0.0)
);

// --- Trilinear LUT sampler for unpacked scattering_buf (32x64x32) ---

fn sample_scattering_buf(uv: vec3<f32>) -> vec3<f32> {
    let dims = vec3<f32>(32.0, 64.0, 32.0);
    let pos = clamp(uv * dims - vec3<f32>(0.5), vec3<f32>(0.0), dims - vec3<f32>(1.0));
    let p0 = vec3<u32>(floor(pos));
    let p1 = min(p0 + vec3<u32>(1u), vec3<u32>(31u, 63u, 31u));
    let f = fract(pos);

    let c000 = scattering_buf[scattering_lut_index(p0.x, p0.y, p0.z)].rgb;
    let c100 = scattering_buf[scattering_lut_index(p1.x, p0.y, p0.z)].rgb;
    let c010 = scattering_buf[scattering_lut_index(p0.x, p1.y, p0.z)].rgb;
    let c110 = scattering_buf[scattering_lut_index(p1.x, p1.y, p0.z)].rgb;
    let c001 = scattering_buf[scattering_lut_index(p0.x, p0.y, p1.z)].rgb;
    let c101 = scattering_buf[scattering_lut_index(p1.x, p0.y, p1.z)].rgb;
    let c011 = scattering_buf[scattering_lut_index(p0.x, p1.y, p1.z)].rgb;
    let c111 = scattering_buf[scattering_lut_index(p1.x, p1.y, p1.z)].rgb;

    let c00 = mix(c000, c100, f.x);
    let c10 = mix(c010, c110, f.x);
    let c01 = mix(c001, c101, f.x);
    let c11 = mix(c011, c111, f.x);
    let c0 = mix(c00, c10, f.y);
    let c1 = mix(c01, c11, f.y);
    return mix(c0, c1, f.z);
}

// Combined sun + moon atmospheric scattering from scattering_buf (1:1 with atmosphere.glsl:318-496)
fn atmosphere_scattering_sun_moon(
    ray_dir: vec3<f32>,
    sun_color: vec3<f32>,
    sun_dir: vec3<f32>,
    moon_color: vec3<f32>,
    moon_dir: vec3<f32>,
    sat_boost_amount: f32,
    rain_strength: f32,
    moon_phase: u32
) -> vec3<f32> {
    var mu = ray_dir.y;
    let nu_sun = dot(ray_dir, sun_dir);
    let nu_moon = dot(ray_dir, moon_dir);
    let mu_sun = sun_dir.y;
    let mu_moon = moon_dir.y;

    if (!SKY_GROUND) {
        let horizon_mu = mix(
            -0.01,
            0.03,
            clamp01(smoothstep(-0.05, 0.1, mu_sun) + smoothstep(0.05, 0.1, mu_moon))
        );
        mu = max(mu, horizon_mu);
    }

    let uv_sun_base = atmosphere_scattering_uv(nu_sun, mu, mu_sun);
    let uv_moon_base = atmosphere_scattering_uv(nu_moon, mu, mu_moon);

    let uv_sc = vec3<f32>(uv_sun_base.x * 0.5, uv_sun_base.y, uv_sun_base.z);
    let uv_sm = vec3<f32>(uv_sun_base.x * 0.5 + 0.5, uv_sun_base.y, uv_sun_base.z);
    let uv_mc = vec3<f32>(uv_moon_base.x * 0.5, uv_moon_base.y, uv_moon_base.z);
    let uv_mm = vec3<f32>(uv_moon_base.x * 0.5 + 0.5, uv_moon_base.y, uv_moon_base.z);

    let sc = sample_scattering_buf(uv_sc);
    let sm = sample_scattering_buf(uv_sm);
    let mc = sample_scattering_buf(uv_mc);
    let mm = sample_scattering_buf(uv_mm);

    let mie_sun = atmosphere_mie_phase_sun(nu_sun, effective_sun_angular_radius());
    let mie_moon = atmosphere_mie_phase_moon(nu_moon, moon_phase, effective_moon_angular_radius());

    let atmo = (sc + sm * mie_sun) * sun_color + (mc + mm * mie_moon) * moon_color;
    return atmosphere_post_processing(atmo, sat_boost_amount, rain_strength, atmosphere_sat_boost);
}

// --- Aurora raymarch ---

fn aurora_shape(pos: vec3<f32>, alt_frac: f32, time_sec: f32) -> f32 {
    const WIND_0: vec2<f32> = 0.005 * vec2<f32>(0.7, 0.1);
    const WIND_1: vec2<f32> = 0.008 * vec2<f32>(-0.1, -0.7);
    const FREQ: f32 = 0.00003;

    let height_fade = cube(1.0 - alt_frac) * linear_step(0.0, 0.025, alt_frac);
    let w0 = textureSampleLevel(noise, noise_sampler, pos.xz * FREQ + WIND_0 * time_sec, 0.0).y;
    let w1 = textureSampleLevel(noise, noise_sampler, pos.xz * FREQ + WIND_1 * time_sec, 0.0).y;
    return linear_step(1.0, 2.0, w0 + w1) * height_fade;
}

fn draw_aurora(
    ray_dir: vec3<f32>,
    dither: f32,
    aurora_amount: f32,
    col_bot: vec3<f32>,
    col_top: vec3<f32>,
    time_sec: f32
) -> vec3<f32> {
    if (aurora_amount < 0.01 || ray_dir.y <= 0.001) {
        return vec3<f32>(0.0);
    }
    const STEP_COUNT: u32 = 64u;
    const RCP_STEPS: f32 = 1.0 / 64.0;
    const VOL_BOT: f32 = 1000.0;
    const VOL_TOP: f32 = 3000.0;
    const VOL_RAD: f32 = 20000.0;

    let rcp_dy = rcp(ray_dir.y);
    let d_start = VOL_BOT * rcp_dy;
    let d_cyl = VOL_RAD * rcp_length2(max(abs(ray_dir.xz), vec2<f32>(EPS)));
    let d_end = min(d_cyl, VOL_TOP * rcp_dy);
    if (d_start > d_end) {
        return vec3<f32>(0.0);
    }

    let step_len = max0(d_end - d_start) * RCP_STEPS;
    var ray_pos = ray_dir * (d_start + step_len * dither);
    let ray_step = ray_dir * step_len;
    var emission = vec3<f32>(0.0);

    for (var i = 0u; i < STEP_COUNT; i = i + 1u) {
        let alt_frac = linear_step(VOL_BOT, VOL_TOP, ray_pos.y);
        let shape = aurora_shape(ray_pos, alt_frac, time_sec);
        let col = mix(col_bot, col_top, clamp01(dampen(alt_frac)));
        let d = length(ray_pos.xz);
        let dist_fade = (1.0 - cube(d * rcp(VOL_RAD))) * (1.0 - exp2(-0.001 * d));
        emission += col * (shape * dist_fade * step_len);
        ray_pos += ray_step;
    }

    return (0.001 * aurora_brightness) * emission * aurora_amount;
}

// --- Rainbows ---

fn draw_single_rainbow(view_angle: f32, start_angle: f32, end_angle: f32) -> vec3<f32> {
    let progress = linear_step_unclamped(start_angle, end_angle, view_angle);
    if (clamp01(progress) != progress) {
        return vec3<f32>(0.0);
    }
    let scaled = max0(progress * 8.0 - 0.5);
    let m = modf(scaled);
    let idx0 = clamp(i32(m.whole), 0, 7);
    let idx1 = clamp(idx0 + 1, 0, 8);
    let c_lab = mix(RAINBOW_COLORS_LAB[idx0], RAINBOW_COLORS_LAB[idx1], m.fract);
    let c_rgb = max0_3(lab_to_xyz(c_lab) * XYZ_TO_REC2020);
    let intensity = progress - progress * dampen(progress);
    return c_rgb * intensity;
}

fn draw_rainbows(
    frag_color: vec3<f32>,
    dir_world: vec3<f32>,
    view_dist: f32,
    light_dir: vec3<f32>,
    light_col: vec3<f32>,
    rainbow_amount: f32
) -> vec3<f32> {
    if (!rainbows_on || rainbow_amount < EPS || view_dist <= 500.0 || dir_world.y <= 0.0) {
        return frag_color;
    }
    let angle = fast_acos(clamp01(-dot(dir_world, light_dir)));
    let r1_col = draw_single_rainbow(angle, (42.0 + 2.0) * DEGREE, (42.0 - 2.0) * DEGREE);
    let r2_col = draw_single_rainbow(angle, (47.0 - 1.5) * DEGREE, (47.0 + 1.5) * DEGREE);
    let trans = mix(vec3<f32>(1.0, 0.75, 0.5), vec3<f32>(1.0), dampen(max0(dir_world.y)));
    let rb_col = light_col * 0.1 * (3.0 * r1_col + 0.5 * r2_col) * sqr3(trans);
    let rb_fade = rainbow_amount * smoothstep(500.0, 600.0, view_dist) * smoothstep(0.0, 0.05, dir_world.y);
    return frag_color + rb_col * rb_fade;
}

// --- Stars & Galaxy ---

fn unstable_star_field(coord: vec2<f32>, star_threshold: f32, time_sec: f32) -> vec3<f32> {
    let n = hash4_v2(coord);
    var star = linear_step(star_threshold, 1.0, n.x);
    star = pow16(star) * stars_intensity;
    let temp = mix(4500.0, 8500.0, n.y);
    let col = blackbody(temp);
    star *= 1.0 - n.z * cos(time_sec * 2.0 + TAU * n.w);
    return star * col;
}

fn stable_star_field(coord_in: vec2<f32>, star_threshold: f32, time_sec: f32) -> vec3<f32> {
    let coord = abs(coord_in) + 33.3 * step(vec2<f32>(0.0), coord_in);
    let m = modf(coord);
    let i = m.whole;
    let f = cubic_smooth2(m.fract);
    return unstable_star_field(i + vec2<f32>(0.0, 0.0), star_threshold, time_sec) * (1.0 - f.x) * (1.0 - f.y)
         + unstable_star_field(i + vec2<f32>(1.0, 0.0), star_threshold, time_sec) * f.x * (1.0 - f.y)
         + unstable_star_field(i + vec2<f32>(0.0, 1.0), star_threshold, time_sec) * f.y * (1.0 - f.x)
         + unstable_star_field(i + vec2<f32>(1.0, 1.0), star_threshold, time_sec) * f.x * f.y;
}

fn draw_stars(ray_dir: vec3<f32>, galaxy_lum: f32, sun_dir_y: f32, time_sec: f32, is_overworld: bool) -> vec3<f32> {
    if (!stars_on) {
        return vec3<f32>(0.0);
    }
    var thresh = 1.0 - 0.008 * STARS_COVERAGE;
    if (is_overworld) {
        thresh = 1.0 - 0.05 * STARS_COVERAGE * smoothstep(-0.2, 0.05, -sun_dir_y) - 0.5 * cube(galaxy_lum);
    }
    if (thresh >= 1.0 - 1e-6) {
        return vec3<f32>(0.0);
    }
    let sgn_z = sign(ray_dir.z);
    let coord = (ray_dir.xy * rcp(abs(ray_dir.z) + length(ray_dir.xy)) + 41.21 * sgn_z) * 600.0;
    return stable_star_field(coord, thresh, time_sec);
}

fn sample_galaxy_tex(uv: vec2<f32>) -> vec3<f32> {
    // Use galaxy_bot_sampler (linear + repeat) for seamless u = 0/1 longitude wrapping
    // while clamping v strictly inside each hemisphere's texel centers to avoid pole bleeding.
    let u = fract(uv.x);
    let v = clamp01(uv.y);
    let h = f32(textureDimensions(galaxy_top, 0).y);
    let half_px = 0.5 / max(h, 1.0);
    if (v < 0.5) {
        let vt = clamp(v * 2.0, half_px, 1.0 - half_px);
        return textureSampleLevel(galaxy_top, galaxy_bot_sampler, vec2<f32>(u, vt), 0.0).rgb;
    }
    let vb = clamp((v - 0.5) * 2.0, half_px, 1.0 - half_px);
    return textureSampleLevel(galaxy_bot, galaxy_bot_sampler, vec2<f32>(u, vb), 0.0).rgb;
}

// Returns vec4(galaxy_rgb_working, galaxy_luminance)
fn draw_galaxy(ray_dir: vec3<f32>, sun_dir_y: f32) -> vec4<f32> {
    if (!galaxy_on) {
        return vec4<f32>(0.0);
    }
    let g_tint = vec3<f32>(0.75, 0.66, 1.0) * galaxy_intensity;
    let g_int = 0.05 + 1.0 * linear_step(-0.1, 0.25, -sun_dir_y);

    let lon = atan2(ray_dir.x, ray_dir.z);
    let lat = fast_acos(clamp(-ray_dir.y, -1.0, 1.0));
    var g = sample_galaxy_tex(vec2<f32>(lon * rcp(TAU) + 0.5, lat * RCP_PI));
    g = srgb_eotf_inv(g) * REC709_TO_REC2020;
    g *= g_int * g_tint;

    let lum = dot(g, LUMINANCE_REC709);
    g = max0_3(mix(vec3<f32>(lum), g, 2.0));
    return vec4<f32>(g, lum);
}

// Exact algebraic identity for Photon sky.glsl:137-145 + Horizon pack_uniforms.rs:798-805:
// R_x(90 deg) * R_z(zenith_of_sun) * R_x(sun_path_rotation) * ray_dir
fn get_celestial_dir(ray_dir: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let t = f32(sun_path_rotation) * DEGREE;
    let ct = cos(t);
    let st = sin(t);
    let v1 = vec3<f32>(
        ray_dir.x,
        ct * ray_dir.y - st * ray_dir.z,
        st * ray_dir.y + ct * ray_dir.z
    );
    let untilted_sun_xy = normalize_safe2(vec2<f32>(sun_dir.x, ct * sun_dir.y - st * sun_dir.z));
    let sin_z = untilted_sun_xy.x;
    let cos_z = untilted_sun_xy.y;
    let v2 = vec3<f32>(
        cos_z * v1.x - sin_z * v1.y,
        sin_z * v1.x + cos_z * v1.y,
        v1.z
    );
    return vec3<f32>(v2.x, -v2.z, v2.y);
}

// --- Sun & Moon disks (exact 1:1 with Photon sky.glsl) ---

fn draw_sun(ray_dir: vec3<f32>, sun_dir: vec3<f32>, sun_color: vec3<f32>) -> vec3<f32> {
    let sun_rad = effective_sun_angular_radius();
    let nu = dot(ray_dir, sun_dir);
    if (nu <= cos(sun_rad) - 1e-4) {
        return vec3<f32>(0.0);
    }
    let sun_lum = rcp(cone_angle_to_solid_angle(sun_rad));
    let alpha = vec3<f32>(0.429, 0.522, 0.614);
    let center_to_edge = max0(sun_rad - fast_acos(clamp(nu, -1.0, 1.0)));
    if (center_to_edge <= 0.0) {
        return vec3<f32>(0.0);
    }
    let limb = pow(vec3<f32>(max0(1.0 - sqr(1.0 - center_to_edge))), 0.5 * alpha);
    return sun_lum * sun_color * limb;
}

fn draw_moon(ray_dir: vec3<f32>, sun_dir: vec3<f32>, moon_dir: vec3<f32>, moon_phase: u32) -> vec4<f32> {
    let moon_rad = effective_moon_angular_radius();
    let MoV = dot(ray_dir, moon_dir);
    if (MoV < cos(moon_rad)) {
        return vec4<f32>(0.0);
    }

    let lit_color = vec3<f32>(0.75, 0.80, 1.00);
    let glow_color = vec3<f32>(0.70, 0.83, 1.00);
    let dist = clamp01(fast_acos(clamp(MoV, -1.0, 1.0)) / moon_rad);

    let tangent = select(
        normalize(cross(vec3<f32>(0.0, 1.0, 0.0), moon_dir)),
        vec3<f32>(1.0, 0.0, 0.0),
        abs(moon_dir.y) > 0.9999
    );
    let bitangent = normalize(cross(tangent, moon_dir));
    let tbn = mat3x3<f32>(tangent, bitangent, moon_dir);

    let offset = fract(((ray_dir - sun_dir) * tbn).xy + vec2<f32>(0.5));
    let n = textureSampleLevel(noise, noise_sampler, 2.0 * offset, 0.0).xyz;
    let moon_tex = pow1d5(n.x) * 0.75 + 0.6 * cube(n.y) - 0.1 * n.z;

    let moon_dist = intersect_sphere_ray(-moon_dir, ray_dir, moon_rad).x;
    let moon_normal = normalize(ray_dir * moon_dist - moon_dir);

    let light_angle = 0.125 * TAU * f32(moon_phase);
    let left_dir = normalize_safe3(cross(vec3<f32>(0.0, 1.0, 0.0), ray_dir));
    let l_dir = cos(light_angle) * (-ray_dir) + sin(light_angle) * left_dir;
    let moon_shadow = dampen(max0(dot(moon_normal, l_dir)));

    let edge_glow = pow8(dist);
    var col = max(
        moon_shadow * lit_color * (1.0 + 4.0 * edge_glow),
        0.5 * glow_color * (0.1 + 0.1 * edge_glow)
    ) * (0.2 + 0.8 * moon_tex);
    col = 10.0 * sqr3(col);
    return vec4<f32>(col, 1.0);
}

// End dimension black-hole/sun disk & flare (1:1 with Photon sky.glsl:306-341)
fn draw_end_sun(ray_dir: vec3<f32>, sun_dir: vec3<f32>, time_sec: f32) -> vec3<f32> {
    if (!end_sun_effect) {
        return vec3<f32>(0.0);
    }
    let sun_rad = effective_sun_angular_radius();
    let solid_angle = cone_angle_to_solid_angle(sun_rad);
    let end_sun_col = vec3<f32>(1.0, 0.5, 0.25);

    let nu = dot(ray_dir, sun_dir);
    let r = fast_acos(clamp(nu, -1.0, 1.0));
    let sun_disk = select(vec3<f32>(0.0), vec3<f32>(1.0), r < sun_rad);

    let tangent = select(
        normalize(cross(vec3<f32>(0.0, 1.0, 0.0), sun_dir)),
        vec3<f32>(1.0, 0.0, 0.0),
        abs(sun_dir.y) > 0.9999
    );
    let bitangent = normalize(cross(tangent, sun_dir));
    let rot = mat3x3<f32>(tangent, bitangent, sun_dir);

    let q = ((ray_dir - sun_dir) * rot).xy;
    let theta = fract(linear_step(-PI, PI, atan2(q.y, q.x)) + 0.015 * time_sec - 0.33 * r);
    var flare = textureSampleLevel(noise, noise_sampler, vec2<f32>(theta, r - 0.025 * time_sec), 0.0).x;
    flare = pow5(flare) * exp(-25.0 * (r - sun_rad));
    flare = select(flare, 0.0, r < sun_rad);

    return end_sun_col * rcp(solid_angle) * max0_3(sun_disk + vec3<f32>(0.1 * flare));
}

// --- Unified Dimension Sky Renderers (working linear Rec. 2020) ---

fn compute_overworld_sky_color() -> vec3<f32> {
    let sky_dir = normalize(vec3<f32>(0.0, 1.0, -0.8));
    let sun_col = frame_state_buf[FS_LIGHT_SUN].rgb;
    let moon_col = frame_state_buf[FS_LIGHT_MOON].rgb;
    let sat_boost = frame_state_buf[FS_TIME_MISC].w;
    let weather_col = frame_state_buf[FS_LIGHT_AMBIENT].rgb;

    var amb = atmosphere_scattering_sun_moon(
        sky_dir,
        sun_col,
        frame.sun_direction,
        moon_col,
        frame.moon_direction,
        sat_boost,
        frame.rain,
        frame.moon_phase
    );
    amb = TAU * amb * 1.13;
    amb = mix(amb, TAU * weather_col, frame.rain);

    let aurora_bot_amt = frame_state_buf[FS_LIGHT_AURORA];
    let aurora_top = frame_state_buf[FS_LIGHT_AURORA_TOP].rgb;
    let aurora_lighting = mix(aurora_bot_amt.rgb, aurora_top, 0.25) * aurora_bot_amt.w;
    amb += AURORA_CLOUD_LIGHTING * aurora_lighting;
    return max0_3(amb);
}

fn render_overworld_sky_composed(
    ray_dir: vec3<f32>,
    atmosphere: vec3<f32>,
    clouds_and_aurora: vec4<f32>,
    clouds_apparent_distance: f32,
    include_celestials: bool,
    apply_cave_and_purkinje: bool
) -> vec3<f32> {
    let sun_col = frame_state_buf[FS_LIGHT_SUN].rgb;
    let direct_col = frame_state_buf[FS_LIGHT_DIRECT].rgb;
    let rainbow_amount = frame_state_buf[FS_LIGHT_AMBIENT].w;
    let biome_cave = frame_state_buf[FS_BIOME_W1].z;

    let need_celestial_dir = galaxy_on || (include_celestials && stars_on && frame.sun_direction.y < 0.2);
    var sky = vec3<f32>(0.0);
    var gal = vec4<f32>(0.0);
    var celestial_dir = ray_dir;
    if (need_celestial_dir) {
        celestial_dir = get_celestial_dir(ray_dir, frame.sun_direction);
        gal = draw_galaxy(celestial_dir, frame.sun_direction.y);
        sky += gal.rgb;
    }

    if (include_celestials) {
        if (stars_on && (frame.sun_direction.y < 0.2 || gal.w > 0.0)) {
            sky += draw_stars(celestial_dir, gal.w, frame.sun_direction.y, frame.time, true);
        }
        sky += draw_sun(ray_dir, frame.sun_direction, sun_col);
        let moon = draw_moon(ray_dir, frame.sun_direction, frame.moon_direction, frame.moon_phase);
        if (moon.a > 0.0) {
            sky *= 1.0 - moon.a;
            sky += moon.rgb;
        }
    }

    if (max_of3(sky) > 0.0) {
        sky *= atmosphere_transmittance(ray_dir.y, PLANET_RADIUS) * (1.0 - frame.rain);
    }
    sky += atmosphere;

    // Clouds, aurora, crepuscular rays (pre-blended transmittance + scattering)
    sky *= clouds_and_aurora.a;
    sky += clouds_and_aurora.rgb;

    // Rainbow (faded where clouds block rain)
    let rb_dist = mix(
        clouds_apparent_distance,
        1e6,
        linear_step(1.0, 0.95, clouds_and_aurora.a)
    );
    sky = draw_rainbows(sky, ray_dir, rb_dist, frame.light_direction, direct_col, rainbow_amount);

    if (apply_cave_and_purkinje) {
        let underground_fade = biome_cave * smoothstep(-0.1, 0.1, 0.4 - ray_dir.y);
        sky = mix(sky, vec3<f32>(0.0), underground_fade);
    }

    return max0_3(sky);
}

fn render_overworld_sky(
    ray_dir: vec3<f32>,
    dither: f32,
    include_celestials: bool,
    apply_cave_and_purkinje: bool
) -> vec3<f32> {
    let time_misc = frame_state_buf[FS_TIME_MISC];
    let sun_col = frame_state_buf[FS_LIGHT_SUN].rgb;
    let moon_col = frame_state_buf[FS_LIGHT_MOON].rgb;
    let aurora_bot_amt = frame_state_buf[FS_LIGHT_AURORA];
    let aurora_top = frame_state_buf[FS_LIGHT_AURORA_TOP].rgb;

    let atmosphere = atmosphere_scattering_sun_moon(
        ray_dir,
        sun_col,
        frame.sun_direction,
        moon_col,
        frame.moon_direction,
        time_misc.w,
        frame.rain,
        frame.moon_phase
    );
    let aurora = draw_aurora(ray_dir, dither, aurora_bot_amt.w, aurora_bot_amt.rgb, aurora_top, frame.time);
    return render_overworld_sky_composed(
        ray_dir,
        atmosphere,
        vec4<f32>(aurora, 1.0),
        1e6,
        include_celestials,
        apply_cave_and_purkinje
    );
}

fn render_end_sky(ray_dir: vec3<f32>, include_celestials: bool) -> vec3<f32> {
    let ambient = frame_state_buf[FS_LIGHT_AMBIENT].rgb;
    let end_sun_col = vec3<f32>(1.0, 0.5, 0.25);

    let up_gradient = linear_step(0.0, 0.4, ray_dir.y) + linear_step(0.1, 0.8, -ray_dir.y);
    var sky = ambient * mix(0.1, 0.04, up_gradient);
    let mie_phase = cornette_shanks_phase(dot(ray_dir, frame.sun_direction), 0.6);
    sky += 0.1 * (ambient + 0.5 * end_sun_col) * mie_phase;

    if (include_celestials) {
        sky += draw_end_sun(ray_dir, frame.sun_direction, frame.time);
        let stars_fade = exp2(-0.1 * max0(1.0 - ray_dir.y) / max(ambient, vec3<f32>(EPS)))
            * linear_step(-0.2, 0.0, ray_dir.y);
        sky += draw_stars(ray_dir, 0.0, 0.0, frame.time, false).xzy * stars_fade;
    }

    // Horizon API 0.2 End flash (frame.end_flash & frame.end_flash_direction)
    let end_fl = frame.end_flash;
    if (end_fl > 0.001) {
        let fl_dir = normalize_safe3(frame.end_flash_direction);
        let has_dir = dot(fl_dir, fl_dir) > 0.5;
        let align = select(0.5, max0(dot(ray_dir, fl_dir)), has_dir);
        let glow = (0.25 + 1.75 * pow4(align)) * end_fl;
        sky += (ambient * 1.4 + vec3<f32>(0.55, 0.32, 0.85)) * glow;
    }

    return max0_3(sky);
}

fn render_nether_sky() -> vec3<f32> {
    return max0_3(frame_state_buf[FS_LIGHT_AMBIENT].rgb);
}
