// RPhoton space conversions, octahedral encoding, SH order-2, shadow bias,
// LUT unpacking, and frame_state_buf slot layout.
// Ported 1:1 from Photon Shaders: encoding.glsl, spherical_harmonics.glsl,
// space_conversion.glsl, distortion.glsl.

// --- frame_state_buf layout (vec4<f32> indices, 64 slots = 1024 bytes) ---
// Slot 0:  time_weights   = (time_sunrise, time_noon, time_sunset, time_midnight)
// Slot 1:  time_misc      = (world_age, day_factor, blue_hour, atmosphere_sat_boost_amount)
// Slot 2:  weather_state  = (temperature, humidity, wind, wetness)
// Slot 3:  biome_weights0 = (temperate, arid, snowy, taiga)
// Slot 4:  biome_weights1 = (jungle, swamp, cave, pale_garden)
// Slot 5:  biome_misc     = (may_rain, may_snow, desert_sandstorm, moon_phase_brightness)
// Slot 6:  biome_climate  = (biome_temperature, biome_humidity, lightning_flash, end_flash)
// Slot 7:  light_sun      = (sun_color.rgb in Rec.2020, sun_exposure)
// Slot 8:  light_moon     = (moon_color.rgb in Rec.2020, moon_exposure)
// Slot 9:  light_direct   = (direct_light_color.rgb in Rec.2020, sun_visibility)
// Slot 10: light_ambient  = (ambient_sky_color.rgb in Rec.2020, sky_brightness)
// Slot 11: light_aurora   = (aurora_color.rgb in Rec.2020, aurora_amount)
// Slot 12: weather_clouds = (cumulus_cov, congestus_cov, altocumulus_cov, cirrus_cov)
// Slot 13: weather_misc2  = (fog_density_scale, sun_dir_y, world_day_f, frame_valid)
const FS_TIME_WEIGHTS: u32 = 0u;
const FS_TIME_MISC: u32 = 1u;
const FS_WEATHER_STATE: u32 = 2u;
const FS_BIOME_W0: u32 = 3u;
const FS_BIOME_W1: u32 = 4u;
const FS_BIOME_MISC: u32 = 5u;
const FS_BIOME_CLIMATE: u32 = 6u;
const FS_LIGHT_SUN: u32 = 7u;
const FS_LIGHT_MOON: u32 = 8u;
const FS_LIGHT_DIRECT: u32 = 9u;
const FS_LIGHT_AMBIENT: u32 = 10u;
const FS_LIGHT_AURORA: u32 = 11u;
const FS_WEATHER_CLOUDS: u32 = 12u;
const FS_WEATHER_MISC2: u32 = 13u;
const FS_LIGHT_AURORA_TOP: u32 = 14u;
const FS_CLOUDS_0: u32 = 15u;
const FS_CLOUDS_1: u32 = 16u;
const FS_CLOUDS_2: u32 = 17u;
const FS_CLOUDS_3: u32 = 18u;
const FS_CLOUDS_4: u32 = 19u;
const FS_TIME_FLAGS: u32 = 20u; // (daylight_cycle_on, world_age_jumped, 0, 0)
const FS_PREV_VIEW_0: u32 = 21u; // Previous frame's frame.view[0].xyz
const FS_PREV_VIEW_1: u32 = 22u; // Previous frame's frame.view[1].xyz
const FS_PREV_VIEW_2: u32 = 23u; // Previous frame's frame.view[2].xyz
const FS_CUR_VIEW_0: u32 = 24u;  // Current frame's frame.view[0].xyz
const FS_CUR_VIEW_1: u32 = 25u;  // Current frame's frame.view[1].xyz
const FS_CUR_VIEW_2: u32 = 26u;  // Current frame's frame.view[2].xyz
const FS_FOG_RAYLEIGH: u32 = 27u; // OverworldFogParameters.rayleigh_scattering_coeff
const FS_FOG_MIE_SCAT: u32 = 28u; // OverworldFogParameters.mie_scattering_coeff
const FS_FOG_MIE_EXT: u32 = 29u;  // OverworldFogParameters.mie_extinction_coeff
const FS_EXPOSURE: u32 = 30u;     // (exposure, valid_flag, median_lum, center_depth_smooth)

// --- Octahedral unit vector encoding (exact match to Photon encoding.glsl) ---

fn encode_unit_vector(v: vec3<f32>) -> vec2<f32> {
    var p = v.xy * (1.0 / (abs(v.x) + abs(v.y) + abs(v.z)));
    if (v.z <= 0.0) {
        p = (vec2<f32>(1.0) - abs(p.yx)) * sign_non_zero2(p);
    }
    return 0.5 * p + vec2<f32>(0.5);
}

fn decode_unit_vector(e_in: vec2<f32>) -> vec3<f32> {
    let e = 2.0 * e_in - vec2<f32>(1.0);
    var v = vec3<f32>(e.xy, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let xy = (vec2<f32>(1.0) - abs(v.yx)) * sign_non_zero2(v.xy);
        v = vec3<f32>(xy, v.z);
    }
    return normalize(v);
}

// --- Spherical Harmonics Order 1 & 2 (exact match to Photon spherical_harmonics.glsl) ---

struct Sh3 {
    f1: mat3x3<f32>,
    f2: mat3x3<f32>,
    f3: mat3x3<f32>,
};

fn sh_coeff_order_1(direction: vec3<f32>) -> vec4<f32> {
    return vec4<f32>(
        0.2820947918,
        0.4886025119 * direction.x,
        0.4886025119 * direction.z,
        0.4886025119 * direction.y
    );
}

fn sh_coeff_order_2(direction: vec3<f32>) -> mat3x3<f32> {
    let x = direction.x;
    let y = direction.y;
    let z = direction.z;
    return mat3x3<f32>(
        0.2820947918,
        0.4886025119 * x,
        0.4886025119 * z,
        0.4886025119 * y,
        1.0925484310 * x * y,
        1.0925484310 * y * z,
        0.3153915653 * (3.0 * z * z - 1.0),
        0.7725484040 * x * z,
        0.3862742020 * (x * x - y * y)
    );
}

fn sh_evaluate_order_2(f: Sh3, direction: vec3<f32>) -> vec3<f32> {
    let coeff = sh_coeff_order_2(direction);
    return coeff[0].x * f.f1[0] + coeff[0].y * f.f1[1] + coeff[0].z * f.f1[2]
         + coeff[1].x * f.f2[0] + coeff[1].y * f.f2[1] + coeff[1].z * f.f2[2]
         + coeff[2].x * f.f3[0] + coeff[2].y * f.f3[1] + coeff[2].z * f.f3[2];
}

fn sh_evaluate_convolved(f: Sh3, kernel: vec3<f32>, direction: vec3<f32>) -> vec3<f32> {
    let k = sqrt(vec3<f32>(4.0 * PI) / vec3<f32>(1.0, 3.0, 5.0));
    let mul = k * kernel;
    let coeff = sh_coeff_order_2(direction);
    return coeff[0].x * f.f1[0] * mul.x + coeff[0].y * f.f1[1] * mul.y
         + coeff[0].z * f.f1[2] * mul.y + coeff[1].x * f.f2[0] * mul.y
         + coeff[1].y * f.f2[1] * mul.z + coeff[1].z * f.f2[2] * mul.z
         + coeff[2].x * f.f3[0] * mul.z + coeff[2].y * f.f3[1] * mul.z
         + coeff[2].z * f.f3[2] * mul.z;
}

fn sh_evaluate_irradiance(sh: Sh3, bent_normal: vec3<f32>, visibility: f32) -> vec3<f32> {
    let aperture_sin_sq = clamp01(visibility);
    let aperture_cos_sq = 1.0 - aperture_sin_sq;
    let kx = (sqrt(1.0 * PI) / 2.0) * aperture_sin_sq;
    let ky = (sqrt(3.0 * PI) / 3.0) * (1.0 - aperture_cos_sq * sqrt(aperture_cos_sq));
    let kz = (sqrt(5.0 * PI) / 16.0) * aperture_sin_sq * (2.0 + 6.0 * aperture_cos_sq);
    return sh_evaluate_convolved(sh, vec3<f32>(kx, ky, kz), bent_normal);
}

// --- Shadow bias (exact match to Photon distortion.glsl / Complementary Reimagined) ---

fn get_shadow_bias(scene_pos: vec3<f32>, normal: vec3<f32>, NoL: f32) -> vec3<f32> {
    return 0.25 * normal * clamp01(0.12 + 0.01 * length(scene_pos)) * (2.0 - clamp01(NoL));
}

// --- Reversed-Z space reconstruction helpers ---

// Reconstruct view-space position from top-left UV (0..1), reversed depth (1 near, 0 far),
// inverse projection matrix, and optional TAA clip-space jitter (subtracted when unjitter=true).
fn screen_to_view_pos_mat(
    proj_inv: mat4x4<f32>,
    uv: vec2<f32>,
    depth: f32,
    jitter: vec2<f32>,
    unjitter: bool
) -> vec3<f32> {
    var ndc_xy = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    if (unjitter) {
        ndc_xy -= jitter;
    }
    let clip = vec4<f32>(ndc_xy, depth, 1.0);
    let view_h = proj_inv * clip;
    return view_h.xyz / view_h.w;
}

// Project view-space position to top-left UV (0..1) + reversed-Z depth (1 near, 0 far)
fn view_to_screen_pos_mat(
    proj: mat4x4<f32>,
    view_pos: vec3<f32>,
    jitter: vec2<f32>,
    apply_jitter: bool
) -> vec3<f32> {
    let clip = proj * vec4<f32>(view_pos, 1.0);
    var ndc = clip.xyz / clip.w;
    if (apply_jitter) {
        ndc = vec3<f32>(ndc.xy + jitter, ndc.z);
    }
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    return vec3<f32>(uv, ndc.z);
}

// Convert reversed-Z depth (1 near, 0 far) to positive view-space linear distance (-view_pos.z)
fn linearize_depth_proj(proj_inv: mat4x4<f32>, depth: f32) -> f32 {
    if (depth <= 0.0) {
        return 1e6;
    }
    let z_h = proj_inv[2].z * depth + proj_inv[3].z;
    let w_h = proj_inv[2].w * depth + proj_inv[3].w;
    return max0(-z_h / max(abs(w_h), EPS));
}

// Float-safe 23-bit surface metadata packing for set_surface(normal, smoothness, data).
// Uses IEEE-754 normal exponent 0x7f ([1.0, 2.0)) so all 23 payload bits survive bitcast untouched.
// Layout:
//   bits  0..3  (4b): skylight   (0..15)
//   bits  4..7  (4b): blocklight (0..15)
//   bits  8..11 (4b): ssr_weight (0..15)
//   bit  12     (1b): is_metal   (0/1)
//   bits 13..22 (10b): dielectric f0.x (0..1023) OR metal sqrt(f0) RGB (3-4-3 bits)
struct SurfaceMeta {
    light_levels: vec2<f32>,
    ssr_multiplier: f32,
    is_metal: bool,
    f0: vec3<f32>,
};

fn pack_surface_data(
    light_levels: vec2<f32>,
    ssr_multiplier: f32,
    is_metal: bool,
    f0: vec3<f32>
) -> f32 {
    let sky_q = clamp(u32(round(clamp01(light_levels.y) * 15.0)), 0u, 15u);
    let blk_q = clamp(u32(round(clamp01(light_levels.x) * 15.0)), 0u, 15u);
    let ssr_q = clamp(u32(round(clamp01(ssr_multiplier) * 15.0)), 0u, 15u);
    let met_b = select(0u, 1u, is_metal);
    var f0_q: u32 = 0u;
    if (is_metal) {
        let s = sqrt(clamp01_3(f0));
        let rq = clamp(u32(round(s.r * 7.0)), 0u, 7u);
        let gq = clamp(u32(round(s.g * 15.0)), 0u, 15u);
        let bq = clamp(u32(round(s.b * 7.0)), 0u, 7u);
        f0_q = rq | (gq << 3u) | (bq << 7u);
    } else {
        f0_q = clamp(u32(round(clamp01(f0.x) * 1023.0)), 0u, 1023u);
    }
    let payload = sky_q | (blk_q << 4u) | (ssr_q << 8u) | (met_b << 12u) | (f0_q << 13u);
    return bitcast<f32>(0x3f800000u | (payload & 0x007fffffu));
}

fn unpack_surface_data(data: f32) -> SurfaceMeta {
    let bits = bitcast<u32>(data);
    let payload = bits & 0x007fffffu;
    let sky_l = f32(payload & 15u) / 15.0;
    let blk_l = f32((payload >> 4u) & 15u) / 15.0;
    let ssr_w = f32((payload >> 8u) & 15u) / 15.0;
    let is_met = ((payload >> 12u) & 1u) != 0u;
    let f0_q = (payload >> 13u) & 1023u;
    var f0_v = vec3<f32>(0.02);
    if (is_met) {
        let sr = f32(f0_q & 7u) / 7.0;
        let sg = f32((f0_q >> 3u) & 15u) / 15.0;
        let sb = f32((f0_q >> 7u) & 7u) / 7.0;
        f0_v = vec3<f32>(sr * sr, sg * sg, sb * sb);
    } else {
        f0_v = vec3<f32>(f32(f0_q) / 1023.0);
    }
    return SurfaceMeta(vec2<f32>(blk_l, sky_l), ssr_w, is_met, f0_v);
}

// 32-bit packing for ao_meta (r32uint) without adding an extra [[resource]] (16/16 limit):
//   bits  0..15 (16b): f16 linear depth (0..65504 blocks; 0.0 == exact 0u for sky)
//   bits 16..20 ( 5b): pixel_age in 0.5-frame steps (0.0..15.5 frames, matches RT GI & GTAO)
//   bits 21..25 ( 5b): ssrt_vis (0.0..1.0 in 1/31 steps)
//   bits 26..31 ( 6b): ssrt_sss_depth (0u = sss_blocked (-1.0); 1u..63u = 0.0..4.0 blocks)
fn pack_ao_meta_full(lin_z: f32, pixel_age: f32, ssrt_vis: f32, ssrt_sss_depth: f32) -> u32 {
    let z_f16 = pack2x16float(vec2<f32>(clamp(lin_z, 0.0, 65504.0), 0.0)) & 0xffffu;
    let age_q = clamp(u32(round(clamp(pixel_age, 0.0, 15.5) * 2.0)), 0u, 31u);
    let vis_q = clamp(u32(round(clamp01(ssrt_vis) * 31.0)), 0u, 31u);
    var sss_q = 0u;
    if (ssrt_sss_depth >= 0.0) {
        sss_q = 1u + clamp(u32(round(clamp(ssrt_sss_depth, 0.0, 4.0) * (62.0 / 4.0))), 0u, 62u);
    }
    return z_f16 | (age_q << 16u) | (vis_q << 21u) | (sss_q << 26u);
}

fn pack_ao_meta(lin_z: f32, pixel_age: f32) -> u32 {
    return pack_ao_meta_full(lin_z, pixel_age, 1.0, 0.0);
}

// Returns vec4(lin_z, pixel_age, ssrt_vis, ssrt_sss_depth) where ssrt_sss_depth < 0.0 means blocked.
fn unpack_ao_meta_full(packed: u32) -> vec4<f32> {
    let lin_z = unpack2x16float(packed & 0xffffu).x;
    let age = f32((packed >> 16u) & 31u) * 0.5;
    let vis = f32((packed >> 21u) & 31u) * (1.0 / 31.0);
    let sss_q = (packed >> 26u) & 63u;
    let sss_d = select(f32(sss_q - 1u) * (4.0 / 62.0), -1.0, sss_q == 0u);
    return vec4<f32>(lin_z, age, vis, sss_d);
}

fn unpack_ao_meta(packed: u32) -> vec2<f32> {
    return unpack_ao_meta_full(packed).xy;
}

// Reversed-Z SSRT depth-buffer hit test (1:1 with Photon ssrt.glsl:83-84:
//   abs(z_tolerance - (z_ray - z_sample)) < z_tolerance <=> 0 < z_ray - z_sample < 2*z_tolerance).
// In Horizon reversed-Z, sample_depth == 0.0 is sky and sample_depth > ray_depth means surface is closer.
fn ssrt_depth_hit(
    sample_depth: f32,
    ray_depth: f32,
    z_ray: f32,
    z_sample: f32,
    z_tolerance: f32
) -> bool {
    let dz = z_ray - z_sample;
    return sample_depth > 0.0
        && sample_depth > ray_depth
        && dz > 0.0
        && dz < 2.0 * z_tolerance;
}

// Reversed-Z linear view-space depth (positive blocks into scene)
fn screen_depth_to_linear_z(proj_inv: mat4x4<f32>, depth: f32) -> f32 {
    let zw = depth * proj_inv[2].zw + proj_inv[3].zw;
    return -zw.x / zw.y;
}

// Project camera-relative world position into previous frame's top-left UV + reversed depth
fn reproject_world_pos_mat(
    prev_view_proj: mat4x4<f32>,
    camera_motion: vec3<f32>,
    scene_pos: vec3<f32>,
    prev_jitter: vec2<f32>,
    apply_jitter: bool
) -> vec3<f32> {
    let prev_clip = prev_view_proj * vec4<f32>(scene_pos + camera_motion, 1.0);
    if (prev_clip.w <= 1e-5) {
        return vec3<f32>(-2.0, -2.0, -1.0);
    }
    var ndc = prev_clip.xyz / prev_clip.w;
    if (apply_jitter) {
        ndc = vec3<f32>(ndc.xy + prev_jitter, ndc.z);
    }
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    return vec3<f32>(uv, ndc.z);
}

fn get_tbn_matrix(normal: vec3<f32>) -> mat3x3<f32> {
    let tangent = select(
        normalize(cross(vec3<f32>(0.0, 1.0, 0.0), normal)),
        vec3<f32>(1.0, 0.0, 0.0),
        abs(normal.y) > 0.9999
    );
    let bitangent = normalize(cross(tangent, normal));
    return mat3x3<f32>(tangent, bitangent, normal);
}

// Bit-exact IEEE-754 binary16 -> binary32 decode using pure u32 bitops + bitcast<f32>
// (no SHADER_FLOAT16_IN_FLOAT32 capability required; 0 ULP exact for all 65536 half values).
fn f16_bits_to_f32(h: u32) -> f32 {
    let sign = (h & 0x8000u) << 16u;
    let exp_bits = (h >> 10u) & 0x1fu;
    let mant = h & 0x03ffu;
    if (exp_bits == 0u) {
        if (mant == 0u) {
            return bitcast<f32>(sign);
        }
        let val = f32(mant) * 5.960464477539063e-8; // 2^-24
        return select(val, -val, sign != 0u);
    }
    if (exp_bits == 31u) {
        return bitcast<f32>(sign | 0x7f800000u | (mant << 13u));
    }
    return bitcast<f32>(sign | ((exp_bits + 112u) << 23u) | (mant << 13u));
}

// --- Bit-exact IEEE-754 float16 unpacking for pack/textures/scattering_f16.png ---
// Even RGBA8 texel: (R_lo, R_hi, G_lo, G_hi)
// Odd  RGBA8 texel: (B_lo, B_hi, 0,    255)
fn unpack_scattering_f16_pair(even_rgba: vec4<f32>, odd_rgba: vec4<f32>) -> vec3<f32> {
    let e = vec4<u32>(round(even_rgba * 255.0));
    let o = vec4<u32>(round(odd_rgba * 255.0));
    let r_bits = e.x | (e.y << 8u);
    let g_bits = e.z | (e.w << 8u);
    let b_bits = o.x | (o.y << 8u);
    return vec3<f32>(
        f16_bits_to_f32(r_bits),
        f16_bits_to_f32(g_bits),
        f16_bits_to_f32(b_bits)
    );
}

// Linear index into scattering_buf (32 x 64 x 32)
fn scattering_lut_index(x: u32, y: u32, z: u32) -> u32 {
    return x + y * 32u + z * 2048u;
}

// --- Exact shadowModelView / shadowModelViewInverse orthonormal rotation basis ---
// Matches Horizon pack_uniforms.rs: R = R_x(90 deg) * R_z(-angle) * R_x(sun_path_rotation)
// where R * light_dir == (0, 0, +1). Zero branch cuts across all 24,000 ticks.

fn shadow_view_rotate(v: vec3<f32>, light_dir: vec3<f32>, sun_path_rot_deg: f32) -> vec3<f32> {
    let t = sun_path_rot_deg * DEGREE;
    let ct = cos(t);
    let st = sin(t);
    let lu = vec2<f32>(light_dir.x, ct * light_dir.y - st * light_dir.z);
    let l_norm = normalize_safe2(lu);
    let ca = l_norm.y;
    let sa = -l_norm.x;

    let p1 = vec3<f32>(v.x, ct * v.y - st * v.z, st * v.y + ct * v.z);
    let p2 = vec3<f32>(p1.x * ca + p1.y * sa, -p1.x * sa + p1.y * ca, p1.z);
    return vec3<f32>(p2.x, -p2.z, p2.y);
}

fn shadow_view_rotate_inv(s: vec3<f32>, light_dir: vec3<f32>, sun_path_rot_deg: f32) -> vec3<f32> {
    let t = sun_path_rot_deg * DEGREE;
    let ct = cos(t);
    let st = sin(t);
    let lu = vec2<f32>(light_dir.x, ct * light_dir.y - st * light_dir.z);
    let l_norm = normalize_safe2(lu);
    let ca = l_norm.y;
    let sa = -l_norm.x;

    let q1 = vec3<f32>(s.x, s.z, -s.y);
    let q2 = vec3<f32>(q1.x * ca - q1.y * sa, q1.x * sa + q1.y * ca, q1.z);
    return vec3<f32>(q2.x, ct * q2.y + st * q2.z, -st * q2.y + ct * q2.z);
}

// --- Bicubic & Fast Catmull-Rom Filters (exact match to Photon bicubic.glsl) ---

fn bicubic_weights(v: f32) -> vec4<f32> {
    let n = vec4<f32>(1.0, 2.0, 3.0, 4.0) - vec4<f32>(v);
    let s = n * n * n;
    let x = s.x;
    let y = s.y - 4.0 * s.x;
    let z = s.z - 4.0 * s.y + 6.0 * s.x;
    let w = 6.0 - x - y - z;
    return vec4<f32>(x, y, z, w) * (1.0 / 6.0);
}

fn bicubic_filter_tex(tex: texture_2d<f32>, samp: sampler, coord_in: vec2<f32>) -> vec4<f32> {
    let res = vec2<f32>(textureDimensions(tex, 0));
    let px = vec2<f32>(1.0) / res;
    var coord = coord_in * res - vec2<f32>(0.5);
    let fxy = fract(coord);
    coord -= fxy;

    let xw = bicubic_weights(fxy.x);
    let yw = bicubic_weights(fxy.y);

    let c = coord.xxyy + vec4<f32>(-0.5, 1.5, -0.5, 1.5);
    let s = vec4<f32>(xw.xz + xw.yw, yw.xz + yw.yw);
    let offset = (c + vec4<f32>(xw.yw, yw.yw) / s) * px.xxyy;

    let s0 = textureSampleLevel(tex, samp, offset.xz, 0.0);
    let s1 = textureSampleLevel(tex, samp, offset.yz, 0.0);
    let s2 = textureSampleLevel(tex, samp, offset.xw, 0.0);
    let s3 = textureSampleLevel(tex, samp, offset.yw, 0.0);

    let sx = s.x / (s.x + s.y);
    let sy = s.z / (s.z + s.w);
    return mix(mix(s3, s2, sx), mix(s1, s0, sx), sy);
}

fn catmull_rom_filter_fast_tex(
    tex: texture_2d<f32>,
    samp: sampler,
    coord: vec2<f32>,
    sharpness: f32
) -> vec4<f32> {
    let res = vec2<f32>(textureDimensions(tex, 0));
    let px = vec2<f32>(1.0) / res;

    let position = res * coord;
    let center_position = floor(position - vec2<f32>(0.5)) + vec2<f32>(0.5);
    let f = position - center_position;
    let f2 = f * f;
    let f3 = f * f2;

    let w0 = -sharpness * f3 + 2.0 * sharpness * f2 - sharpness * f;
    let w1 = (2.0 - sharpness) * f3 - (3.0 - sharpness) * f2 + vec2<f32>(1.0);
    let w2 = -(2.0 - sharpness) * f3 + (3.0 - 2.0 * sharpness) * f2 + sharpness * f;
    let w3 = sharpness * f3 - sharpness * f2;

    let w12 = w1 + w2;
    let tc12 = px * (center_position + w2 / w12);
    let tc0 = px * (center_position - vec2<f32>(1.0));
    let tc3 = px * (center_position + vec2<f32>(2.0));

    let l0 = w12.x * w0.y;
    let l1 = w0.x * w12.y;
    let l2 = w12.x * w12.y;
    let l3 = w3.x * w12.y;
    let l4 = w12.x * w3.y;

    let c0 = textureSampleLevel(tex, samp, vec2<f32>(tc12.x, tc0.y), 0.0);
    let c1 = textureSampleLevel(tex, samp, vec2<f32>(tc0.x, tc12.y), 0.0);
    let c2 = textureSampleLevel(tex, samp, vec2<f32>(tc12.x, tc12.y), 0.0);
    let c3 = textureSampleLevel(tex, samp, vec2<f32>(tc3.x, tc12.y), 0.0);
    let c4 = textureSampleLevel(tex, samp, vec2<f32>(tc12.x, tc3.y), 0.0);

    let color = c0 * l0 + c1 * l1 + c2 * l2 + c3 * l3 + c4 * l4;
    return color / (l0 + l1 + l2 + l3 + l4);
}

// --- 4x4 checkerboard pattern for temporal cloud upscaling (var<private> for Vulkan perf) ---

var<private> CHECKERBOARD_4X4: array<vec2<i32>, 16> = array<vec2<i32>, 16>(
    vec2<i32>(0, 0), vec2<i32>(2, 0), vec2<i32>(0, 2), vec2<i32>(2, 2),
    vec2<i32>(1, 1), vec2<i32>(3, 1), vec2<i32>(1, 3), vec2<i32>(3, 3),
    vec2<i32>(1, 0), vec2<i32>(3, 0), vec2<i32>(1, 2), vec2<i32>(3, 2),
    vec2<i32>(0, 1), vec2<i32>(2, 1), vec2<i32>(0, 3), vec2<i32>(2, 3),
);

fn clouds_checkerboard_offset_4x4(idx: u32) -> vec2<i32> {
    return CHECKERBOARD_4X4[idx & 15u];
}

// --- Pure shadow helper functions (shared by shadows.wgsl and GPU parity probes) ---

fn get_shadow_distance_fade(
    scene_pos: vec3<f32>,
    shadow_screen_pos: vec3<f32>,
    shadow_dist: f32,
    far_dist: f32
) -> f32 {
    let eff_dist = max(min(shadow_dist, far_dist), 1.0);
    let edge = max(
        max_of2(abs(shadow_screen_pos.xy * 2.0 - vec2<f32>(1.0))),
        length_squared3(scene_pos) * rcp(sqr(eff_dist))
    );
    return linear_step(0.1, 1.0, pow32(clamp01(edge)));
}

fn get_lightmap_shadows(skylight: f32) -> f32 {
    return smoothstep(13.5 / 15.0, 14.5 / 15.0, skylight);
}

fn get_lightmap_light_leak_prevention(skylight: f32) -> f32 {
    return smoothstep(0.0 / 15.0, 2.0 / 15.0, skylight);
}
