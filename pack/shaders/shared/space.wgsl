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

// Project camera-relative world position into previous frame's top-left UV + reversed depth
fn reproject_world_pos_mat(
    prev_view_proj: mat4x4<f32>,
    camera_motion: vec3<f32>,
    scene_pos: vec3<f32>,
    prev_jitter: vec2<f32>,
    apply_jitter: bool
) -> vec3<f32> {
    let prev_clip = prev_view_proj * vec4<f32>(scene_pos + camera_motion, 1.0);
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
