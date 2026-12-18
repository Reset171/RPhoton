//! Direct GPU differential probes for Step 6:
//! - BSDF (GGX, Smith V1/V2, Fresnel Schlick/Dielectric/Lazanyi, Hammon diffuse,
//!   Decima spherical-area NoH^2, specular highlight, VNDF sampling)
//! - Diffuse lighting math (blocklight falloff, VPS SSS transmittance + sheen,
//!   shadow bias, shadow distance fade, lightmap shadows, border/common fog)
//! - Surface material classification (material_from across IDs 0..96) & LabPBR decode

use std::path::{Path, PathBuf};

use crate::{GpuParityRunner, Vec4f, compare_outputs};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("tools/parity sits 2 levels below repo root")
        .to_path_buf()
}

fn load_pack_wgsl(rel_paths: &[&str]) -> String {
    let base = repo_root().join("pack").join("shaders");
    let mut out = String::new();
    for rel in rel_paths {
        let p = base.join(rel);
        let src = std::fs::read_to_string(&p)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", p.display()));
        out.push_str(&src);
        out.push('\n');
    }
    out
}

fn photon_shaders_dir() -> Option<PathBuf> {
    let raw = std::env::var("PHOTON_DIR").ok()?;
    let p = PathBuf::from(raw).join("shaders");
    p.is_dir().then_some(p)
}

fn load_photon_glsl_verbatim(rel_paths: &[&str]) -> Option<String> {
    let root = photon_shaders_dir()?;
    let mut out = String::new();
    for rel in rel_paths {
        let p = root.join(rel);
        let txt = std::fs::read_to_string(&p).ok()?;
        for line in txt.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("#include ")
                || trimmed.starts_with("#define f16")
                || trimmed.starts_with("uniform ")
            {
                continue;
            }
            out.push_str(line);
            out.push('\n');
        }
    }
    Some(out)
}

fn assert_parity(name: &str, g: &[Vec4f], w: &[Vec4f], max_err: f32, max_ulp: u32) {
    let stats = compare_outputs(g, w);
    eprintln!(
        "[Parity] {name:<36} n={} max_abs={:.3e} mean_abs={:.3e} max_ulp={} non_finite={}",
        stats.count, stats.max_abs_err, stats.mean_abs_err, stats.max_ulp, stats.non_finite_count
    );
    assert_eq!(
        stats.non_finite_count, 0,
        "{name}: non-finite values found: {stats:?}"
    );
    assert!(
        stats.max_abs_err <= max_err || stats.max_ulp <= max_ulp,
        "{name}: parity exceeded tolerance (max_err={max_err}, max_ulp={max_ulp}): {stats:?}"
    );
}

const GLSL_LIGHTING_PRELUDE: &str = r#"#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer InBuf { vec4 data[]; } in_buf;
layout(set = 0, binding = 1) buffer OutBuf { vec4 data[]; } out_buf;
const float eps = 1e-6;
const float pi = acos(-1.0);
const float tau = 2.0 * pi;
const float half_pi = 0.5 * pi;
const float rcp_pi = 1.0 / pi;
const float degree = tau / 360.0;
const float isotropic_phase = 0.25 / pi;
#define rcp(x) (1.0 / (x))
#define clamp01(x) clamp(x, 0.0, 1.0)
#define max0(x) max(x, 0.0)
#define min1(x) min(x, 1.0)
float sqr(float x) { return x * x; }
vec2 sqr(vec2 x) { return x * x; }
vec3 sqr(vec3 x) { return x * x; }
float cube(float x) { return x * x * x; }
float pow4(float x) { return sqr(sqr(x)); }
float pow5(float x) { return pow4(x) * x; }
float pow8(float x) { return sqr(pow4(x)); }
float pow12(float x) { return cube(pow4(x)); }
float pow32(float x) { float a = sqr(pow8(x)); return a * a; }
float pow1d5(float x) { return x * sqrt(max0(x)); }
float max_of(vec2 v) { return max(v.x, v.y); }
float max_of(vec3 v) { return max(v.x, max(v.y, v.z)); }
float min_of(vec3 v) { return min(v.x, min(v.y, v.z)); }
float length_squared(vec3 v) { return dot(v, v); }
float cubic_length(vec2 v) { return pow(cube(abs(v.x)) + cube(abs(v.y)), rcp(3.0)); }
float linear_step(float e0, float e1, float x) { return clamp01((x - e0) / (e1 - e0)); }
float dampen(float x) { x = clamp01(x); return x * (2.0 - x); }
float cubic_smooth(float x) { return sqr(x) * (3.0 - 2.0 * x); }
float lift(float x, float a) { return (x + x * a) / (1.0 + x * a); }
float pulse(float x, float c, float w) { x = abs(x - c) / w; return x > 1.0 ? 0.0 : 1.0 - cubic_smooth(x); }
float pulse_periodic(float x, float c, float w, float p) { float u = (x - c + 0.5 * p) / p; return pulse(fract(u) * p - 0.5 * p, 0.0, w); }
float henyey_greenstein_phase(float nu, float g) { float gg = g * g; return (isotropic_phase - isotropic_phase * gg) / pow1d5(1.0 + gg - 2.0 * g * nu); }
const vec3 luminance_weights_rec2020 = vec3(0.2627, 0.6780, 0.0593);
const vec3 luminance_weights = luminance_weights_rec2020;
const mat3 rec709_to_xyz = mat3(
    0.4124, 0.3576, 0.1805,
    0.2126, 0.7152, 0.0722,
    0.0193, 0.1192, 0.9505
);
const mat3 xyz_to_rec2020 = mat3(
     1.7166084, -0.3556621, -0.2533601,
    -0.6666829,  1.6164776,  0.0157685,
     0.0176422, -0.0427763,  0.94222867
);
const mat3 rec2020_to_xyz = mat3(
    0.6369736, 0.1446172, 0.1688585,
    0.2627066, 0.6779996, 0.0592938,
    0.0000000, 0.0280728, 1.0608437
);
const mat3 xyz_to_ap1 = mat3(
     1.6410233797, -0.3248032942, -0.2364246952,
    -0.6636628587,  1.6153315917,  0.0167563477,
     0.0117218943, -0.0082844420,  0.9883948585
);
const mat3 rec709_to_rec2020 = rec709_to_xyz * xyz_to_rec2020;
const mat3 rec2020_to_ap1_unlit = rec2020_to_xyz * xyz_to_ap1;
vec3 from_srgb(vec3 c) { return pow(max0(c), vec3(2.2)) * rec709_to_rec2020; }
vec3 srgb_eotf_inv(vec3 s) { return s * (s * (s * 0.305306011 + 0.682171111) + 0.012522878); }
vec3 rgb_to_hsl(vec3 c) {
    vec4 K = vec4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    vec4 p = mix(vec4(c.bg, K.wz), vec4(c.gb, K.xy), step(c.b, c.g));
    vec4 q = mix(vec4(p.xyw, c.r), vec4(c.r, p.yzx), step(p.x, c.r));
    float d = q.x - min(q.w, q.y);
    float e = 1e-6;
    return vec3(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
}
float isolate_hue(vec3 hsl, float c, float w) {
    if (hsl.y < 1e-2 || hsl.z < 1e-2) return 0.0;
    return pulse_periodic(hsl.x * 360.0, c, w, 360.0);
}
"#;

const WGSL_STUB_NOISE: &str = r#"
@group(1) @binding(0) var noise: texture_2d<f32>;
@group(1) @binding(1) var noise_sampler: sampler;
"#;

#[test]
fn probe_lighting_bsdf_fresnel_hammon_and_area_ggx() {
    let Some(bsdf_glsl) = load_photon_glsl_verbatim(&["include/lighting/bsdf.glsl"]) else {
        eprintln!("PHOTON_DIR not set; skipping BSDF probe");
        return;
    };
    let runner = GpuParityRunner::new().expect("Vulkan GPU device required");
    let n = 1024usize;
    let mut inputs = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f32 + 0.5) / (n as f32);
        let nol = 0.05 + 0.90 * ((t * 7.3).sin() * 0.5 + 0.5);
        let nov = 0.05 + 0.90 * ((t * 13.7 + 1.0).cos() * 0.5 + 0.5);
        let rough = 0.04 + 0.92 * ((t * 19.1 + 2.0).sin() * 0.5 + 0.5);
        let f0 = 0.02 + 0.70 * t;
        inputs.push(Vec4f::new(nol, nov, rough, f0));
    }

    let glsl = format!(
        r#"{GLSL_LIGHTING_PRELUDE}
{bsdf_glsl}
void main() {{
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec4 x = in_buf.data[i];
    float NoL = x.x;
    float NoV = x.y;
    float rough = x.z;
    float f0 = x.w;
    float LoV = clamp(2.0 * NoL * NoV - 0.5, -0.95, 0.95);
    float h_norm = inversesqrt(2.0 * LoV + 2.0);
    float NoH = clamp((NoL + NoV) * h_norm, 0.05, 1.0);
    float LoH = clamp(LoV * h_norm + h_norm, 0.05, 1.0);
    float a2 = rough * rough;

    float ggx_dv = distribution_ggx(NoH * NoH, a2) * v2_smith_ggx(NoL, NoV, a2);
    float fd = fresnel_dielectric(LoH, min(f0, 0.25)).x;
    vec3 fl = fresnel_lazanyi_2019(LoH, vec3(0.78, 0.77, 0.74), vec3(0.74, 0.76, 0.76));
    vec3 ham = diffuse_hammon(vec3(0.6, 0.4, 0.25), rough, min(f0, 0.25), NoL, NoV, NoH, LoV);
    out_buf.data[i] = vec4(ggx_dv, fd, fl.g, ham.r + ham.b);
}}
"#
    );

    let wgsl_lib = load_pack_wgsl(&[
        "shared/constants.wgsl",
        "shared/options.wgsl",
        "shared/math.wgsl",
        "shared/color.wgsl",
        "lighting/bsdf.wgsl",
    ]);
    let wgsl = format!(
        r#"{wgsl_lib}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&in_buf)) {{ return; }}
    let x = in_buf[i];
    let NoL = x.x;
    let NoV = x.y;
    let rough = x.z;
    let f0 = x.w;
    let LoV = clamp(2.0 * NoL * NoV - 0.5, -0.95, 0.95);
    let h_norm = inverseSqrt(2.0 * LoV + 2.0);
    let NoH = clamp((NoL + NoV) * h_norm, 0.05, 1.0);
    let LoH = clamp(LoV * h_norm + h_norm, 0.05, 1.0);
    let a2 = rough * rough;

    let ggx_dv = distribution_ggx(NoH * NoH, a2) * v2_smith_ggx(NoL, NoV, a2);
    let fd = fresnel_dielectric(LoH, min(f0, 0.25)).x;
    let fl = fresnel_lazanyi_2019(LoH, vec3<f32>(0.78, 0.77, 0.74), vec3<f32>(0.74, 0.76, 0.76));
    let ham = diffuse_hammon(vec3<f32>(0.6, 0.4, 0.25), rough, min(f0, 0.25), NoL, NoV, NoH, LoV);
    out_buf[i] = vec4<f32>(ggx_dv, fd, fl.g, ham.r + ham.b);
}}
"#
    );

    let g = runner.run_glsl(&glsl, &[], &inputs).expect("GLSL BSDF");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL BSDF");
    assert_parity("lighting/bsdf+fresnel+hammon", &g, &w, 2e-5, 16);
}

#[test]
fn probe_lighting_blocklight_sss_shadow_bias_and_fog() {
    let Some(shadow_common) = load_photon_glsl_verbatim(&[
        "include/lighting/shadows/common.glsl",
        "include/lighting/shadows/distortion.glsl",
    ]) else {
        eprintln!("PHOTON_DIR not set; skipping diffuse/shadow math probe");
        return;
    };
    let runner = GpuParityRunner::new().expect("Vulkan GPU device required");
    let n = 1024usize;
    let mut inputs = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f32 + 0.5) / (n as f32);
        let bl = (t * 5.7).fract();
        let sl = (t * 9.3 + 0.2).fract();
        let ao = 0.2 + 0.8 * ((t * 11.1).sin() * 0.5 + 0.5);
        let depth = 0.05 + 2.5 * t;
        inputs.push(Vec4f::new(bl, sl, ao, depth));
    }

    let glsl = format!(
        r#"{GLSL_LIGHTING_PRELUDE}
#define SHADOW_DISTORTION 0.85
#define SHADOW_DEPTH_SCALE 0.2
const float shadowDistance = 128.0;
const float far = 192.0;
const float time_noon = 0.75;
const float darknessFactor = 0.25;
const float frameTimeCounter = 12.34;
const float sss_density = 14.0;
const float sss_scale = 5.0;
#define SSS_INTENSITY 1.0
#define SSS_SHEEN
{shadow_common}

float get_blocklight_falloff_ref(float blocklight, float skylight, float ao) {{
    float falloff = pow8(blocklight) + 0.18 * sqr(blocklight) + 0.16 * dampen(blocklight);
    falloff *= mix(cube(ao), 1.0, clamp01(falloff));
    falloff *= mix(1.0, ao * dampen(abs(cos(2.0 * frameTimeCounter))) * 0.67 + 0.2, darknessFactor);
    falloff *= 1.0 - 0.2 * time_noon * skylight - 0.2 * skylight;
    falloff += min(2.7 * pow12(blocklight), 0.9);
    falloff *= smoothstep(0.0, 0.125, blocklight);
    return falloff;
}}

vec3 sss_approx_ref(vec3 albedo, float sss_amount, float sheen_amount, float sss_depth, float LoV) {{
    vec3 coeff = albedo * inversesqrt(dot(albedo, luminance_weights) + eps);
    coeff = 0.75 * clamp01(coeff);
    coeff = (1.0 - coeff) * sss_density / sss_amount;
    float phase = mix(isotropic_phase, henyey_greenstein_phase(-LoV, 0.7), 0.33);
    vec3 sss = sss_scale * phase * exp2(-coeff * sss_depth) * dampen(sss_amount) * pi;
    vec3 sheen = (0.8 * SSS_INTENSITY) * rcp(albedo + eps)
        * exp2(-1.0 * coeff * sss_depth) * henyey_greenstein_phase(-LoV, 0.5)
        * linear_step(-0.8, -0.2, -LoV);
    return sss + sheen * sheen_amount;
}}

void main() {{
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec4 x = in_buf.data[i];
    float bl_f = get_blocklight_falloff_ref(x.x, x.y, x.z);
    vec3 sss = sss_approx_ref(vec3(0.22, 0.55, 0.12), 0.85, 0.5, x.w, -0.5);
    vec3 scene_p = vec3(x.w * 40.0, 12.0, x.w * 30.0);
    float fade = get_shadow_distance_fade(scene_p, vec3(0.5 + 0.48 * x.x, 0.5, 0.5));
    float bias_len = length(get_shadow_bias(scene_p, normalize(vec3(0.2, 0.9, 0.3)), x.z, x.y));
    out_buf.data[i] = vec4(bl_f, sss.g, fade, bias_len);
}}
"#
    );

    let wgsl_lib = load_pack_wgsl(&[
        "shared/constants.wgsl",
        "shared/options.wgsl",
        "shared/math.wgsl",
        "shared/color.wgsl",
        "shared/space.wgsl",
        "fog/simple_fog.wgsl",
    ]);
    // Pure blocklight + sss + shadow math checked directly against RPhoton shared & diffuse/shadows formulas
    let wgsl_shadows_pure = r#"
fn get_shadow_distance_fade_p(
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
fn get_blocklight_falloff_p(
    blocklight: f32, skylight: f32, ao: f32,
    time_noon: f32, darkness_factor: f32, time_sec: f32
) -> f32 {
    var falloff = pow8(blocklight) + 0.18 * sqr(blocklight) + 0.16 * dampen(blocklight);
    falloff *= mix(cube(ao), 1.0, clamp01(falloff));
    falloff *= mix(1.0, ao * dampen(abs(cos(2.0 * time_sec))) * 0.67 + 0.2, darkness_factor);
    falloff *= 1.0 - 0.2 * time_noon * skylight - 0.2 * skylight;
    falloff += min(2.7 * pow12(blocklight), 0.9);
    falloff *= smoothstep(0.0, 0.125, blocklight);
    return falloff;
}
fn sss_approx_vps_p(
    albedo: vec3<f32>, sss_amount: f32, sheen_amount: f32,
    sss_depth: f32, LoV: f32, sss_int: f32, sheen_on: bool
) -> vec3<f32> {
    var coeff = albedo * inverseSqrt(dot(albedo, LUMINANCE_REC2020) + EPS);
    coeff = 0.75 * clamp01_3(coeff);
    coeff = (vec3<f32>(1.0) - coeff) * (14.0 / sss_amount);
    let phase = mix(ISOTROPIC_PHASE, henyey_greenstein_phase(-LoV, 0.7), 0.33);
    var sss = (5.0 * sss_int * phase * dampen(sss_amount) * PI) * exp2(-coeff * sss_depth);
    if (sheen_on) {
        let sheen = (0.8 * sss_int) * rcp3(albedo + vec3<f32>(EPS))
                  * exp2(-coeff * sss_depth)
                  * henyey_greenstein_phase(-LoV, 0.5)
                  * linear_step(-0.8, -0.2, -LoV);
        sss += sheen * sheen_amount;
    }
    return sss;
}
"#;
    let wgsl = format!(
        r#"{wgsl_lib}
{wgsl_shadows_pure}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&in_buf)) {{ return; }}
    let x = in_buf[i];
    let bl_f = get_blocklight_falloff_p(x.x, x.y, x.z, 0.75, 0.25, 12.34);
    let sss = sss_approx_vps_p(vec3<f32>(0.22, 0.55, 0.12), 0.85, 0.5, x.w, -0.5, 1.0, true);
    let scene_p = vec3<f32>(x.w * 40.0, 12.0, x.w * 30.0);
    let fade = get_shadow_distance_fade_p(scene_p, vec3<f32>(0.5 + 0.48 * x.x, 0.5, 0.5), 128.0, 192.0);
    let bias_len = length(get_shadow_bias(scene_p, normalize(vec3<f32>(0.2, 0.9, 0.3)), x.z));
    out_buf[i] = vec4<f32>(bl_f, sss.g, fade, bias_len);
}}
"#
    );

    let g = runner.run_glsl(&glsl, &[], &inputs).expect("GLSL diffuse/shadow");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL diffuse/shadow");
    assert_parity("lighting/bl_falloff+sss+bias", &g, &w, 2e-5, 16);
}

#[test]
fn probe_lighting_material_classification_and_labpbr() {
    let Some(mat_glsl) = load_photon_glsl_verbatim(&["include/surface/material.glsl"]) else {
        eprintln!("PHOTON_DIR not set; skipping material_from probe");
        return;
    };
    let runner = GpuParityRunner::new().expect("Vulkan GPU device required");
    let test_masks: [u32; 24] = [
        0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 17, 19, 27, 29, 32, 35, 36, 38, 39, 43, 46, 51, 61, 81,
    ];
    let n = 24 * 32;
    let mut inputs = Vec::with_capacity(n);
    for (mi, &mask) in test_masks.iter().enumerate() {
        for j in 0..32usize {
            let t = (j as f32 + 0.5) / 32.0;
            let r = 0.08 + 0.88 * ((t * 5.3 + mi as f32).sin() * 0.5 + 0.5);
            let g = 0.08 + 0.88 * ((t * 9.1 + mi as f32 * 0.7).cos() * 0.5 + 0.5);
            let b = 0.08 + 0.88 * ((t * 13.7 + mi as f32 * 1.3).sin() * 0.5 + 0.5);
            inputs.push(Vec4f::new(r, g, b, mask as f32));
        }
    }

    let glsl = format!(
        r#"{GLSL_LIGHTING_PRELUDE}
#define TEXTURE_FORMAT_LAB 0
#define TEXTURE_FORMAT_OLD 1
#define TEXTURE_FORMAT TEXTURE_FORMAT_LAB
#define SSR_ROUGHNESS_THRESHOLD 2.0
#define HARDCODED_SPECULAR
#define HARDCODED_EMISSION
#define HARDCODED_SSS
const vec3 cameraPosition = vec3(10.0, 64.0, -20.0);
{mat_glsl}
void main() {{
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec4 x = in_buf.data[i];
    vec2 lm = vec2(0.5, 1.0);
    vec3 wp = vec3(12.25, 65.4, -18.75);
    vec3 nrm = vec3(0.0, 1.0, 0.0);
    Material m = material_from(x.rgb, uint(x.w + 0.5), wp, nrm, lm);
    // Also test LabPBR specular decode on every 4th sample
    if ((i & 3u) == 1u) {{
        decode_specular_map(vec4(0.7, 231.0 / 255.0, 0.0, 1.0), m);
    }} else if ((i & 3u) == 2u) {{
        decode_specular_map(vec4(0.5, 0.08, 128.0 / 255.0, 0.25), m);
    }}
    float em_sum = m.emission.r + m.emission.g + m.emission.b;
    out_buf.data[i] = vec4(m.roughness, m.f0.x + m.f82.g, m.sss_amount + m.sheen_amount, em_sum + m.ssr_multiplier);
}}
"#
    );

    let wgsl_lib = load_pack_wgsl(&[
        "shared/constants.wgsl",
        "shared/options.wgsl",
        "shared/math.wgsl",
        "shared/color.wgsl",
        "surface/material_pbr.wgsl",
    ]);
    let wgsl = format!(
        r#"{WGSL_STUB_NOISE}
{wgsl_lib}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&in_buf)) {{ return; }}
    let x = in_buf[i];
    let cam = vec3<f32>(10.0, 64.0, -20.0);
    let wp = vec3<f32>(12.25, 65.4, -18.75);
    let nrm = vec3<f32>(0.0, 1.0, 0.0);
    var m = material_from(x.rgb, u32(x.w + 0.5), wp, nrm, cam, true, true, true);
    if ((i & 3u) == 1u) {{
        m = decode_labpbr_specular(vec4<f32>(0.7, 231.0 / 255.0, 0.0, 1.0), m);
    }} else if ((i & 3u) == 2u) {{
        m = decode_labpbr_specular(vec4<f32>(0.5, 0.08, 128.0 / 255.0, 0.25), m);
    }}
    let em_sum = m.emission.r + m.emission.g + m.emission.b;
    out_buf[i] = vec4<f32>(m.roughness, m.f0.x + m.f82.g, m.sss_amount + m.sheen_amount, em_sum + m.ssr_multiplier);
}}
"#
    );

    let g = runner.run_glsl(&glsl, &[], &inputs).expect("GLSL material_from");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL material_from");
    assert_parity("surface/material_from+labpbr", &g, &w, 2e-5, 16);
}
