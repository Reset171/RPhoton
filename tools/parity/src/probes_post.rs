//! Direct GPU differential probes for Step 8 (Post-Processing):
//! - All 10 Photon tonemap operators (Lottes, ACES Fit, ACES Full, Hejl 2015,
//!   Hejl Burgess, Tech, Uncharted 2, Ozius, Reinhard, Reinhard Jodie)
//! - Bradford chromatic adaptation (4500K / 6500K / 9000K), grade_input, grade_output, vignette
//! - TAA invertible Reinhard, YCoCg AABB clipping & Auto-Exposure histogram bin mapping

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
        let txt = std::fs::read_to_string(&p)
            .unwrap_or_else(|e| panic!("missing upstream Photon file {}: {e}", p.display()));
        for line in txt.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("#include ") {
                continue;
            }
            out.push_str(line);
            out.push('\n');
        }
        out.push('\n');
    }
    Some(out)
}

fn assert_parity(name: &str, glsl: &[Vec4f], wgsl: &[Vec4f], max_abs: f32, max_mean: f64) {
    let stats = compare_outputs(glsl, wgsl);
    eprintln!(
        "[Parity] {name:42} | n={:4} | max_err={:.3e} | mean={:.3e} | max_ulp={} | worst_idx={}",
        stats.count, stats.max_abs_err, stats.mean_abs_err, stats.max_ulp, stats.worst_index
    );
    assert_eq!(stats.non_finite_count, 0, "{name}: non-finite outputs");
    assert!(
        stats.max_abs_err <= max_abs && stats.mean_abs_err <= max_mean,
        "{name} drift exceeded (max_abs={max_abs}, max_mean={max_mean}): {stats:?}"
    );
}

const GLSL_POST_HEADER: &str = r#"#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer InBuf { vec4 data[]; } in_buf;
layout(set = 0, binding = 1) buffer OutBuf { vec4 data[]; } out_buf;
const float eps = 1e-6;
const float pi = acos(-1.0);
const float tau = 2.0 * pi;
const float half_pi = 0.5 * pi;
const float rcp_pi = 1.0 / pi;
const float degree = tau / 360.0;
const float golden_ratio = 1.618033988749895;
const float golden_angle = 2.399963229728653;
#define rcp(x) (1.0 / (x))
#define clamp01(x) clamp(x, 0.0, 1.0)
#define max0(x) max(x, 0.0)
#define min1(x) min(x, 1.0)
float sqr(float x) { return x * x; }
vec2 sqr(vec2 x) { return x * x; }
vec3 sqr(vec3 x) { return x * x; }
float cube(float x) { return x * x * x; }
float min_of(vec3 v) { return min(v.x, min(v.y, v.z)); }
float max_of(vec3 v) { return max(v.x, max(v.y, v.z)); }
float length_squared(vec2 v) { return dot(v, v); }
float length_squared(vec3 v) { return dot(v, v); }
float linear_step(float e0, float e1, float x) { return clamp01((x - e0) / (e1 - e0)); }
float dampen(float x) { x = clamp01(x); return x * (2.0 - x); }
float cubic_smooth(float x) { return sqr(x) * (3.0 - 2.0 * x); }
float pulse(float x, float center, float width) {
    x = abs(x - center) / width;
    return x > 1.0 ? 0.0 : 1.0 - cubic_smooth(x);
}
float pulse(float x, float center, float width, const float period) {
    x = (x - center + 0.5 * period) / period;
    x = fract(x) * period - (0.5 * period);
    return pulse(x, 0.0, width);
}
"#;

#[test]
fn probe_all_10_tonemappers_vs_photon() {
    let Some(photon_lib) = load_photon_glsl_verbatim(&[
        "include/utility/fast_math.glsl",
        "include/utility/color.glsl",
        "include/post_processing/aces/matrices.glsl",
        "include/post_processing/aces/utility.glsl",
        "include/post_processing/aces/tonescales.glsl",
        "include/post_processing/aces/aces.glsl",
        "include/post_processing/tonemap_operators.glsl",
    ]) else {
        eprintln!("[Parity] skipping probe_all_10_tonemappers_vs_photon (PHOTON_DIR not set)");
        return;
    };

    let runner = GpuParityRunner::new().expect("Vulkan GPU device required");
    let n = 4096usize;
    let inputs: Vec<Vec4f> = (0..n)
        .map(|i| {
            let t = (i as f32 + 0.5) / (n as f32);
            let scale = (t * 8.0 - 3.0).exp2(); // 0.125 .. 32.0 HDR sweep
            Vec4f::new(
                (t * 17.3).sin().abs() * scale + 1e-4,
                (t * 29.1 + 1.1).cos().abs() * scale + 1e-4,
                (t * 43.7 + 2.3).sin().abs() * scale + 1e-4,
                (i % 10) as f32,
            )
        })
        .collect();

    let glsl = format!(
        r#"{GLSL_POST_HEADER}
{photon_lib}
void main() {{
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec4 inp = in_buf.data[i];
    vec3 rgb = inp.rgb;
    uint mode = uint(inp.w + 0.5);
    vec3 res = tonemap_lottes(rgb);
    if (mode == 1u) res = tonemap_aces_fit(rgb);
    else if (mode == 2u) res = tonemap_aces_full(rgb);
    else if (mode == 3u) res = tonemap_hejl_2015(rgb);
    else if (mode == 4u) res = tonemap_hejl_burgess(rgb);
    else if (mode == 5u) res = tonemap_tech(rgb);
    else if (mode == 6u) res = tonemap_uncharted_2(rgb);
    else if (mode == 7u) res = tonemap_ozius(rgb);
    else if (mode == 8u) res = tonemap_reinhard(rgb);
    else if (mode == 9u) res = tonemap_reinhard_jodie(rgb);
    out_buf.data[i] = vec4(res, float(mode));
}}
"#
    );

    let wgsl_lib = load_pack_wgsl(&[
        "shared/constants.wgsl",
        "shared/options.wgsl",
        "shared/math.wgsl",
        "shared/color.wgsl",
        "tonemap/aces.wgsl",
        "tonemap/tonemapping.wgsl",
    ]);
    let wgsl = format!(
        r#"{wgsl_lib}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&in_buf)) {{ return; }}
    let inp = in_buf[i];
    let mode = u32(inp.w + 0.5);
    let res = apply_tonemap(inp.rgb, mode);
    out_buf[i] = vec4<f32>(res, f32(mode));
}}
"#
    );

    let g = runner.run_glsl(&glsl, &[], &inputs).expect("GLSL all 10 tonemappers");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL all 10 tonemappers");
    assert_parity("post/all_10_tonemappers", &g, &w, 2e-4, 5e-6);
}

#[test]
fn probe_white_balance_grading_vignette_vs_photon() {
    let Some(photon_lib) = load_photon_glsl_verbatim(&[
        "include/utility/fast_math.glsl",
        "include/utility/color.glsl",
        "include/post_processing/aces/matrices.glsl",
        "include/post_processing/aces/utility.glsl",
    ]) else {
        eprintln!("[Parity] skipping probe_white_balance_grading_vignette_vs_photon (PHOTON_DIR not set)");
        return;
    };

    let runner = GpuParityRunner::new().expect("Vulkan GPU device required");
    let n = 4096usize;
    let inputs: Vec<Vec4f> = (0..n)
        .map(|i| {
            let t = (i as f32 + 0.5) / (n as f32);
            Vec4f::new(
                (t * 11.3).sin().abs() * 2.5 + 0.01,
                (t * 23.7 + 0.7).cos().abs() * 2.5 + 0.01,
                (t * 37.9 + 1.9).sin().abs() * 2.5 + 0.01,
                t,
            )
        })
        .collect();

    let glsl = format!(
        r#"{GLSL_POST_HEADER}
{photon_lib}
void main() {{
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec4 inp = in_buf.data[i];
    // Bradford chromatic adaptation 4500K -> 6500K (matches c19_color_grading.vsh)
    float kelvin = (i % 2u == 0u) ? 4500.0 : 9000.0;
    vec3 src_xyz = blackbody(kelvin) * rec2020_to_xyz;
    vec3 dst_xyz = blackbody(6500.0) * rec2020_to_xyz;
    mat3 wb = get_chromatic_adaptation_matrix(src_xyz, dst_xyz);
    vec3 adapted = max0(((inp.rgb * rec2020_to_xyz) * wb) * xyz_to_rec2020);

    // Vignette exact formula from c19_color_grading.fsh:130-145
    vec2 uv = vec2(clamp(inp.w, 0.02, 0.98), clamp(fract(inp.w * 7.3), 0.02, 0.98));
    float time_sec = inp.w * 10.0;
    float darkness_pulse = 1.0 - dampen(abs(cos(2.0 * time_sec)));
    float vig = 16.0 * (uv.x * uv.y - uv.x) * (uv.x * uv.y - uv.y);
    vig = pow(max(vig, 1e-6), 0.08 + 0.1 * 0.4 + 0.3 * 0.2 + 0.2 * darkness_pulse * 0.5);

    out_buf.data[i] = vec4(adapted, vig);
}}
"#
    );

    let wgsl_lib = load_pack_wgsl(&[
        "shared/constants.wgsl",
        "shared/options.wgsl",
        "shared/math.wgsl",
        "shared/color.wgsl",
        "tonemap/aces.wgsl",
        "tonemap/tonemapping.wgsl",
    ]);
    let wgsl = format!(
        r#"{wgsl_lib}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&in_buf)) {{ return; }}
    let inp = in_buf[i];
    let kelvin = select(9000.0, 4500.0, (i % 2u) == 0u);
    let src_xyz = blackbody(kelvin) * REC2020_TO_XYZ;
    let dst_xyz = blackbody(6500.0) * REC2020_TO_XYZ;
    let wb = get_chromatic_adaptation_matrix(src_xyz, dst_xyz);
    let adapted = max0_3(((inp.rgb * REC2020_TO_XYZ) * wb) * XYZ_TO_REC2020);

    let uv = vec2<f32>(clamp(inp.w, 0.02, 0.98), clamp(fract(inp.w * 7.3), 0.02, 0.98));
    let vig = compute_vignette(uv, inp.w * 10.0, 0.4, 0.2, 0.5);
    out_buf[i] = vec4<f32>(adapted, vig);
}}
"#
    );

    let g = runner.run_glsl(&glsl, &[], &inputs).expect("GLSL wb+vignette");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL wb+vignette");
    assert_parity("post/bradford_wb+vignette", &g, &w, 5e-5, 2e-6);
}

#[test]
fn probe_taa_aabb_and_exposure_bins_vs_photon() {
    let Some(photon_lib) = load_photon_glsl_verbatim(&[
        "include/utility/fast_math.glsl",
        "include/utility/color.glsl",
    ]) else {
        eprintln!("[Parity] skipping probe_taa_aabb_and_exposure_bins_vs_photon (PHOTON_DIR not set)");
        return;
    };

    let runner = GpuParityRunner::new().expect("Vulkan GPU device required");
    let n = 4096usize;
    let inputs: Vec<Vec4f> = (0..n)
        .map(|i| {
            let t = (i as f32 + 0.5) / (n as f32);
            Vec4f::new(
                (t * 19.7).sin().abs() * 6.0,
                (t * 31.3 + 0.5).cos().abs() * 6.0,
                (t * 47.1 + 1.5).sin().abs() * 6.0,
                (t * 9.0 - 5.0).exp2(), // luminance sweep 0.03125 .. 16.0
            )
        })
        .collect();

    let glsl = format!(
        r#"{GLSL_POST_HEADER}
{photon_lib}
const float ae_cal = (12.5 / 100.0 / 1.2);
const float ae_min_lum = ae_cal / exp2(1.0);
const float ae_max_lum = ae_cal / exp2(0.0);
const float ae_min_log = log2(ae_min_lum);
const float ae_max_log = log2(ae_max_lum);

vec3 clip_aabb_ref(vec3 h, vec3 mn, vec3 mx) {{
    vec3 p = 0.5 * (mx + mn);
    vec3 e = 0.5 * (mx - mn);
    vec3 v = h - p;
    vec3 u = v / max(e, vec3(1e-3));
    float m = max_of(abs(u));
    return m > 1.0 ? p + v / m : h;
}}

void main() {{
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec4 inp = in_buf.data[i];

    // TAA Reinhard + YCoCg AABB clip + inverse Reinhard
    vec3 h = rgb_to_ycocg(inp.rgb / (inp.rgb + 1.0));
    vec3 mn = vec3(0.15, -0.20, -0.20);
    vec3 mx = vec3(0.75,  0.20,  0.20);
    vec3 clipped = max0(ycocg_to_rgb(clip_aabb_ref(h, mn, mx)));
    vec3 inv = clipped / max(vec3(1.0) - clipped, vec3(1e-4));

    // Auto-exposure bin mapping (exact Photon c4_taa_exposure.vsh)
    float lum = inp.w;
    float bin = 0.0;
    if (lum > ae_min_lum) {{
        float l = clamp01((log2(lum) - ae_min_log) / (ae_max_log - ae_min_log));
        bin = min(32.0 * l, 31.0);
    }}
    float lum_back = exp2((float(uint(bin)) / 32.0) * (ae_max_log - ae_min_log) + ae_min_log);

    out_buf.data[i] = vec4(inv, bin * 0.01 + lum_back);
}}
"#
    );

    // Strip entry points from p6_taa.wgsl & p7_exposure.wgsl so we invoke exact pack helpers
    let wgsl_base = load_pack_wgsl(&[
        "shared/constants.wgsl",
        "shared/options.wgsl",
        "shared/math.wgsl",
        "shared/color.wgsl",
    ]);
    let taa_src = load_pack_wgsl(&["post/p6_taa.wgsl"]);
    let taa_helpers = taa_src
        .split("fn taa_closest_fragment(")
        .next()
        .expect("taa_closest_fragment present");
    let taa_clip = taa_src
        .split("// AABB clipping from")
        .nth(1)
        .and_then(|s| s.split("fn taa_load_working(").next())
        .expect("taa_clip_aabb present");
    let exp_src = load_pack_wgsl(&["post/p7_exposure.wgsl"]);
    let exp_helpers = exp_src
        .split("fn ae_lane_mask(")
        .next()
        .expect("ae_lane_mask present");

    let wgsl = format!(
        r#"{wgsl_base}
{taa_helpers}
// AABB clipping from{taa_clip}
{exp_helpers}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&in_buf)) {{ return; }}
    let inp = in_buf[i];

    let h = rgb_to_ycocg(taa_reinhard(inp.rgb));
    let mn = vec3<f32>(0.15, -0.20, -0.20);
    let mx = vec3<f32>(0.75,  0.20,  0.20);
    let clipped = max0_3(ycocg_to_rgb(taa_clip_aabb(h, mn, mx)));
    let inv = taa_reinhard_inv(clipped);

    let bin = ae_bin_from_luminance(inp.w);
    let lum_back = ae_luminance_from_bin(u32(bin));
    out_buf[i] = vec4<f32>(inv, bin * 0.01 + lum_back);
}}
"#
    );

    let g = runner.run_glsl(&glsl, &[], &inputs).expect("GLSL taa+ae");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL taa+ae");
    assert_parity("post/taa_aabb+exposure_bins", &g, &w, 2e-5, 2e-6);
}
