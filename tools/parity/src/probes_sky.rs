//! Direct GPU differential probes for Step 4 (Atmosphere, Sky Projection,
//! Light Colors, Purkinje Shift, Lottes Tonemap & Color Grading, and 3D Scattering LUT).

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
        "[Parity] {name:<32} n={} max_abs={:.3e} mean_abs={:.3e} max_ulp={} non_finite={}",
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

const GLSL_COMMON_HEADER: &str = r#"#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer InBuf { vec4 data[]; } in_buf;
layout(set = 0, binding = 1) buffer OutBuf { vec4 data[]; } out_buf;
const float eps = 1e-6;
const float pi = acos(-1.0);
const float tau = 2.0 * pi;
const float half_pi = 0.5 * pi;
const float rcp_pi = 1.0 / pi;
const float degree = tau / 360.0;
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
float get_uv_from_unit_range(float values, const int res) {
    return values * (1.0 - 1.0 / float(res)) + (0.5 / float(res));
}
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
fn probe_sky_projection_and_transmittance() {
    let runner = GpuParityRunner::new().expect("Vulkan GPU required");
    let Some(verbatim) = load_photon_glsl_verbatim(&[
        "include/utility/fast_math.glsl",
        "include/utility/geometry.glsl",
        "include/utility/phase_functions.glsl",
        "include/utility/color.glsl",
        "include/sky/projection.glsl",
        "include/sky/atmosphere.glsl",
    ]) else {
        eprintln!("[Parity] skipping probe_sky_projection_and_transmittance (PHOTON_DIR not set)");
        return;
    };

    let n = 4096usize;
    let inputs: Vec<Vec4f> = (0..n)
        .map(|i| {
            let t = (i as f32 + 0.5) / (n as f32);
            let az = t * std::f32::consts::TAU * 7.0;
            let el = ((t * 19.3).sin()) * 1.45; // [-1.45, 1.45] rad
            let mu_s = -0.3 + 1.25 * ((t * 5.7).cos() * 0.5 + 0.5);
            Vec4f::new(el.cos() * az.sin(), el.sin(), -el.cos() * az.cos(), mu_s)
        })
        .collect();

    let glsl = format!(
        r#"{GLSL_COMMON_HEADER}
#define SUN_ANGULAR_RADIUS 2.0
#define MOON_ANGULAR_RADIUS 3.0
#define ATMOSPHERE_SATURATION_BOOST_INTENSITY 1.0
#define ATMOSPHERE_RAIN_DESATURATION_INTENSITY 0.0
#define ATMOSPHERE_SCATTERING_LUT 1
int moonPhase = 2;
float rainStrength = 0.0;
float atmosphere_saturation_boost_amount = 0.5;
// Strip sampler3D calls by only calling pure functions below; provide dummy texture overload
vec4 texture(int s, vec3 u) {{ return vec4(0.0); }}
{verbatim}
void main() {{
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec4 inp = in_buf.data[i];
    vec3 dir = normalize(inp.xyz);
    vec2 puv = project_sky(dir);
    vec3 udir = unproject_sky(puv);
    float mu_s = clamp(inp.w, -0.34, 0.99);
    vec3 sun_d = normalize(vec3(sqrt(max0(1.0 - mu_s * mu_s)), mu_s, 0.0));
    float nu = dot(dir, sun_d);
    vec3 suv = atmosphere_scattering_uv(nu, dir.y, mu_s);
    vec3 tr = atmosphere_transmittance(max(dir.y, -0.05), planet_radius + 200.0);
    out_buf.data[i] = vec4(
        suv.x + puv.x,
        suv.y + puv.y,
        suv.z + dot(udir, dir),
        tr.r + tr.g + tr.b
    );
}}
"#
    );

    let wgsl_lib = load_pack_wgsl(&[
        "shared/constants.wgsl",
        "shared/options.wgsl",
        "shared/math.wgsl",
        "shared/color.wgsl",
        "shared/noise.wgsl",
        "shared/space.wgsl",
        "sky/projection.wgsl",
        "sky/atmosphere.wgsl",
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
    let dir = normalize(inp.xyz);
    let puv = project_sky(dir);
    let udir = unproject_sky(puv);
    let mu_s = clamp(inp.w, -0.34, 0.99);
    let sun_d = normalize(vec3<f32>(sqrt(max0(1.0 - mu_s * mu_s)), mu_s, 0.0));
    let nu = dot(dir, sun_d);
    let suv = atmosphere_scattering_uv(nu, dir.y, mu_s);
    let tr = atmosphere_transmittance(max(dir.y, -0.05), PLANET_RADIUS + 200.0);
    out_buf[i] = vec4<f32>(
        suv.x + puv.x,
        suv.y + puv.y,
        suv.z + dot(udir, dir),
        tr.r + tr.g + tr.b
    );
}}
"#
    );

    let g = runner.run_glsl(&glsl, &[], &inputs).expect("GLSL sky proj/trans");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL sky proj/trans");
    assert_parity("sky/proj+uv+transmittance", &g, &w, 5e-5, 16);
}

#[test]
fn probe_sky_mie_light_colors_and_purkinje() {
    let runner = GpuParityRunner::new().expect("Vulkan GPU required");
    let Some(verbatim) = load_photon_glsl_verbatim(&[
        "include/utility/fast_math.glsl",
        "include/utility/geometry.glsl",
        "include/utility/phase_functions.glsl",
        "include/utility/color.glsl",
        "include/sky/atmosphere.glsl",
        "include/lighting/colors/light_color.glsl",
        "include/lighting/colors/weather_color.glsl",
        "include/misc/purkinje_shift.glsl",
    ]) else {
        eprintln!("[Parity] skipping probe_sky_mie_light_colors_and_purkinje (PHOTON_DIR not set)");
        return;
    };

    let n = 4096usize;
    let inputs: Vec<Vec4f> = (0..n)
        .map(|i| {
            let t = (i as f32 + 0.5) / (n as f32);
            Vec4f::new(
                t * 1.98 - 0.99,         // nu
                (t * 9.1).sin() * 0.95,  // sun_dir.y
                t,                       // day_time in [0, 1]
                (t * 23.0).sin().abs(),  // rain
            )
        })
        .collect();

    let glsl = format!(
        r#"{GLSL_COMMON_HEADER}
#define WORLD_OVERWORLD
#define PURKINJE_SHIFT
#define PURKINJE_SHIFT_INTENSITY 1.0
#define SUN_ANGULAR_RADIUS 2.0
#define MOON_ANGULAR_RADIUS 3.0
#define ATMOSPHERE_SATURATION_BOOST_INTENSITY 1.0
#define ATMOSPHERE_RAIN_DESATURATION_INTENSITY 0.0
#define SUN_I 1.0
#define MOON_I 1.0
#define SUN_MR 1.0
#define SUN_MG 1.0
#define SUN_MB 1.0
#define SUN_NR 1.0
#define SUN_NG 1.0
#define SUN_NB 1.0
#define SUN_ER 1.0
#define SUN_EG 1.0
#define SUN_EB 1.0
#define MOON_R 0.75
#define MOON_G 0.83
#define MOON_B 1.00
#define MOON_PHASE_AFFECTS_BRIGHTNESS
int moonPhase = 3;
float moon_phase_brightness = 0.625;
float rainStrength = 0.0;
float atmosphere_saturation_boost_amount = 0.6;
float time_sunrise = 0.2;
float time_noon = 0.5;
float time_sunset = 0.3;
float sunAngle = 0.25;
float eye_skylight = 1.0;
float biome_may_snow = 0.25;
float biome_may_sandstorm = 0.1;
vec3 sun_dir = vec3(0.0, 0.5, 0.866);
vec3 light_dir = vec3(0.0, 0.5, 0.866);
{verbatim}
void main() {{
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec4 inp = in_buf.data[i];
    sunAngle = inp.z;
    rainStrength = inp.w;
    sun_dir = vec3(0.0, inp.y, sqrt(max0(1.0 - inp.y * inp.y)));
    light_dir = (sunAngle < 0.5) ? sun_dir : -sun_dir;
    vec3 ms = atmosphere_mie_phase_sun(inp.x);
    vec3 mm = atmosphere_mie_phase_moon(inp.x);
    vec3 lc = get_light_color();
    vec3 wc = get_weather_color();
    vec3 pj = purkinje_shift(vec3(0.02, 0.03, 0.05) + 0.05 * abs(inp.xyz), vec2(0.0, 1.0));
    out_buf.data[i] = vec4(
        dot(ms + mm, vec3(1.0)),
        dot(lc, vec3(1.0)),
        dot(wc, vec3(1.0)) + get_skylight_boost(),
        dot(pj, vec3(1.0))
    );
}}
"#
    );

    let wgsl_lib = load_pack_wgsl(&[
        "shared/constants.wgsl",
        "shared/options.wgsl",
        "shared/math.wgsl",
        "shared/color.wgsl",
        "shared/noise.wgsl",
        "shared/space.wgsl",
        "shared/time_weather.wgsl",
        "sky/atmosphere.wgsl",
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
    let day_t = inp.z;
    let rain = inp.w;
    let sun_d = vec3<f32>(0.0, inp.y, sqrt(max0(1.0 - inp.y * inp.y)));
    let light_d = select(-sun_d, sun_d, day_t < 0.5);
    let moon_br = compute_moon_phase_brightness(3u, true);
    let ms = atmosphere_mie_phase_sun(inp.x, effective_sun_angular_radius());
    let mm = atmosphere_mie_phase_moon(inp.x, 3u, effective_moon_angular_radius());
    let lc = get_overworld_light_color(
        light_d, sun_d, day_t, 0.2, 0.3, 0.6, rain, moon_br, 1.0, 1.0, true
    );
    let wc = get_weather_color(sun_d.y, 0.25, 0.1);
    let pj = purkinje_shift(
        vec3<f32>(0.02, 0.03, 0.05) + 0.05 * abs(inp.xyz),
        vec2<f32>(0.0, 1.0),
        sun_d.y,
        1.0,
        true
    );
    out_buf[i] = vec4<f32>(
        dot(ms + mm, vec3<f32>(1.0)),
        dot(lc, vec3<f32>(1.0)),
        dot(wc, vec3<f32>(1.0)) + get_skylight_boost(sun_d.y),
        dot(pj, vec3<f32>(1.0))
    );
}}
"#
    );

    let g = runner.run_glsl(&glsl, &[], &inputs).expect("GLSL mie/light/purkinje");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL mie/light/purkinje");
    assert_parity("sky/mie+light+purkinje", &g, &w, 5e-5, 16);
}

#[test]
fn probe_tonemap_lottes_and_grading() {
    let runner = GpuParityRunner::new().expect("Vulkan GPU required");
    let Some(color_glsl) = load_photon_glsl_verbatim(&["include/utility/color.glsl"]) else {
        eprintln!("[Parity] skipping probe_tonemap_lottes_and_grading (PHOTON_DIR not set)");
        return;
    };

    let n = 4096usize;
    let inputs: Vec<Vec4f> = (0..n)
        .map(|i| {
            let t = (i as f32 + 0.5) / (n as f32);
            // Cover SDR through strong HDR sky radiances (0.001 .. 15.0)
            let scale = (t * 14.0 - 7.0).exp2();
            Vec4f::new(
                scale * (0.1 + 0.9 * (t * 17.3).sin().abs()),
                scale * (0.1 + 0.9 * (t * 29.1).cos().abs()),
                scale * (0.1 + 0.9 * (t * 43.7).sin().abs()),
                t,
            )
        })
        .collect();

    let glsl = format!(
        r#"{GLSL_COMMON_HEADER}
{color_glsl}
vec3 tonemap_lottes(vec3 rgb) {{
    const vec3 a = vec3(1.5);
    const vec3 d = vec3(0.91);
    const vec3 hdr_max = vec3(8.0);
    const vec3 mid_in = vec3(0.26);
    const vec3 mid_out = vec3(0.32);
    const vec3 b = (-pow(mid_in, a) + pow(hdr_max, a) * mid_out)
        / ((pow(hdr_max, a * d) - pow(mid_in, a * d)) * mid_out);
    const vec3 c = (pow(hdr_max, a * d) * pow(mid_in, a)
                    - pow(hdr_max, a) * pow(mid_in, a * d) * mid_out)
        / ((pow(hdr_max, a * d) - pow(mid_in, a * d)) * mid_out);
    return pow(rgb, a) / (pow(rgb, a * d) * b + c);
}}
vec3 gain(vec3 x, float k) {{
    vec3 a = 0.5 * pow(2.0 * mix(x, 1.0 - x, step(0.5, x)), vec3(k));
    return mix(a, 1.0 - a, step(0.5, x));
}}
vec3 grade_input(vec3 rgb) {{
    rgb *= 0.83;
    const float log_midpoint = log2(0.18);
    rgb = log2(rgb + eps);
    rgb = 1.00 * (rgb - log_midpoint) + log_midpoint;
    rgb = max0(exp2(rgb) - eps);
    float lum = dot(rgb, luminance_weights);
    return max0(mix(vec3(lum), rgb, 0.98));
}}
vec3 grade_output(vec3 rgb) {{
    rgb = sqrt(rgb);
    vec3 hsl = rgb_to_hsl(rgb);
    float teal = isolate_hue(hsl, 210.0, 20.0);
    hsl.y *= 1.0 + 0.10 * teal;
    rgb = hsl_to_rgb(hsl);
    rgb = gain(rgb, 1.05);
    return sqr(rgb);
}}
void main() {{
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec3 c = in_buf.data[i].rgb * rec709_to_rec2020;
    c = grade_input(c);
    c = tonemap_lottes(c);
    c = clamp01(c * rec2020_to_rec709);
    c = grade_output(c);
    out_buf.data[i] = vec4(c, 1.0);
}}
"#
    );

    let wgsl_lib = load_pack_wgsl(&[
        "shared/constants.wgsl",
        "shared/options.wgsl",
        "shared/math.wgsl",
        "shared/color.wgsl",
        "tonemap/tonemap_stage.wgsl",
    ]);
    // Strip the TonemapInput stage entry so we call the exact helper functions directly
    let wgsl_body = wgsl_lib
        .split("fn tonemap(input: TonemapInput)")
        .next()
        .expect("tonemap entry present");
    let wgsl = format!(
        r#"{wgsl_body}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&in_buf)) {{ return; }}
    var c = rec709_to_working(max0_3(in_buf[i].rgb));
    c = grade_input(c);
    c = tonemap_lottes(c);
    c = clamp01_3(working_to_rec709(c));
    c = grade_output(c);
    out_buf[i] = vec4<f32>(c, 1.0);
}}
"#
    );

    let g = runner.run_glsl(&glsl, &[], &inputs).expect("GLSL tonemap");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL tonemap");
    assert_parity("tonemap/lottes+grading", &g, &w, 2e-5, 16);
}

#[test]
fn probe_scattering_lut_trilinear_vs_photon_dat() {
    let Some(photon_dir) = photon_shaders_dir() else {
        eprintln!("[Parity] skipping probe_scattering_lut_trilinear_vs_photon_dat (PHOTON_DIR not set)");
        return;
    };
    let dat_path = photon_dir.join("image").join("atmosphere").join("scattering.dat");
    let raw = std::fs::read(&dat_path).expect("read scattering.dat");
    assert_eq!(raw.len(), 32 * 64 * 32 * 3 * 2);

    // Decode exact IEEE-754 f16 into flat Vec<[f32; 4]> matching scattering_buf layout (x + y*32 + z*2048)
    let mut lut = vec![Vec4f::default(); 32 * 64 * 32];
    let f16_to_f32 = |h: u16| -> f32 {
        let h = h as u32;
        let sign = (h & 0x8000) << 16;
        let exp = (h >> 10) & 0x1f;
        let mant = h & 0x03ff;
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let val = (mant as f32) * 5.960464477539063e-8_f32;
            return if sign != 0 { -val } else { val };
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
        }
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    };

    for z in 0..32usize {
        for y in 0..64usize {
            for x in 0..32usize {
                let idx = x + y * 32 + z * 2048;
                let off = idx * 6;
                let r = f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                let g = f16_to_f32(u16::from_le_bytes([raw[off + 2], raw[off + 3]]));
                let b = f16_to_f32(u16::from_le_bytes([raw[off + 4], raw[off + 5]]));
                lut[idx] = Vec4f::new(r, g, b, 1.0);
            }
        }
    }

    // Reference CPU trilinear interpolation in f64 vs WGSL `sample_scattering_buf`
    let n = 4096usize;
    let queries: Vec<Vec4f> = (0..n)
        .map(|i| {
            let t = (i as f32 + 0.5) / (n as f32);
            Vec4f::new(
                (t * 7.13).fract(),
                (t * 13.37).fract(),
                (t * 29.71).fract(),
                0.0,
            )
        })
        .collect();

    let cpu_ref: Vec<Vec4f> = queries
        .iter()
        .map(|q| {
            let dims = [32.0f64, 64.0, 32.0];
            let mut pos = [0.0f64; 3];
            let mut p0 = [0usize; 3];
            let mut p1 = [0usize; 3];
            let mut f = [0.0f64; 3];
            for k in 0..3 {
                let p = (q.v[k] as f64 * dims[k] - 0.5).clamp(0.0, dims[k] - 1.0);
                pos[k] = p;
                p0[k] = p.floor() as usize;
                p1[k] = (p0[k] + 1).min(dims[k] as usize - 1);
                f[k] = p - (p0[k] as f64);
            }
            let at = |x: usize, y: usize, z: usize, c: usize| -> f64 {
                lut[x + y * 32 + z * 2048].v[c] as f64
            };
            let mut res = [0.0f32; 4];
            for c in 0..3 {
                let c00 = at(p0[0], p0[1], p0[2], c) * (1.0 - f[0]) + at(p1[0], p0[1], p0[2], c) * f[0];
                let c10 = at(p0[0], p1[1], p0[2], c) * (1.0 - f[0]) + at(p1[0], p1[1], p0[2], c) * f[0];
                let c01 = at(p0[0], p0[1], p1[2], c) * (1.0 - f[0]) + at(p1[0], p0[1], p1[2], c) * f[0];
                let c11 = at(p0[0], p1[1], p1[2], c) * (1.0 - f[0]) + at(p1[0], p1[1], p1[2], c) * f[0];
                let c0 = c00 * (1.0 - f[1]) + c10 * f[1];
                let c1 = c01 * (1.0 - f[1]) + c11 * f[1];
                res[c] = (c0 * (1.0 - f[2]) + c1 * f[2]) as f32;
            }
            Vec4f::new(res[0], res[1], res[2], 1.0)
        })
        .collect();

    // Pack queries followed by LUT into one input buffer for WGSL `sample_scattering_buf`
    let mut combined = Vec::with_capacity(n + lut.len());
    combined.extend_from_slice(&queries);
    combined.extend_from_slice(&lut);

    let wgsl_space = load_pack_wgsl(&["shared/constants.wgsl", "shared/math.wgsl", "shared/space.wgsl"]);
    let wgsl = format!(
        r#"{wgsl_space}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
const N_QUERIES: u32 = {n}u;
fn sample_lut(uv: vec3<f32>) -> vec3<f32> {{
    let dims = vec3<f32>(32.0, 64.0, 32.0);
    let pos = clamp(uv * dims - vec3<f32>(0.5), vec3<f32>(0.0), dims - vec3<f32>(1.0));
    let p0 = vec3<u32>(floor(pos));
    let p1 = min(p0 + vec3<u32>(1u), vec3<u32>(31u, 63u, 31u));
    let f = fract(pos);
    let c000 = in_buf[N_QUERIES + scattering_lut_index(p0.x, p0.y, p0.z)].rgb;
    let c100 = in_buf[N_QUERIES + scattering_lut_index(p1.x, p0.y, p0.z)].rgb;
    let c010 = in_buf[N_QUERIES + scattering_lut_index(p0.x, p1.y, p0.z)].rgb;
    let c110 = in_buf[N_QUERIES + scattering_lut_index(p1.x, p1.y, p0.z)].rgb;
    let c001 = in_buf[N_QUERIES + scattering_lut_index(p0.x, p0.y, p1.z)].rgb;
    let c101 = in_buf[N_QUERIES + scattering_lut_index(p1.x, p0.y, p1.z)].rgb;
    let c011 = in_buf[N_QUERIES + scattering_lut_index(p0.x, p1.y, p1.z)].rgb;
    let c111 = in_buf[N_QUERIES + scattering_lut_index(p1.x, p1.y, p1.z)].rgb;
    let c00 = mix(c000, c100, f.x);
    let c10 = mix(c010, c110, f.x);
    let c01 = mix(c001, c101, f.x);
    let c11 = mix(c011, c111, f.x);
    let c0 = mix(c00, c10, f.y);
    let c1 = mix(c01, c11, f.y);
    return mix(c0, c1, f.z);
}}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= N_QUERIES) {{ return; }}
    let uv = in_buf[i].xyz;
    out_buf[i] = vec4<f32>(sample_lut(uv), 1.0);
}}
"#
    );

    let runner = GpuParityRunner::new().expect("Vulkan GPU required");
    let gpu_all = runner.run_wgsl(&wgsl, &combined).expect("WGSL scattering LUT");
    assert_parity("sky/scattering_lut_trilinear", &cpu_ref, &gpu_all[..n], 1e-6, 4);
}
