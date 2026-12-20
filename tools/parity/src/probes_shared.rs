//! Direct GPU differential probes comparing RPhoton's real `pack/shaders/shared/*.wgsl`
//! files against upstream Photon GLSL formulas on the exact same Vulkan GPU device.

use std::path::{Path, PathBuf};

use crate::{GpuParityRunner, Vec4f, compare_outputs};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("tools/parity sits 2 levels below repo root")
        .to_path_buf()
}

fn load_shared_wgsl(files: &[&str]) -> String {
    let base = repo_root().join("pack").join("shaders").join("shared");
    let mut out = String::new();
    for f in files {
        let p = base.join(f);
        let src = std::fs::read_to_string(&p)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", p.display()));
        out.push_str(&src);
        out.push('\n');
    }
    out
}

/// Optional upstream Photon shaders directory when `PHOTON_DIR` env var is set.
fn photon_shaders_dir() -> Option<PathBuf> {
    let raw = std::env::var("PHOTON_DIR").ok()?;
    let p = PathBuf::from(raw).join("shaders");
    p.is_dir().then_some(p)
}

/// Strip leading `/` in `#include "/include/..."` and resolve Photon include tree into one GLSL chunk
/// when `PHOTON_DIR` is available, so probes compile upstream Photon files verbatim.
fn load_photon_glsl_verbatim(rel_paths: &[&str]) -> Option<String> {
    let root = photon_shaders_dir()?;
    let mut out = String::new();
    for rel in rel_paths {
        let p = root.join(rel);
        let txt = std::fs::read_to_string(&p).ok()?;
        for line in txt.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("#include ") || trimmed.starts_with("#define f16") {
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
        "[Parity] {name:<28} n={} max_abs={:.3e} mean_abs={:.3e} max_ulp={} non_finite={}",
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

#[test]
fn probe_shared_math_and_phases() {
    let runner = GpuParityRunner::new().expect("Vulkan GPU required");
    let n = 4096usize;
    let inputs: Vec<Vec4f> = (0..n)
        .map(|i| {
            let t = (i as f32 + 0.5) / (n as f32);
            Vec4f::new(
                t * 1.98 - 0.99,                // nu in [-0.99, 0.99]
                0.05 + 0.85 * ((t * 13.7).sin().abs()), // g / param
                (t * 7.3).cos() * 0.95,         // mu / extra
                t,                              // unit t
            )
        })
        .collect();

    let photon_preamble = load_photon_glsl_verbatim(&[
        "include/utility/fast_math.glsl",
        "include/utility/geometry.glsl",
        "include/utility/phase_functions.glsl",
        "include/utility/slerp.glsl",
    ]);

    let glsl_body = if let Some(verbatim) = photon_preamble {
        format!(
            r#"#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer InBuf {{ vec4 data[]; }} in_buf;
layout(set = 0, binding = 1) buffer OutBuf {{ vec4 data[]; }} out_buf;
const float eps = 1e-6;
const float pi = acos(-1.0);
const float tau = 2.0 * pi;
#define rcp(x) (1.0 / (x))
#define clamp01(x) clamp(x, 0.0, 1.0)
#define max0(x) max(x, 0.0)
float sqr(float x) {{ return x * x; }}
float cube(float x) {{ return x * x * x; }}
float cubic_smooth(float x) {{ return sqr(x) * (3.0 - 2.0 * x); }}
float quintic_smooth(float x) {{ return cube(x) * (x * (x * 6.0 - 15.0) + 10.0); }}
float length_squared(vec2 v) {{ return dot(v, v); }}
float length_squared(vec3 v) {{ return dot(v, v); }}
{verbatim}
void main() {{
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec4 x = in_buf.data[i];
    float a = fast_acos(x.x) + cubic_smooth(x.w) + quintic_smooth(x.w);
    vec3 rlh = rayleigh_phase(x.x);
    float p = henyey_greenstein_phase(x.x, x.y) + cornette_shanks_phase(x.x, x.y)
            + klein_nishina_phase(x.x, 10.0 + 40.0 * x.y)
            + nvidia_phase(x.x, x.y, 0.5)
            + bilambertian_plate_phase(x.x, 0.35);
    vec2 sh = intersect_spherical_shell(x.z, 6371.0 + 5.0 * x.w, 6371.0, 6481.0);
    vec3 sl = slerp(normalize(vec3(x.x, 0.6, x.z)), normalize(vec3(-x.z, 0.8, x.x)), x.w);
    out_buf.data[i] = vec4(a, dot(rlh, vec3(1.0)) + p, sh.x + sh.y * 0.001, sl.x + sl.y + sl.z);
}}"#
        )
    } else {
        r#"#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer InBuf { vec4 data[]; } in_buf;
layout(set = 0, binding = 1) buffer OutBuf { vec4 data[]; } out_buf;
const float eps = 1e-6;
const float pi = acos(-1.0);
const float tau = 2.0 * pi;
const float isotropic_phase = 0.25 / pi;
float sqr(float x) { return x * x; }
float cube(float x) { return x * x * x; }
float pow1d5(float x) { return x * sqrt(max(x, 0.0)); }
float cubic_smooth(float x) { return sqr(x) * (3.0 - 2.0 * x); }
float quintic_smooth(float x) { return cube(x) * (x * (x * 6.0 - 15.0) + 10.0); }
float fast_acos(float x) {
    float res = (0.0464619 * abs(x) - 0.201877) * abs(x) + 1.57018;
    res *= sqrt(1.0 - abs(x));
    return x >= 0.0 ? res : pi - res;
}
vec3 rayleigh_phase(float nu) {
    vec3 dep = vec3(2.786, 2.842, 2.899) * 1e-2;
    vec3 gam = dep / (2.0 - dep);
    vec3 k = 3.0 / (16.0 * pi * (1.0 + 2.0 * gam));
    return k * ((1.0 + 3.0 * gam) + (1.0 - gam) * nu * nu);
}
float hg(float nu, float g) { float gg = g * g; return (isotropic_phase - isotropic_phase * gg) / pow1d5(1.0 + gg - 2.0 * g * nu); }
float cs(float nu, float g) { float gg = g * g; return 1.5 * (1.0 - gg) / (2.0 + gg) * (1.0 + nu * nu) / pow1d5(1.0 + gg - 2.0 * g * nu) * isotropic_phase; }
float kn(float nu, float e) { return e / (tau * (e - e * nu + 1.0) * log(2.0 * e + 1.0)); }
float nv(float nu, float g, float a) { float gg = g * g; return ((1.0 - gg) * (1.0 + a * nu * nu)) / (pi * pow1d5(1.0 + gg - 2.0 * g * nu) * 4.0 * (1.0 + (a * (1.0 + 2.0 * gg)) / 3.0)); }
float bl(float nu, float kd) { return 2.0 * (-pi * nu * kd + sqrt(clamp(1.0 - nu * nu, 0.0, 1.0)) + nu * fast_acos(-nu)) / (3.0 * pi * pi); }
vec2 isphere(float mu, float r, float sr) {
    float d = r * r * (mu * mu - 1.0) + sr * sr;
    if (d < 0.0) return vec2(-1.0);
    d = sqrt(d);
    return -r * mu + vec2(-d, d);
}
vec2 ishell(float mu, float r, float ir, float or_) {
    vec2 id = isphere(mu, r, ir), od = isphere(mu, r, or_);
    bool ih = id.y >= 0.0, oh = od.y >= 0.0;
    if (!oh) return vec2(-1.0);
    return vec2(ih && id.x < 0.0 ? id.y : max(od.x, 0.0), ih && id.x > 0.0 ? id.x : od.y);
}
vec3 slerp_fn(vec3 v0, vec3 v1, float t) {
    float ct = dot(v0, v1);
    if (ct > 0.999) return v0;
    float th = fast_acos(ct);
    float rs = 1.0 / sin(th);
    return v0 * (rs * sin((1.0 - t) * th)) + v1 * (rs * sin(t * th));
}
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec4 x = in_buf.data[i];
    float a = fast_acos(x.x) + cubic_smooth(x.w) + quintic_smooth(x.w);
    vec3 rlh = rayleigh_phase(x.x);
    float p = hg(x.x, x.y) + cs(x.x, x.y) + kn(x.x, 10.0 + 40.0 * x.y) + nv(x.x, x.y, 0.5) + bl(x.x, 0.35);
    vec2 sh = ishell(x.z, 6371.0 + 5.0 * x.w, 6371.0, 6481.0);
    vec3 sl = slerp_fn(normalize(vec3(x.x, 0.6, x.z)), normalize(vec3(-x.z, 0.8, x.x)), x.w);
    out_buf.data[i] = vec4(a, dot(rlh, vec3(1.0)) + p, sh.x + sh.y * 0.001, sl.x + sl.y + sl.z);
}"#
        .to_string()
    };

    let shared = load_shared_wgsl(&["constants.wgsl", "math.wgsl"]);
    let wgsl = format!(
        r#"{shared}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if i >= arrayLength(&in_buf) {{ return; }}
    let x = in_buf[i];
    let a = fast_acos(x.x) + cubic_smooth(x.w) + quintic_smooth(x.w);
    let rlh = rayleigh_phase(x.x);
    let p = henyey_greenstein_phase(x.x, x.y) + cornette_shanks_phase(x.x, x.y)
          + klein_nishina_phase(x.x, 10.0 + 40.0 * x.y)
          + nvidia_phase(x.x, x.y, 0.5)
          + bilambertian_plate_phase(x.x, 0.35);
    let sh = intersect_spherical_shell_mu(x.z, 6371.0 + 5.0 * x.w, 6371.0, 6481.0);
    let sl = slerp(normalize(vec3<f32>(x.x, 0.6, x.z)), normalize(vec3<f32>(-x.z, 0.8, x.x)), x.w);
    out_buf[i] = vec4<f32>(a, dot(rlh, vec3<f32>(1.0)) + p, sh.x + sh.y * 0.001, sl.x + sl.y + sl.z);
}}"#
    );

    let g = runner.run_glsl(&glsl_body, &[], &inputs).expect("GLSL math probe");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL math probe");
    assert_parity("shared/math+phases", &g, &w, 1e-4, 16);
}

#[test]
fn probe_shared_color_transforms() {
    let runner = GpuParityRunner::new().expect("Vulkan GPU required");
    let n = 4096usize;
    let inputs: Vec<Vec4f> = (0..n)
        .map(|i| {
            let t = (i as f32 + 0.5) / (n as f32);
            Vec4f::new(
                (t * 17.3).sin().abs(),
                (t * 29.1 + 0.7).cos().abs(),
                (t * 43.7 + 1.3).sin().abs(),
                2000.0 + 10000.0 * t, // blackbody temperature K
            )
        })
        .collect();

    let photon_color = load_photon_glsl_verbatim(&["include/utility/color.glsl"]);
    let glsl = if let Some(verbatim) = photon_color {
        format!(
            r#"#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer InBuf {{ vec4 data[]; }} in_buf;
layout(set = 0, binding = 1) buffer OutBuf {{ vec4 data[]; }} out_buf;
#define rcp(x) (1.0 / (x))
#define clamp01(x) clamp(x, 0.0, 1.0)
float sqr(float x) {{ return x * x; }}
float cube(float x) {{ return x * x * x; }}
float cubic_smooth(float x) {{ return sqr(x) * (3.0 - 2.0 * x); }}
float min_of(vec3 v) {{ return min(v.x, min(v.y, v.z)); }}
float pulse(float x, float c, float w) {{ x = abs(x - c) / w; return x > 1.0 ? 0.0 : 1.0 - cubic_smooth(x); }}
float pulse(float x, float c, float w, float p) {{ x = fract((x - c + 0.5 * p) / p) * p - 0.5 * p; return pulse(x, 0.0, w); }}
{verbatim}
void main() {{
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec4 x = in_buf.data[i];
    vec3 c2020 = from_srgb(x.rgb);
    vec3 c709 = c2020 * rec2020_to_rec709;
    vec3 eotf = srgb_eotf(srgb_eotf_inv(x.rgb));
    vec3 hsl_rt = hsl_to_rgb(rgb_to_hsl(x.rgb));
    vec3 ycocg_rt = ycocg_to_rgb(rgb_to_ycocg(x.rgb));
    vec3 bb = blackbody(x.w);
    float iso = isolate_hue(rgb_to_hsl(x.rgb), 180.0, 45.0);
    out_buf.data[i] = vec4(c709.r + eotf.r, c2020.g + hsl_rt.g, ycocg_rt.b + bb.r, bb.b + iso);
}}"#
        )
    } else {
        r#"#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer InBuf { vec4 data[]; } in_buf;
layout(set = 0, binding = 1) buffer OutBuf { vec4 data[]; } out_buf;
const mat3 xyz_to_rec709 = mat3(3.2406,-1.5372,-0.4986,-0.9689,1.8758,0.0415,0.0557,-0.2040,1.0570);
const mat3 rec709_to_xyz = mat3(0.4124,0.3576,0.1805,0.2126,0.7152,0.0722,0.0193,0.1192,0.9505);
const mat3 xyz_to_rec2020 = mat3(1.7166084,-0.3556621,-0.2533601,-0.6666829,1.6164776,0.0157685,0.0176422,-0.0427763,0.94222867);
const mat3 rec2020_to_xyz = mat3(0.6369736,0.1446172,0.1688585,0.2627066,0.6779996,0.0592938,0.0,0.0280728,1.0608437);
const mat3 rec709_to_rec2020 = rec709_to_xyz * xyz_to_rec2020;
const mat3 rec2020_to_rec709 = rec2020_to_xyz * xyz_to_rec709;
vec3 srgb_eotf(vec3 l) { return 1.14374 * (-0.126893 * l + sqrt(l)); }
vec3 srgb_eotf_inv(vec3 s) { return s * (s * (s * 0.305306011 + 0.682171111) + 0.012522878); }
vec3 rgb_to_hsl(vec3 c) {
    vec4 K = vec4(0.0, -1.0/3.0, 2.0/3.0, -1.0);
    vec4 p = mix(vec4(c.bg, K.wz), vec4(c.gb, K.xy), step(c.b, c.g));
    vec4 q = mix(vec4(p.xyw, c.r), vec4(c.r, p.yzx), step(p.x, c.r));
    float d = q.x - min(q.w, q.y);
    return vec3(abs(q.z + (q.w - q.y) / (6.0 * d + 1e-6)), d / (q.x + 1e-6), q.x);
}
vec3 hsl_to_rgb(vec3 c) {
    vec4 K = vec4(1.0, 2.0/3.0, 1.0/3.0, 3.0);
    c.yz = clamp(c.yz, 0.0, 1.0);
    vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
    return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
}
vec3 rgb_to_ycocg(vec3 rgb) { return rgb * mat3(0.25,0.5,0.25,0.5,0.0,-0.5,-0.25,0.5,-0.25); }
vec3 ycocg_to_rgb(vec3 y) { float t = y.x - y.z; return vec3(t + y.y, y.x + y.z, t - y.y); }
vec3 blackbody(float temp) {
    vec3 l = vec3(660.0, 550.0, 440.0);
    vec3 l2 = l * l; vec3 l5 = l2 * l2 * l;
    float h = 6.63e-16, k = 1.38e-5, c = 3.0e17;
    vec3 a = l5 / (2.0 * h * c * c);
    vec3 b = (h * c) / (k * l);
    vec3 rgb = a * exp(b / temp) - a;
    return min(rgb.x, min(rgb.y, rgb.z)) / rgb;
}
float pulse_p(float x, float c, float w, float p) {
    x = fract((x - c + 0.5 * p) / p) * p - 0.5 * p;
    x = abs(x) / w;
    return x > 1.0 ? 0.0 : 1.0 - x * x * (3.0 - 2.0 * x);
}
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec4 x = in_buf.data[i];
    vec3 c2020 = pow(x.rgb, vec3(2.2)) * rec709_to_rec2020;
    vec3 c709 = c2020 * rec2020_to_rec709;
    vec3 eotf = srgb_eotf(srgb_eotf_inv(x.rgb));
    vec3 hsl_rt = hsl_to_rgb(rgb_to_hsl(x.rgb));
    vec3 ycocg_rt = ycocg_to_rgb(rgb_to_ycocg(x.rgb));
    vec3 bb = blackbody(x.w);
    vec3 h = rgb_to_hsl(x.rgb);
    float iso = (h.y < 1e-2 || h.z < 1e-2) ? 0.0 : pulse_p(h.x * 360.0, 180.0, 45.0, 360.0);
    out_buf.data[i] = vec4(c709.r + eotf.r, c2020.g + hsl_rt.g, ycocg_rt.b + bb.r, bb.b + iso);
}"#
        .to_string()
    };

    let shared = load_shared_wgsl(&["constants.wgsl", "math.wgsl", "color.wgsl"]);
    let wgsl = format!(
        r#"{shared}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if i >= arrayLength(&in_buf) {{ return; }}
    let x = in_buf[i];
    let c2020 = from_srgb(x.rgb);
    let c709 = working_to_rec709(c2020);
    let eotf = srgb_eotf(srgb_eotf_inv(x.rgb));
    let hsl_rt = hsl_to_rgb(rgb_to_hsl(x.rgb));
    let ycocg_rt = ycocg_to_rgb(rgb_to_ycocg(x.rgb));
    let bb = blackbody(x.w);
    let iso = isolate_hue(rgb_to_hsl(x.rgb), 180.0, 45.0);
    out_buf[i] = vec4<f32>(c709.r + eotf.r, c2020.g + hsl_rt.g, ycocg_rt.b + bb.r, bb.b + iso);
}}"#
    );

    let g = runner.run_glsl(&glsl, &[], &inputs).expect("GLSL color probe");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL color probe");
    assert_parity("shared/color", &g, &w, 1e-5, 8);
}

#[test]
fn probe_shared_noise_and_dither() {
    let runner = GpuParityRunner::new().expect("Vulkan GPU required");
    let n = 4096usize;
    let inputs: Vec<Vec4f> = (0..n)
        .map(|i| Vec4f::new(i as f32 * 0.37, (i % 128) as f32, (i / 128) as f32, i as f32))
        .collect();

    let glsl = r#"#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer InBuf { vec4 data[]; } in_buf;
layout(set = 0, binding = 1) buffer OutBuf { vec4 data[]; } out_buf;
const float phi1 = 1.6180339887;
const float phi2 = 1.3247179572;
uint lowbias32(uint x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16; return x;
}
float hash1(float p) { p = fract(p * .1031); p *= p + 33.33; p *= p + p; return fract(p); }
float noise_1d(float x) { float i = trunc(x); float f = x - i; f = f * f * (3.0 - 2.0 * f); return mix(hash1(i), hash1(i + 1.0), f); }
float bayer2(vec2 a) { a = floor(a); return fract(dot(a, vec2(0.5, a.y * 0.75))); }
float bayer4(vec2 a) { return 0.25 * bayer2(0.5 * a) + bayer2(a); }
float bayer8(vec2 a) { return 0.25 * bayer4(0.5 * a) + bayer2(a); }
float bayer16(vec2 a) { return 0.25 * bayer8(0.5 * a) + bayer2(a); }
float bayer32(vec2 a) { return 0.25 * bayer16(0.5 * a) + bayer2(a); }
float ign(vec2 p) { return fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y)); }
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec4 x = in_buf.data[i];
    float n1 = noise_1d(x.x + 46.618);
    const float alpha1 = 1.0 / phi1;
    const vec2 alpha2 = 1.0 / vec2(phi2, phi2 * phi2);
    int n_mod = int(i & 255u);
    float r1v = fract(0.5 + n_mod * alpha1);
    vec2 r2v = fract(vec2(0.5) + n_mod * alpha2);
    float lb = float(lowbias32(i + 1u)) / float(0xffffffffu);
    out_buf.data[i] = vec4(n1, r1v + r2v.x + r2v.y, bayer32(x.yz) + ign(x.yz), lb);
}"#;

    let shared = load_shared_wgsl(&["constants.wgsl", "math.wgsl", "noise.wgsl"]);
    let wgsl = format!(
        r#"{shared}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if i >= arrayLength(&in_buf) {{ return; }}
    let x = in_buf[i];
    let n1 = noise_1d(x.x + 46.618);
    let n_mod = i32(i & 255u);
    let r1v = r1(n_mod);
    let r2v = r2(n_mod);
    let lb = f32(lowbias32(i + 1u)) / f32(0xffffffffu);
    out_buf[i] = vec4<f32>(n1, r1v + r2v.x + r2v.y, bayer32(x.yz) + interleaved_gradient_noise(x.yz), lb);
}}"#
    );

    let g = runner.run_glsl(glsl, &[], &inputs).expect("GLSL noise probe");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL noise probe");
    assert_parity("shared/noise+dither", &g, &w, 1e-5, 8);
}

#[test]
fn probe_shared_f16_unpack_all_65536_values_bit_exact() {
    let runner = GpuParityRunner::new().expect("Vulkan GPU required");
    // Test every finite IEEE-754 half-float (exponent 0..30, both signs = 63,488 values)
    let mut inputs = Vec::with_capacity(63488);
    for h in 0u32..65536u32 {
        let exp = (h >> 10) & 0x1f;
        if exp == 31 {
            continue; // skip Inf/NaN so finite comparison checks every numeric half
        }
        let lo = (h & 0xff) as f32 / 255.0;
        let hi = ((h >> 8) & 0xff) as f32 / 255.0;
        inputs.push(Vec4f::new(lo, hi, f32::from_bits(h), 0.0));
    }

    let glsl = r#"#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer InBuf { vec4 data[]; } in_buf;
layout(set = 0, binding = 1) buffer OutBuf { vec4 data[]; } out_buf;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    uint h = floatBitsToUint(in_buf.data[i].z);
    float val = unpackHalf2x16(h).x;
    out_buf.data[i] = vec4(val, 0.0, 0.0, 0.0);
}"#;

    let shared = load_shared_wgsl(&["constants.wgsl", "math.wgsl", "space.wgsl"]);
    let wgsl = format!(
        r#"{shared}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if i >= arrayLength(&in_buf) {{ return; }}
    let x = in_buf[i];
    let rgb = unpack_scattering_f16_pair(vec4<f32>(x.x, x.y, 0.0, 0.0), vec4<f32>(0.0, 0.0, 0.0, 1.0));
    out_buf[i] = vec4<f32>(rgb.x, 0.0, 0.0, 0.0);
}}"#
    );

    let g = runner.run_glsl(glsl, &[], &inputs).expect("GLSL f16 probe");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL f16 probe");
    assert_parity("shared/f16_unpack_all_63488", &g, &w, 0.0, 0);
}

#[test]
fn probe_shared_time_and_weather() {
    let runner = GpuParityRunner::new().expect("Vulkan GPU required");
    let n = 4096usize;
    let inputs: Vec<Vec4f> = (0..n)
        .map(|i| {
            let t = (i as f32 + 0.5) / (n as f32);
            let angle = t * std::f32::consts::TAU;
            Vec4f::new(
                angle.cos(),        // sun_dir.x
                angle.sin(),        // sun_dir.y
                t,                  // day_time [0..1)
                (t * 5.0).fract(),  // wetness
            )
        })
        .collect();

    let glsl = r#"#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer InBuf { vec4 data[]; } in_buf;
layout(set = 0, binding = 1) buffer OutBuf { vec4 data[]; } out_buf;
const float golden_ratio = 0.5 + 0.5 * sqrt(5.0);
float sqr(float x) { return x * x; }
float cubic_smooth(float x) { return sqr(x) * (3.0 - 2.0 * x); }
float hash1(float p) { p = fract(p * .1031); p *= p + 33.33; p *= p + p; return fract(p); }
float noise_1d(float x) { float i = trunc(x); float f = x - i; f = cubic_smooth(f); return mix(hash1(i), hash1(i + 1.0), f); }
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec4 x = in_buf.data[i];
    vec3 sun_dir = normalize(vec3(x.x, x.y, 0.35));
    float sy = sun_dir.y;
    float me_fade = sy < 0.18 ? 0.37 + 1.2 * max(0.0, -sy) : 1.7;
    float me_weight = pow(clamp(1.0 - me_fade * abs(sy - 0.18), 0.0, 1.0), 2.0);
    float t_sunrise = (sun_dir.x > 0.0 ? 1.0 : 0.0) * me_weight;
    float t_noon = (sy > 0.0 ? 1.0 : 0.0) * (1.0 - me_weight);
    float t_midnight = (sy < 0.0 ? 1.0 : 0.0) * (1.0 - me_weight);
    float t_sunset = (sun_dir.x < 0.0 ? 1.0 : 0.0) * me_weight;
    float world_age = (float(i % 128u) * 24000.0 + x.z * 24000.0) / 20.0;
    float temp = mix(0.0, 1.0, noise_1d(world_age * (0.37 * golden_ratio / 600.0) + 2.5));
    temp -= 0.2 * t_sunrise + 0.2 * t_midnight;
    temp *= 1.0 + (0.6 - 0.6) * 0.1;
    float hum = mix(0.2, 0.8, noise_1d(world_age * (0.37 * golden_ratio / 600.0) + 46.618));
    hum *= 1.0 + (-0.2 + 0.2) * 0.1;
    hum += x.w;
    float wind = mix(0.0, 1.0, noise_1d(world_age * (0.5 * golden_ratio / 600.0) + 83.236)) + 0.33 * x.w;
    out_buf.data[i] = vec4(t_sunrise + t_sunset * 2.0, t_noon + t_midnight * 2.0, clamp(temp, 0.0, 1.0), clamp(hum, 0.0, 1.0) + clamp(wind, 0.0, 1.0));
}"#;

    let shared = load_shared_wgsl(&["constants.wgsl", "math.wgsl", "noise.wgsl", "time_weather.wgsl"]);
    let wgsl = format!(
        r#"{shared}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if i >= arrayLength(&in_buf) {{ return; }}
    let x = in_buf[i];
    let sun_dir = normalize(vec3<f32>(x.x, x.y, 0.35));
    let ts = compute_time_state(sun_dir, i % 128u, x.z);
    let w = compute_weather(ts.world_age, ts.sunrise, ts.midnight, x.w, 0.6, -0.2, true, true, 0.0, 0.0, 0.0);
    out_buf[i] = vec4<f32>(ts.sunrise + ts.sunset * 2.0, ts.noon + ts.midnight * 2.0, w.temperature, w.humidity + w.wind);
}}"#
    );

    let g = runner.run_glsl(glsl, &[], &inputs).expect("GLSL weather probe");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL weather probe");
    assert_parity("shared/time+weather", &g, &w, 1e-5, 8);
}

#[test]
fn probe_biome_classification_and_ao_meta() {
    let runner = GpuParityRunner::new().expect("wgpu parity runner");
    // Each vec4 = (temperature, downfall, precipitation_f, sky_r_over_b)
    let inputs: Vec<Vec4f> = [
        [0.80, 0.90, 1.0, 0.20], // 0: swamp / mangrove_swamp (blue sky #78a7ff)
        [0.95, 0.90, 1.0, 0.20], // 1: jungle / bamboo_jungle
        [0.95, 0.80, 1.0, 0.20], // 2: sparse_jungle
        [0.90, 1.00, 1.0, 0.20], // 3: mushroom_fields -> temperate
        [0.70, 0.80, 1.0, 1.00], // 4: pale_garden (grey sky #b9b9b9)
        [0.70, 0.80, 1.0, 0.20], // 5: forest / dark_forest -> temperate
        [0.25, 0.80, 1.0, 0.22], // 6: taiga
        [-0.50, 0.40, 2.0, 0.24], // 7: snowy_taiga -> taiga
        [0.00, 0.50, 2.0, 0.22], // 8: snowy_plains -> snowy
        [2.00, 0.00, 0.0, 0.16], // 9: desert / badlands -> arid
        [0.80, 0.40, 1.0, 0.20], // 10: plains -> temperate
    ]
    .into_iter()
    .map(|v| Vec4f { v })
    .collect();
    let shared = load_shared_wgsl(&["constants.wgsl", "math.wgsl", "noise.wgsl", "space.wgsl", "time_weather.wgsl"]);
    let wgsl = format!(
        r#"{shared}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if i >= arrayLength(&in_buf) {{ return; }}
    let x = in_buf[i];
    let sky = vec3<f32>(x.w, 0.45, 1.0);
    let bs = compute_biome_state(x.x, x.y, u32(x.z + 0.5), 0.0, 70.0, 1.0, sky, 63.0);
    let cat_id = bs.temperate * 0.0 + bs.arid * 1.0 + bs.snowy * 2.0 + bs.taiga * 3.0
        + bs.jungle * 4.0 + bs.swamp * 5.0 + bs.pale_garden * 6.0;
    let packed = pack_ao_meta(180.5 + f32(i) * 12.25, 6.5 + f32(i) * 0.25);
    let u = unpack_ao_meta(packed);
    out_buf[i] = vec4<f32>(cat_id, u.x, u.y, 0.0);
}}"#
    );
    let out = runner.run_wgsl(&wgsl, &inputs).expect("WGSL biome + ao_meta probe");
    let expected_cats = [5.0, 4.0, 4.0, 0.0, 6.0, 0.0, 3.0, 3.0, 2.0, 1.0, 0.0];
    for (idx, (got, &exp_cat)) in out.iter().zip(expected_cats.iter()).enumerate() {
        let g = got.v;
        assert!(
            (g[0] - exp_cat).abs() < 1e-4,
            "biome case {idx}: expected category {exp_cat}, got {}",
            g[0]
        );
        let exp_z = 180.5 + (idx as f32) * 12.25;
        let exp_age = 6.5 + (idx as f32) * 0.25;
        assert!((g[1] - exp_z).abs() < 0.25, "ao_meta f16 z case {idx}: got {}, exp {exp_z}", g[1]);
        assert!((g[2] - exp_age).abs() <= 0.30, "ao_meta 0.5-step age case {idx}: got {}, exp {exp_age}", g[2]);
    }
}

#[test]
fn probe_ao_meta_full_and_ssrt_depth_hit() {
    let runner = GpuParityRunner::new().expect("wgpu parity runner");
    // Input vec4 = (lin_z, pixel_age, ssrt_vis, ssrt_sss_depth)
    let inputs: Vec<Vec4f> = [
        [0.0, 0.0, 1.0, 0.0],     // 0: sky sentinel
        [14.25, 1.0, 0.0, -1.0],  // 1: blocked SSRT (sss_blocked = -1.0)
        [128.0, 10.5, 0.5, 0.65], // 2: mid-range partial vis + thin foliage SSS
        [240.0, 15.5, 0.0, 2.40], // 3: far foliage crown
        [450.0, 4.0, 1.0, 0.0],   // 4: sunlit far terrain
        [85.5, 7.5, 0.77, -1.0],  // 5: blocked with partial temporal vis
    ]
    .into_iter()
    .map(|v| Vec4f { v })
    .collect();
    let shared = load_shared_wgsl(&["constants.wgsl", "math.wgsl", "noise.wgsl", "space.wgsl"]);
    let wgsl = format!(
        r#"{shared}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if i >= arrayLength(&in_buf) {{ return; }}
    let x = in_buf[i];
    let u = unpack_ao_meta_full(pack_ao_meta_full(x.x, x.y, x.z, x.w));
    // Pack 5 reversed-Z ssrt_depth_hit test outcomes into bitmask on lane 0
    if (i == 0u) {{
        var mask = 0.0;
        if (!ssrt_depth_hit(0.0, 0.01, 200.0, 1e6, 10.0)) {{ mask += 1.0; }}       // sky never hits
        if (ssrt_depth_hit(0.02, 0.01, 200.0, 192.0, 10.0)) {{ mask += 2.0; }}    // closer surface within 2*z_tol
        if (!ssrt_depth_hit(0.05, 0.01, 200.0, 175.0, 10.0)) {{ mask += 4.0; }}   // dz=25 >= 20 rejected
        if (!ssrt_depth_hit(0.005, 0.01, 200.0, 220.0, 10.0)) {{ mask += 8.0; }}  // farther surface never hits
        if (!ssrt_depth_hit(0.02, 0.01, 190.0, 195.0, 10.0)) {{ mask += 16.0; }}  // dz <= 0 rejected
        out_buf[i] = vec4<f32>(u.x, u.y, u.z, mask);
    }} else {{
        out_buf[i] = u;
    }}
}}"#
    );
    let out = runner.run_wgsl(&wgsl, &inputs).expect("WGSL ao_meta_full + ssrt_depth_hit probe");
    // Lane 0: sky sentinel + 5/5 bitmask (31.0)
    assert_eq!(out[0].v[0], 0.0, "sky lin_z must roundtrip to exact 0.0");
    assert_eq!(out[0].v[1], 0.0, "sky age must roundtrip to 0.0");
    assert!((out[0].v[3] - 31.0).abs() < 1e-4, "ssrt_depth_hit bitmask expected 31, got {}", out[0].v[3]);
    for idx in 1..inputs.len() {
        let inp = inputs[idx].v;
        let g = out[idx].v;
        let z_tol = (inp[0] * 0.002).max(0.05);
        assert!((g[0] - inp[0]).abs() <= z_tol, "case {idx} lin_z: got {}, exp {}", g[0], inp[0]);
        assert!((g[1] - inp[1]).abs() <= 0.30, "case {idx} age: got {}, exp {}", g[1], inp[1]);
        assert!((g[2] - inp[2]).abs() <= 0.02, "case {idx} ssrt_vis: got {}, exp {}", g[2], inp[2]);
        if inp[3] < 0.0 {
            assert_eq!(g[3], -1.0, "case {idx} sss_blocked must roundtrip to exact -1.0");
        } else {
            assert!((g[3] - inp[3]).abs() <= 0.04, "case {idx} ssrt_sss: got {}, exp {}", g[3], inp[3]);
        }
    }
}

#[test]
fn probe_reproject_behind_camera_and_weather_wind() {
    let runner = GpuParityRunner::new().expect("wgpu parity runner");
    // Each vec4 = (pos.x, pos.y, pos.z, wetness) with camera looking down -Z (w_clip = -z)
    let inputs: Vec<Vec4f> = (0..64)
        .map(|i| {
            let t = (i as f32) / 64.0;
            let z = if i < 32 { -(2.0 + 40.0 * t) } else { 0.05 + 20.0 * (t - 0.5) };
            Vec4f::new((t - 0.5) * 2.0, (t * 3.0).sin(), z, (t * 7.0).fract())
        })
        .collect();
    let shared = load_shared_wgsl(&["constants.wgsl", "math.wgsl", "noise.wgsl", "space.wgsl", "time_weather.wgsl"]);
    let wgsl = format!(
        r#"{shared}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if i >= arrayLength(&in_buf) {{ return; }}
    let x = in_buf[i];
    // Simple reversed-Z perspective looking down -Z: clip = (x, y, 0.05, -z)
    let proj = mat4x4<f32>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, -1.0),
        vec4<f32>(0.0, 0.0, 0.05, 0.0)
    );
    let rp = reproject_world_pos_mat(proj, vec3<f32>(0.0), x.xyz, vec2<f32>(0.0), false);
    let ts = compute_time_state(vec3<f32>(0.0, 0.7, 0.7), i, x.w);
    let w_full = compute_weather(ts.world_age, ts.sunrise, ts.midnight, x.w, 0.2, -0.1, true, true, 0.0, 0.0, 0.05);
    let w_fast = compute_weather_wind(i, x.w, x.w, true, 0.05);
    out_buf[i] = vec4<f32>(rp.x, rp.y, rp.z, abs(w_full.wind - w_fast));
}}"#
    );
    let out = runner.run_wgsl(&wgsl, &inputs).expect("WGSL reproj + wind probe");
    for (idx, got) in out.iter().enumerate() {
        let g = got.v;
        if idx < 32 {
            assert!(g[0] >= 0.0 && g[0] <= 1.0 && g[1] >= 0.0 && g[1] <= 1.0 && g[2] > 0.0,
                "in-front point {idx} should reproject inside [0,1]: {g:?}");
        } else {
            assert!((g[0] + 2.0).abs() < 1e-6 && (g[1] + 2.0).abs() < 1e-6 && (g[2] + 1.0).abs() < 1e-6,
                "behind-camera point {idx} must return sentinel (-2,-2,-1): {g:?}");
        }
        assert!(g[3] < 1e-6, "compute_weather_wind mismatch at {idx}: diff={}", g[3]);
    }
}
