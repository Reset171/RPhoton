//! Direct GPU differential probes for Step 5 (Cloud Weather Parameters,
//! Curl Noise, Phase Functions, Powder Effect, Altitude Shaping, Multi-Scattering,
//! Coverage Map Projection, and Shadow-View Basis).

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
        "[Parity] {name:<34} n={} max_abs={:.3e} mean_abs={:.3e} max_ulp={} non_finite={}",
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

const WGSL_STUB_PRELUDE: &str = r#"
struct FrameStub {
    camera_position: vec3<f32>,
    sun_direction: vec3<f32>,
    moon_direction: vec3<f32>,
    rain: f32,
};
@group(1) @binding(0) var<uniform> frame: FrameStub;
@group(1) @binding(1) var<storage, read> frame_state_buf: array<vec4<f32>>;
@group(1) @binding(2) var noise: texture_2d<f32>;
@group(1) @binding(3) var noise_sampler: sampler;
@group(1) @binding(4) var worley_3d: texture_3d<f32>;
@group(1) @binding(5) var worley_3d_sampler: sampler;
"#;

const GLSL_CLOUD_HEADER: &str = r#"#version 450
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
const float planet_radius = 6371e3;
const float isotropic_phase = 0.25 / pi;
#define rcp(x) (1.0 / (x))
#define clamp01(x) clamp(x, 0.0, 1.0)
#define max0(x) max(x, 0.0)
#define min1(x) min(x, 1.0)
float sqr(float x) { return x * x; }
vec2 sqr(vec2 x) { return x * x; }
vec3 sqr(vec3 x) { return x * x; }
float cube(float x) { return x * x * x; }
float pow1d5(float x) { return x * sqrt(x); }
float linear_step(float e0, float e1, float x) { return clamp01((x - e0) / (e1 - e0)); }
float dampen(float x) { x = clamp01(x); return x * (2.0 - x); }
float cubic_smooth(float x) { return sqr(x) * (3.0 - 2.0 * x); }
float lift(float x, float a) { return (x + x * a) / (1.0 + x * a); }
float length_squared(vec3 v) { return dot(v, v); }
float hash1(float p) { p = fract(p * 0.1031); p *= p + 33.33; p *= p + p; return fract(p); }
vec2 hash2(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973)); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.xx + p3.yz) * p3.zy); }
float henyey_greenstein_phase(float nu, float g) { float gg = g * g; return (isotropic_phase - isotropic_phase * gg) / pow1d5(1.0 + gg - 2.0 * g * nu); }
float klein_nishina_phase(float nu, float e) { return e / (tau * (e - e * nu + 1.0) * log(2.0 * e + 1.0)); }
#define CLOUDS_CUMULUS_ALTITUDE 1200.0
#define CLOUDS_CUMULUS_THICKNESS 1.00
#define CLOUDS_CUMULUS_DENSITY 1.00
#define CLOUDS_CUMULUS_COVERAGE 1.00
#define CLOUDS_CUMULUS_DETAIL_STRENGTH 1.00
#define CLOUDS_ALTOCUMULUS_ALTITUDE 3200.0
#define CLOUDS_ALTOCUMULUS_THICKNESS 0.15
#define CLOUDS_ALTOCUMULUS_COVERAGE 1.00
#define CLOUDS_CIRRUS_ALTITUDE 6000.0
#define CLOUDS_CIRRUS_COVERAGE 1.00
#define CLOUDS_CIRROCUMULUS_COVERAGE 1.00
#define CLOUDS_NOCTILUCENT_INTENSITY 1.00
#define CLOUDS_NOCTILUCENT_RARITY 0.70
struct Weather { float temperature; float humidity; float wind; };
int worldDay;
float rainStrength;
float day_factor;
vec3 sun_dir;
"#;

#[test]
fn probe_clouds_weather_parameters() {
    let Some(photon_params_src) = load_photon_glsl_verbatim(&[
        "include/sky/clouds/constants.glsl",
        "include/sky/clouds/parameters.glsl",
        "include/weather/clouds.glsl",
    ]) else {
        eprintln!("PHOTON_DIR not set; skipping clouds weather probe");
        return;
    };

    let runner = GpuParityRunner::new().expect("Vulkan GPU device required");
    let n = 4096usize;
    let mut inputs = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f32 + 0.5) / (n as f32);
        let temp = (t * 7.3).sin() * 0.5 + 0.5;
        let hum = (t * 11.7 + 0.5).cos() * 0.5 + 0.5;
        let wind = (t * 17.1 + 1.2).sin() * 0.5 + 0.5;
        let rain = ((t * 5.9).sin()).max(0.0);
        inputs.push(Vec4f::new(temp, hum, wind, rain));
    }

    let glsl = format!(
        r#"{GLSL_CLOUD_HEADER}
{photon_params_src}
void main() {{
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec4 x = in_buf.data[i];
    worldDay = int(i % 128u);
    rainStrength = x.w;
    float sy = sin(float(i) * 0.017) * 0.9;
    sun_dir = vec3(0.0, sy, sqrt(max(0.0, 1.0 - sy * sy)));
    float u = clamp01(abs(sy) / 0.3);
    day_factor = u * u * (3.0 - 2.0 * u);

    Weather w = Weather(x.x, x.y, x.z);
    CloudsParameters p = get_clouds_parameters(w);

    uint m = i & 3u;
    if (m == 0u) {{
        out_buf.data[i] = vec4(p.l0_coverage, p.l0_detail_weights);
    }} else if (m == 1u) {{
        out_buf.data[i] = vec4(p.l0_edge_sharpening, p.l0_altitude_scale, p.l0_cumulus_stratus_blend);
    }} else if (m == 2u) {{
        out_buf.data[i] = vec4(p.l0_extinction_coeff, p.l0_scattering_coeff, p.l0_shadow, p.cumulus_congestus_blend);
    }} else {{
        out_buf.data[i] = vec4(p.l1_coverage.x + p.l1_coverage.y, p.cirrus_amount + p.cirrocumulus_amount, p.noctilucent_amount, p.crepuscular_rays_amount);
    }}
}}
"#
    );

    let wgsl_files = load_pack_wgsl(&[
        "shared/constants.wgsl",
        "shared/options.wgsl",
        "shared/math.wgsl",
        "shared/color.wgsl",
        "shared/noise.wgsl",
        "shared/space.wgsl",
        "shared/time_weather.wgsl",
        "sky/atmosphere.wgsl",
        "sky/clouds_common.wgsl",
    ]);

    let wgsl = format!(
        r#"{WGSL_STUB_PRELUDE}
{wgsl_files}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&in_buf)) {{ return; }}
    let x = in_buf[i];
    let sy = sin(f32(i) * 0.017) * 0.9;
    let u = clamp01(abs(sy) / 0.3);
    let df = u * u * (3.0 - 2.0 * u);
    let w = Weather(x.x, x.y, x.z);
    let p = compute_clouds_parameters(w, sy, df, x.w, i % 128u);

    let m = i & 3u;
    if (m == 0u) {{
        out_buf[i] = vec4<f32>(p.l0_coverage, p.l0_detail_weights);
    }} else if (m == 1u) {{
        out_buf[i] = vec4<f32>(p.l0_edge_sharpening, p.l0_altitude_scale, p.l0_cumulus_stratus_blend);
    }} else if (m == 2u) {{
        out_buf[i] = vec4<f32>(p.l0_extinction_coeff, p.l0_scattering_coeff, p.l0_shadow, p.cumulus_congestus_blend);
    }} else {{
        out_buf[i] = vec4<f32>(p.l1_coverage.x + p.l1_coverage.y, p.cirrus_amount + p.cirrocumulus_amount, p.noctilucent_amount, p.crepuscular_rays_amount);
    }}
}}
"#
    );

    let g = runner.run_glsl(&glsl, &[], &inputs).expect("GLSL cloud params");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL cloud params");
    assert_parity("clouds/weather_parameters", &g, &w, 1e-5, 16);
}

#[test]
fn probe_clouds_phase_curl_powder_and_scattering() {
    let runner = GpuParityRunner::new().expect("Vulkan GPU device required");
    let n = 4096usize;
    let mut inputs = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f32 + 0.5) / (n as f32);
        let cos_t = (t * 23.1).sin() * 0.999;
        let dens = (t * 13.7).cos().abs() * 0.95 + 0.02;
        let alt = (t * 19.3).sin() * 0.5 + 0.5;
        let lod = (t * 7.1).cos().abs() * 15.0 + 0.1;
        inputs.push(Vec4f::new(cos_t, dens, alt, lod));
    }

    let glsl = format!(
        r#"{GLSL_CLOUD_HEADER}
vec2 perlin_gradient(vec2 coord) {{
    vec2 i = floor(coord);
    vec2 f = fract(coord);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    vec2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    vec2 g0 = hash2(i + vec2(0.0, 0.0));
    vec2 g1 = hash2(i + vec2(1.0, 0.0));
    vec2 g2 = hash2(i + vec2(0.0, 1.0));
    vec2 g3 = hash2(i + vec2(1.0, 1.0));
    float v0 = dot(g0, f - vec2(0.0, 0.0));
    float v1 = dot(g1, f - vec2(1.0, 0.0));
    float v2 = dot(g2, f - vec2(0.0, 1.0));
    float v3 = dot(g3, f - vec2(1.0, 1.0));
    return g0 + u.x * (g1 - g0) + u.y * (g2 - g0) + u.x * u.y * (g0 - g1 - g2 + g3)
        + du * (u.yx * (v0 - v1 - v2 + v3) + vec2(v1, v2) - v0);
}}
vec2 curl2D(vec2 coord) {{ vec2 g = perlin_gradient(coord); return vec2(g.y, -g.x); }}
float clouds_phase_single(float cos_theta) {{
    float fa = klein_nishina_phase(cos_theta, 2600.0);
    float fb = henyey_greenstein_phase(cos_theta, 0.8);
    return 0.8 * max(fa, fb) + 0.2 * henyey_greenstein_phase(cos_theta, -0.2);
}}
float clouds_phase_multi(float cos_theta, vec3 g) {{
    return 0.65 * henyey_greenstein_phase(cos_theta, g.x)
        + 0.10 * henyey_greenstein_phase(cos_theta, g.y)
        + 0.25 * henyey_greenstein_phase(cos_theta, -g.z);
}}
float clouds_powder_effect(float density, float cos_theta) {{
    float powder = pi * density / (density + 0.15);
    return mix(powder, 1.0, 0.8 * sqr(cos_theta * 0.5 + 0.5));
}}
vec2 cumulus_scat(float density, float light_od, float sky_od, float gnd_od, float step_tr, float cos_t, float bounced, float sc, float ec, float cs_blend, float l0_sh) {{
    vec2 scattering = vec2(0.0);
    float sa = sc;
    float ea = ec;
    float sint = (1.0 - step_tr) / ec;
    float pe = clouds_powder_effect(density + density * cs_blend, cos_t);
    float sf = 0.55 * mix(lift(clamp01(sc / 0.1), 0.33), 1.0, cos_t * 0.5 + 0.5);
    float ph = clouds_phase_single(cos_t);
    vec3 pg = pow(vec3(0.6, 0.9, 0.3), vec3(1.0 + light_od));
    for (uint k = 0u; k < 8u; ++k) {{
        scattering.x += sa * exp(-ea * light_od) * ph * (1.0 - 0.5 * l0_sh);
        scattering.x += sa * exp(-ea * gnd_od) * isotropic_phase * bounced;
        scattering.x += sa * exp(-ea * sky_od) * isotropic_phase * l0_sh * 0.5;
        scattering.y += sa * exp(-ea * sky_od) * isotropic_phase;
        sa *= sf * pe;
        ea *= 0.4;
        pg *= 0.8;
        pe = mix(pe, sqrt(pe), 0.5);
        ph = clouds_phase_multi(cos_t, pg);
    }}
    return scattering * sint;
}}
void main() {{
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec4 x = in_buf.data[i];
    if ((i & 1u) == 0u) {{
        vec2 c = curl2D(vec2(x.x * 11.3, x.z * 17.7));
        float p1 = clouds_phase_single(x.x);
        float pw = clouds_powder_effect(x.y, x.x);
        out_buf.data[i] = vec4(c, p1 * 0.01, pw);
    }} else {{
        float step_tr = exp(-x.y * 0.08 * 40.0);
        vec2 sc = cumulus_scat(x.y, x.w, x.w * 0.4, x.z * 600.0, step_tr, x.x, 0.08, 0.075, 0.08, 0.25, 0.3);
        float pm = clouds_phase_multi(x.x, vec3(0.5, 0.8, 0.25));
        out_buf.data[i] = vec4(sc, pm, step_tr);
    }}
}}
"#
    );

    let wgsl_files = load_pack_wgsl(&[
        "shared/constants.wgsl",
        "shared/options.wgsl",
        "shared/math.wgsl",
        "shared/color.wgsl",
        "shared/noise.wgsl",
        "shared/space.wgsl",
        "shared/time_weather.wgsl",
        "sky/atmosphere.wgsl",
        "sky/clouds_common.wgsl",
        "sky/clouds_volumetric.wgsl",
    ]);

    let wgsl = format!(
        r#"{WGSL_STUB_PRELUDE}
{wgsl_files}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&in_buf)) {{ return; }}
    let x = in_buf[i];
    if ((i & 1u) == 0u) {{
        let c = curl2D(vec2<f32>(x.x * 11.3, x.z * 17.7));
        let p1 = clouds_phase_single(x.x);
        let pw = clouds_powder_effect(x.y, x.x);
        out_buf[i] = vec4<f32>(c, p1 * 0.01, pw);
    }} else {{
        let step_tr = exp(-x.y * 0.08 * 40.0);
        var cp: CloudsParameters;
        cp.l0_scattering_coeff = 0.075;
        cp.l0_extinction_coeff = 0.08;
        cp.l0_cumulus_stratus_blend = 0.25;
        cp.l0_shadow = 0.3;
        let sc = clouds_cumulus_scattering(x.y, x.w, x.w * 0.4, x.z * 600.0, step_tr, x.x, 0.08, cp);
        let pm = clouds_phase_multi(x.x, vec3<f32>(0.5, 0.8, 0.25));
        out_buf[i] = vec4<f32>(sc, pm, step_tr);
    }}
}}
"#
    );

    let g = runner.run_glsl(&glsl, &[], &inputs).expect("GLSL cloud scattering");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL cloud scattering");
    assert_parity("clouds/phase+curl+powder+scat", &g, &w, 2e-5, 64);
}

#[test]
fn probe_clouds_shadow_basis_and_coverage_projection() {
    let runner = GpuParityRunner::new().expect("Vulkan GPU device required");
    let n = 4096usize;
    let mut inputs = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f32 + 0.5) / (n as f32);
        let vx = (t * 17.0).sin() * 200.0;
        let vy = (t * 29.0).cos() * 100.0;
        let vz = (t * 43.0).sin() * 200.0;
        let ang = t * std::f32::consts::TAU;
        inputs.push(Vec4f::new(vx, vy, vz, ang));
    }

    let wgsl_files = load_pack_wgsl(&[
        "shared/constants.wgsl",
        "shared/options.wgsl",
        "shared/math.wgsl",
        "shared/color.wgsl",
        "shared/noise.wgsl",
        "shared/space.wgsl",
        "shared/time_weather.wgsl",
        "sky/atmosphere.wgsl",
        "sky/clouds_common.wgsl",
    ]);

    let wgsl = format!(
        r#"{WGSL_STUB_PRELUDE}
{wgsl_files}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&in_buf)) {{ return; }}
    let x = in_buf[i];
    // Tilted sun direction on sun_path_rotation = -35 deg
    let rot_deg = -35.0;
    let t = rot_deg * DEGREE;
    let base_l = vec3<f32>(cos(x.w), sin(x.w), 0.0);
    let ldir = normalize(vec3<f32>(base_l.x, cos(t) * base_l.y, -sin(t) * base_l.y));

    let v = x.xyz;
    let rot_v = shadow_view_rotate(v, ldir, rot_deg);
    let back_v = shadow_view_rotate_inv(rot_v, ldir, rot_deg);
    let l_in_shadow = shadow_view_rotate(ldir, ldir, rot_deg);

    // Coverage map round-trip error
    let pos_c = vec3<f32>(x.x * 150.0, 0.0, x.z * 150.0);
    let cuv = project_clouds_cumulus_coverage_map(pos_c);
    var p = cuv * 2.0 - vec2<f32>(1.0);
    p *= (1.0 - CLOUDS_COVERAGE_MAP_DISTORTION) / max(1.0 - length(p) * CLOUDS_COVERAGE_MAP_DISTORTION, 1e-4);
    p *= 0.5 * CLOUDS_CUMULUS_COVERAGE_MAP_SCALE;
    let cov_err = length(p - pos_c.xz) / max(length(pos_c.xz), 1.0);

    out_buf[i] = vec4<f32>(
        length(back_v - v),
        length(l_in_shadow - vec3<f32>(0.0, 0.0, 1.0)),
        cov_err,
        0.0
    );
}}
"#
    );

    let out = runner.run_wgsl(&wgsl, &inputs).expect("WGSL shadow basis");
    let zeros = vec![Vec4f::new(0.0, 0.0, 0.0, 0.0); n];
    assert_parity("clouds/shadow_basis+cov_rt", &zeros, &out, 1e-3, 10000);
}
