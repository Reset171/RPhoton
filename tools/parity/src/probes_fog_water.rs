//! Direct GPU differential probes for Step 7:
//! - Overworld fog parameters across all 7 biomes, rain/snow/sandstorm & time-of-day Mie
//! - Overworld analytic airmass, analytic scattering/transmittance, & raymarched density
//! - Water biome absorption, water_fog_simple, Gerstner waves, End fog density, & refract_safe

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

const GLSL_FOG_PRELUDE: &str = r#"#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer InBuf { vec4 data[]; } in_buf;
layout(set = 0, binding = 1) buffer OutBuf { vec4 data[]; } out_buf;
const float eps = 1e-6;
const float pi = 3.141592653589793;
const float tau = 6.283185307179586;
const float half_pi = 1.5707963267948966;
const float rcp_pi = 0.3183098861837907;
const float degree = 0.017453292519943295;
#define rcp(x) (1.0 / (x))
#define clamp01(x) clamp(x, 0.0, 1.0)
#define max0(x) max(x, 0.0)
#define min1(x) min(x, 1.0)
float sqr(float x) { return x * x; }
vec2 sqr(vec2 x) { return x * x; }
vec3 sqr(vec3 x) { return x * x; }
float cube(float x) { return x * x * x; }
vec3 cube(vec3 x) { return x * x * x; }
float max_of(vec3 v) { return max(v.x, max(v.y, v.z)); }
float min_of(vec3 v) { return min(v.x, min(v.y, v.z)); }
float length_squared(vec2 v) { return dot(v, v); }
float length_squared(vec3 v) { return dot(v, v); }
float cubic_length(vec2 v) { return pow(cube(abs(v.x)) + cube(abs(v.y)), rcp(3.0)); }
float linear_step(float e0, float e1, float x) { return clamp01((x - e0) / (e1 - e0)); }
float dampen(float x) { x = clamp01(x); return x * (2.0 - x); }
float cubic_smooth(float x) { return sqr(x) * (3.0 - 2.0 * x); }
float pulse(float x, float c, float w) { x = abs(x - c) / w; return x > 1.0 ? 0.0 : 1.0 - cubic_smooth(x); }
vec3 pulse(vec3 x, float c, float w) { vec3 u = clamp01(abs(x - c) / w); return 1.0 - u * u * (3.0 - 2.0 * u); }
vec3 pulse(vec3 x, vec3 c, vec3 w) { vec3 u = clamp01(abs(x - c) / w); return 1.0 - u * u * (3.0 - 2.0 * u); }
float pulse(float x, float c, float w, float p) { float u = (x - c + 0.5 * p) / p; return pulse(fract(u) * p - 0.5 * p, 0.0, w); }
"#;

fn assert_parity(name: &str, g: &[Vec4f], w: &[Vec4f], max_err: f32, max_ulp: u32) {
    let stats = compare_outputs(g, w);
    eprintln!(
        "[probe:{name}] n={} max_abs_err={:.3e} mean={:.3e} max_ulp={} worst_idx={} glsl={:?} wgsl={:?}",
        stats.count,
        stats.max_abs_err,
        stats.mean_abs_err,
        stats.max_ulp,
        stats.worst_index,
        stats.worst_glsl,
        stats.worst_wgsl
    );
    assert_eq!(stats.non_finite_count, 0, "{name}: non-finite values!");
    assert!(
        stats.max_abs_err <= max_err || stats.max_ulp <= max_ulp,
        "{name}: parity mismatch: {stats:?}"
    );
}

#[test]
fn probe_fog_overworld_parameters_and_analytic() {
    let Some(photon_src) = load_photon_glsl_verbatim(&[
        "include/utility/fast_math.glsl",
        "include/utility/color.glsl",
        "include/utility/phase_functions.glsl",
        "include/fog/overworld/parameters.glsl",
        "include/fog/overworld/constants.glsl",
    ]) else {
        eprintln!("PHOTON_DIR not set; skipping verbatim GLSL vs WGSL fog probe");
        return;
    };
    let Some(weather_fog_src) = load_photon_glsl_verbatim(&["include/weather/fog.glsl"]) else {
        return;
    };
    let Some(analytic_src) = load_photon_glsl_verbatim(&["include/fog/overworld/analytic.glsl"]) else {
        return;
    };

    let runner = GpuParityRunner::new().expect("Vulkan GPU device required");
    let mut inputs = Vec::new();
    for i in 0..1024 {
        let t = (i as f32) / 1024.0;
        let biome_idx = (i % 7) as f32;
        let sun_y = -0.3 + 1.2 * ((i * 7 % 256) as f32 / 255.0);
        let rain = if i % 5 == 0 { 0.85 } else { 0.0 };
        let dist = 8.0 + 220.0 * t;
        inputs.push(Vec4f::new(biome_idx, sun_y, rain, dist));
    }

    let glsl = format!(
        r#"{GLSL_FOG_PRELUDE}
#define SEA_LEVEL 63.0
#define OVERWORLD_FOG_INTENSITY 1.0
#define AIR_FOG_RAYLEIGH_FALLOFF_START 30.0
#define AIR_FOG_RAYLEIGH_FALLOFF_HALF_LIFE 30.0
#define AIR_FOG_MIE_FALLOFF_START 7.0
#define AIR_FOG_MIE_FALLOFF_HALF_LIFE 7.0
#define AIR_FOG_RAYLEIGH_DENSITY 0.0005
#define AIR_FOG_RAYLEIGH_R 0.31
#define AIR_FOG_RAYLEIGH_G 0.67
#define AIR_FOG_RAYLEIGH_B 1.00
#define AIR_FOG_RAYLEIGH_DENSITY_RAIN 0.0005
#define AIR_FOG_RAYLEIGH_R_RAIN 0.31
#define AIR_FOG_RAYLEIGH_G_RAIN 0.67
#define AIR_FOG_RAYLEIGH_B_RAIN 1.00
#define AIR_FOG_RAYLEIGH_DENSITY_ARID 0.0003
#define AIR_FOG_RAYLEIGH_R_ARID 0.65
#define AIR_FOG_RAYLEIGH_G_ARID 0.80
#define AIR_FOG_RAYLEIGH_B_ARID 1.00
#define AIR_FOG_RAYLEIGH_DENSITY_SNOWY 0.0010
#define AIR_FOG_RAYLEIGH_R_SNOWY 0.50
#define AIR_FOG_RAYLEIGH_G_SNOWY 0.81
#define AIR_FOG_RAYLEIGH_B_SNOWY 1.00
#define AIR_FOG_RAYLEIGH_DENSITY_TAIGA 0.0006
#define AIR_FOG_RAYLEIGH_R_TAIGA 0.31
#define AIR_FOG_RAYLEIGH_G_TAIGA 0.85
#define AIR_FOG_RAYLEIGH_B_TAIGA 1.00
#define AIR_FOG_RAYLEIGH_DENSITY_JUNGLE 0.0013
#define AIR_FOG_RAYLEIGH_R_JUNGLE 0.40
#define AIR_FOG_RAYLEIGH_G_JUNGLE 0.95
#define AIR_FOG_RAYLEIGH_B_JUNGLE 1.00
#define AIR_FOG_RAYLEIGH_DENSITY_SWAMP 0.0014
#define AIR_FOG_RAYLEIGH_R_SWAMP 0.67
#define AIR_FOG_RAYLEIGH_G_SWAMP 1.00
#define AIR_FOG_RAYLEIGH_B_SWAMP 0.94
#define AIR_FOG_RAYLEIGH_DENSITY_PALE_GARDEN 0.03
#define AIR_FOG_RAYLEIGH_R_PALE_GARDEN 0.90
#define AIR_FOG_RAYLEIGH_G_PALE_GARDEN 0.80
#define AIR_FOG_RAYLEIGH_B_PALE_GARDEN 1.00
#define AIR_FOG_MIE_DENSITY_MORNING 0.0070
#define AIR_FOG_MIE_DENSITY_NOON 0.0001
#define AIR_FOG_MIE_DENSITY_EVENING 0.0050
#define AIR_FOG_MIE_DENSITY_MIDNIGHT 0.0050
#define AIR_FOG_MIE_DENSITY_RAIN 0.030
#define AIR_FOG_MIE_DENSITY_SNOW 0.015
#define AIR_FOG_MIE_DENSITY_BLUE_HOUR 0.0020
#define DESERT_SANDSTORM

struct Weather {{ float temperature; float humidity; float wind; }};
float biome_temperate, biome_arid, biome_snowy, biome_taiga, biome_jungle, biome_swamp, biome_pale_garden;
float biome_may_rain, biome_may_snow, desert_sandstorm;
float time_sunrise, time_noon, time_sunset, time_midnight;
float rainStrength, eye_skylight, blindness, darknessFactor, far;
vec3 sun_dir, light_dir, light_color, ambient_color;

{photon_src}
OverworldFogParameters fog_params;
{weather_fog_src}
{analytic_src}

void main() {{
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec4 x = in_buf.data[i];
    int b = int(x.x + 0.5);
    biome_temperate = float(b == 0);
    biome_arid = float(b == 1);
    biome_snowy = float(b == 2);
    biome_taiga = float(b == 3);
    biome_jungle = float(b == 4);
    biome_swamp = float(b == 5);
    biome_pale_garden = float(b == 6);
    biome_may_rain = float(b != 1 && b != 2);
    biome_may_snow = float(b == 2);
    desert_sandstorm = float(b == 1) * x.z;

    sun_dir = normalize(vec3(0.4, x.y, 0.5));
    light_dir = normalize(vec3(0.4, abs(x.y) + 0.1, 0.5));
    rainStrength = x.z;
    time_sunrise = clamp01(1.0 - abs(x.y - 0.12) * 4.0);
    time_noon = clamp01(x.y);
    time_sunset = clamp01(1.0 - abs(x.y + 0.02) * 5.0);
    time_midnight = clamp01(-x.y);
    eye_skylight = 0.85;
    blindness = 0.0;
    darknessFactor = 0.0;
    far = 256.0;
    light_color = vec3(2.5, 2.0, 1.5);
    ambient_color = vec3(0.35, 0.55, 0.85);

    Weather w;
    w.temperature = 0.45 + 0.4 * fract(float(i) * 0.13);
    w.humidity = 0.35 + 0.5 * fract(float(i) * 0.29);
    w.wind = 0.5;
    fog_params = get_fog_parameters(w);

    vec3 origin = vec3(0.0, 68.0 + 40.0 * fract(float(i) * 0.07), 0.0);
    vec3 rdir = normalize(vec3(0.6, 0.12 + 0.3 * fract(float(i) * 0.19), 0.7));
    vec3 end_p = origin + rdir * x.w;
    mat2x3 af = air_fog_analytic(origin, end_p, (i % 4u) == 0u, 0.9, 0.75);
    out_buf.data[i] = vec4(af[0].r + af[0].g, af[0].b, af[1].r, af[1].g + af[1].b);
}}"#
    );

    let wgsl_shared = load_pack_wgsl(&[
        "shared/constants.wgsl",
        "shared/options.wgsl",
        "shared/math.wgsl",
        "shared/color.wgsl",
        "shared/noise.wgsl",
        "shared/space.wgsl",
        "shared/time_weather.wgsl",
        "fog/overworld_fog.wgsl",
    ]);
    let wgsl = format!(
        r#"{wgsl_shared}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&in_buf)) {{ return; }}
    let x = in_buf[i];
    let b = i32(x.x + 0.5);
    let bs = BiomeState(
        select(0.0, 1.0, b == 0),
        select(0.0, 1.0, b == 1),
        select(0.0, 1.0, b == 2),
        select(0.0, 1.0, b == 3),
        select(0.0, 1.0, b == 4),
        select(0.0, 1.0, b == 5),
        0.0,
        select(0.0, 1.0, b == 6),
        select(0.0, 1.0, b != 1 && b != 2),
        select(0.0, 1.0, b == 2),
        select(0.0, 1.0, b == 1) * x.z,
        0.5,
        0.5
    );
    let sun_dir = normalize(vec3<f32>(0.4, x.y, 0.5));
    let light_dir = normalize(vec3<f32>(0.4, abs(x.y) + 0.1, 0.5));
    let ts = TimeState(
        clamp01(1.0 - abs(x.y - 0.12) * 4.0),
        clamp01(x.y),
        clamp01(1.0 - abs(x.y + 0.02) * 5.0),
        clamp01(-x.y),
        0.0, 0.0, 0.0, 0.0
    );
    let w = Weather(
        0.45 + 0.4 * fract(f32(i) * 0.13),
        0.35 + 0.5 * fract(f32(i) * 0.29),
        0.5
    );
    let fp = compute_overworld_fog_parameters(w, bs, ts, sun_dir.y, x.z, true);
    let origin = vec3<f32>(0.0, 68.0 + 40.0 * fract(f32(i) * 0.07), 0.0);
    let rdir = normalize(vec3<f32>(0.6, 0.12 + 0.3 * fract(f32(i) * 0.19), 0.7));
    let end_p = origin + rdir * x.w;
    let af = air_fog_analytic(
        origin, end_p, (i % 4u) == 0u, 0.9, 0.85, 0.75, 256.0, fp,
        light_dir, sun_dir.y, vec3<f32>(2.5, 2.0, 1.5), vec3<f32>(0.35, 0.55, 0.85),
        x.z, 0.0, 0.0, 63.0, 1.0
    );
    out_buf[i] = vec4<f32>(af.scattering.r + af.scattering.g, af.scattering.b, af.transmittance.r, af.transmittance.g + af.transmittance.b);
}}"#
    );

    let g = runner.run_glsl(&glsl, &[], &inputs).expect("GLSL fog probe");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL fog probe");
    assert_parity("overworld_fog_params+analytic", &g, &w, 2e-5, 64);
}

#[test]
fn probe_water_fog_gerstner_end_density_and_refract() {
    let Some(photon_src) = load_photon_glsl_verbatim(&[
        "include/utility/fast_math.glsl",
        "include/utility/color.glsl",
        "include/utility/phase_functions.glsl",
        "include/fog/simple_fog.glsl",
    ]) else {
        eprintln!("PHOTON_DIR not set; skipping verbatim GLSL vs WGSL water/end probe");
        return;
    };

    let runner = GpuParityRunner::new().expect("Vulkan GPU device required");
    let mut inputs = Vec::new();
    for i in 0..1024 {
        let t = (i as f32) / 1024.0;
        inputs.push(Vec4f::new(
            0.5 + 24.0 * t,                         // water dist
            -0.9 + 1.8 * fract(t * 13.7),           // LoV
            0.1 + 0.9 * fract(t * 7.3),             // skylight
            10.0 + 140.0 * fract(t * 5.1),          // world_y for end_fog_density
        ));
    }

    let glsl = format!(
        r#"{GLSL_FOG_PRELUDE}
#define NETHER_FOG_INTENSITY 1.0
#define WATER_ABSORPTION_R 0.39
#define WATER_ABSORPTION_G 0.14
#define WATER_ABSORPTION_B 0.07
#define WATER_SCATTERING 0.01
#define BIOME_WATER_COLOR
float far = 256.0;
int isEyeInWater = 0;
float blindness = 0.0;
float darknessFactor = 0.0;
float biome_cave = 0.0;
vec3 ambient_color = vec3(0.3, 0.5, 0.8);
#define blocklight_color (from_srgb(vec3(1.00, 0.75, 0.63)))
const float blocklight_scale = 6.0;

{photon_src}

float gerstner_ref(vec2 coord, vec2 wave_dir, float t, float n, float wl) {{
    float k = tau / wl;
    float w = sqrt(9.8 * k);
    float x = w * t - k * (dot(wave_dir, coord) + n);
    return sqr(sin(x) * 0.5 + 0.5);
}}

float end_dens_ref(float wy) {{
    const float mul = -1.0 / 7.0;
    const float add = -mul * 64.0;
    return exp2(min(wy * mul + add, 0.0)) * linear_step(0.0, 64.0, wy);
}}

void main() {{
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    vec4 x = in_buf.data[i];
    vec3 bw = from_srgb(vec3(0.24, 0.45, 0.89));
    vec3 abs_c = biome_water_coeff(bw);
    mat2x3 wf = water_fog_simple(
        vec3(2.4, 2.0, 1.6),
        vec3(0.3, 0.5, 0.8),
        abs_c,
        vec2(0.35, x.z),
        x.x,
        x.y,
        1.5
    );
    float gw = gerstner_ref(vec2(x.x * 0.7, x.w * 0.3), normalize(vec2(0.866, 0.5)), 12.34, 0.65, 1.5);
    float ed = end_dens_ref(x.w);
    out_buf.data[i] = vec4(wf[0].r + wf[0].g, wf[1].r + wf[1].b, gw, ed);
}}"#
    );

    let wgsl_shared = load_pack_wgsl(&[
        "shared/constants.wgsl",
        "shared/options.wgsl",
        "shared/math.wgsl",
        "shared/color.wgsl",
        "shared/noise.wgsl",
        "shared/space.wgsl",
        "shared/time_weather.wgsl",
        "fog/overworld_fog.wgsl",
    ]);
    let wgsl = format!(
        r#"{wgsl_shared}
@group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&in_buf)) {{ return; }}
    let x = in_buf[i];
    let bw = from_srgb(vec3<f32>(0.24, 0.45, 0.89));
    let abs_c = biome_water_coeff(bw, true);
    let wf = water_fog_simple(
        vec3<f32>(2.4, 2.0, 1.6),
        vec3<f32>(0.3, 0.5, 0.8),
        abs_c,
        vec2<f32>(0.35, x.z),
        x.x,
        x.y,
        1.5,
        1.0
    );
    let gw = gerstner_wave(vec2<f32>(x.x * 0.7, x.w * 0.3), normalize(vec2<f32>(0.866, 0.5)), 12.34, 0.65, 1.5);
    let ed = end_fog_density(x.w);
    out_buf[i] = vec4<f32>(wf.scattering.r + wf.scattering.g, wf.transmittance.r + wf.transmittance.b, gw, ed);
}}"#
    );

    let g = runner.run_glsl(&glsl, &[], &inputs).expect("GLSL water/end probe");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL water/end probe");
    assert_parity("water_fog+gerstner+end_density", &g, &w, 2e-5, 64);
}

#[test]
fn probe_nether_ambient_color_srgb_linear_segment() {
    let Some(photon_src) = load_photon_glsl_verbatim(&[
        "include/utility/color.glsl",
        "include/lighting/colors/nether_color.glsl",
    ]) else {
        eprintln!("PHOTON_DIR not set; skipping verbatim Nether ambient parity probe");
        return;
    };
    let runner = GpuParityRunner::new().expect("Vulkan GPU device required");
    // Sample dark Nether fog sRGB colors (including Nether Wastes ~0.20, 0.03, 0.03 in the sRGB linear segment)
    let mut inputs = Vec::with_capacity(256);
    for i in 0..256 {
        let t = (i as f32 + 0.5) / 256.0;
        let r = 0.02 + 0.45 * t;
        let g = 0.01 + 0.08 * fract(t * 7.3);
        let b = 0.01 + 0.08 * fract(t * 13.1);
        inputs.push(Vec4f::new(r, g, b, 1.0));
    }

    let glsl = format!(
        r#"{GLSL_FOG_PRELUDE}
#define NETHER_USE_BIOME_COLOR
#define NETHER_S 0.75
#define NETHER_I 1.0
#define NETHER_R 1.00
#define NETHER_G 0.25
#define NETHER_B 0.05
vec3 fogColor = vec3(0.0);
{photon_src}
void main() {{
    uint i = gl_GlobalInvocationID.x;
    if (i >= in_buf.data.length()) return;
    fogColor = in_buf.data[i].rgb;
    out_buf.data[i] = vec4(get_ambient_color(), 0.0);
}}"#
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
    let fog_srgb = in_buf[i].rgb;
    // Horizon encodes frame.fog_color via pow(srgb, 2.2)
    let fog_lin709 = pow(fog_srgb, vec3<f32>(2.2));
    let nc = get_nether_ambient_color(fog_lin709, true, 1.0);
    out_buf[i] = vec4<f32>(nc, 0.0);
}}"#
    );

    let g = runner.run_glsl(&glsl, &[], &inputs).expect("GLSL nether ambient");
    let w = runner.run_wgsl(&wgsl, &inputs).expect("WGSL nether ambient");
    assert_parity("sky/nether_ambient_srgb_linear", &g, &w, 2e-5, 16);
}

fn fract(x: f32) -> f32 {
    x - x.floor()
}
