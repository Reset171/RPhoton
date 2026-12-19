// RPhoton physically based BRDF, Fresnel models, GGX spherical area highlight,
// and VNDF importance sampling.
// Ported 1:1 from Photon Shaders: include/lighting/bsdf.glsl & specular_lighting.glsl.
// Pure functions (zero texture/buffer bindings) for direct GLSL vs WGSL GPU parity testing.

fn f0_to_ior(f0: f32) -> f32 {
    let sqrt_f0 = sqrt(max0(f0)) * 0.99999;
    return (1.0 + sqrt_f0) / (1.0 - sqrt_f0);
}

// https://www.gdcvault.com/play/1024478/PBR-Diffuse-Lighting-for-GGX
fn distribution_ggx(NoH_sq: f32, alpha_sq: f32) -> f32 {
    return alpha_sq / (PI * sqr(1.0 - NoH_sq + NoH_sq * alpha_sq));
}

fn v1_smith_ggx(cos_theta: f32, alpha_sq: f32) -> f32 {
    return 1.0
        / (cos_theta
           + sqrt(max0((-cos_theta * alpha_sq + cos_theta) * cos_theta + alpha_sq)));
}

fn v2_smith_ggx(NoL: f32, NoV: f32, alpha_sq: f32) -> f32 {
    let ggx_l = NoV * sqrt(max0((-NoL * alpha_sq + NoL) * NoL + alpha_sq));
    let ggx_v = NoL * sqrt(max0((-NoV * alpha_sq + NoV) * NoV + alpha_sq));
    return 0.5 / max(ggx_l + ggx_v, EPS);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let f = pow5(clamp01(1.0 - cos_theta));
    return vec3<f32>(f) + f0 * (1.0 - f);
}

fn fresnel_dielectric_n(cos_theta: f32, n: f32) -> vec3<f32> {
    let g_sq = sqr(n) + sqr(cos_theta) - 1.0;
    if (g_sq < 0.0) {
        return vec3<f32>(1.0); // Total internal reflection
    }
    let g = sqrt(g_sq);
    let a = g - cos_theta;
    let b = g + cos_theta;
    return vec3<f32>(
        0.5 * sqr(a / b)
        * (1.0 + sqr((b * cos_theta - 1.0) / (a * cos_theta + 1.0)))
    );
}

fn fresnel_dielectric(cos_theta: f32, f0: f32) -> vec3<f32> {
    let n = f0_to_ior(f0);
    return fresnel_dielectric_n(cos_theta, n);
}

fn fresnel_lazanyi_2019(cos_theta: f32, f0: vec3<f32>, f82: vec3<f32>) -> vec3<f32> {
    let a = 17.6513846 * (f0 - f82) + 8.16666667 * (vec3<f32>(1.0) - f0);
    let m = pow5(clamp01(1.0 - cos_theta));
    return clamp01_3(f0 + (vec3<f32>(1.0) - f0) * m - a * cos_theta * (m - m * cos_theta));
}

// Hammon diffuse BRDF modified by Jessie for dielectric Fresnel energy conservation
fn diffuse_hammon(
    albedo: vec3<f32>,
    roughness: f32,
    f0: f32,
    NoL: f32,
    NoV: f32,
    NoH: f32,
    LoV: f32
) -> vec3<f32> {
    if (NoL <= 0.0) {
        return vec3<f32>(0.0);
    }

    let facing = 0.5 * LoV + 0.5;
    let fresnel_nl = fresnel_dielectric(max(NoL, 1e-2), f0).x;
    let fresnel_nv = fresnel_dielectric(max(NoV, 1e-2), f0).x;
    let energy_conservation = 1.0 - (4.0 * sqrt(max0(f0)) + 5.0 * f0 * f0) * (1.0 / 9.0);

    let single_rough = max0(facing) * (-0.2 * facing + 0.45) * (1.0 / max(NoH, EPS) + 2.0);
    let single_smooth = (1.0 - fresnel_nl) * (1.0 - fresnel_nv) / energy_conservation;

    let single = mix(single_smooth, single_rough, roughness) * RCP_PI;
    let multi = 0.1159 * roughness;

    return albedo * multi + vec3<f32>(single);
}

// GGX spherical area light approximation from Horizon: Zero Dawn (Decima)
fn get_NoH_squared(NoL: f32, NoV: f32, LoV: f32, light_radius: f32) -> f32 {
    let radius_cos = cos(light_radius);
    let radius_tan = tan(light_radius);

    let RoL = 2.0 * NoL * NoV - LoV;
    if (RoL >= radius_cos) {
        return 1.0;
    }

    let r_over_length_t = radius_cos * radius_tan * inverseSqrt(max(1.0 - RoL * RoL, EPS));
    var not_r = r_over_length_t * (NoV - RoL * NoL);
    var vot_r = r_over_length_t * (2.0 * NoV * NoV - 1.0 - RoL * LoV);

    let triple = sqrt(
        clamp01(1.0 - NoL * NoL - NoV * NoV - LoV * LoV + 2.0 * NoL * NoV * LoV)
    );

    let NoB_r = r_over_length_t * triple;
    let VoB_r = r_over_length_t * (2.0 * triple * NoV);
    let NoL_vt_r = NoL * radius_cos + NoV + not_r;
    let LoV_vt_r = LoV * radius_cos + 1.0 + vot_r;
    let p = NoB_r * LoV_vt_r;
    let q = NoL_vt_r * LoV_vt_r;
    let s = VoB_r * NoL_vt_r;
    let x_num = q * (-0.5 * p + 0.25 * VoB_r * NoL_vt_r);
    let x_denom = p * p + s * (s - 2.0 * p)
        + NoL_vt_r
            * ((NoL * radius_cos + NoV) * LoV_vt_r * LoV_vt_r
               + q * (-0.5 * (LoV_vt_r + LoV * radius_cos) - 0.5));
    let denom_sq = x_denom * x_denom + x_num * x_num;
    let two_x_1 = select(0.0, 2.0 * x_num / denom_sq, denom_sq > 1e-20);
    let sin_theta = two_x_1 * x_denom;
    let cos_theta = 1.0 - two_x_1 * x_num;
    not_r = cos_theta * not_r + sin_theta * NoB_r;
    vot_r = cos_theta * vot_r + sin_theta * VoB_r;

    let new_NoL = NoL * radius_cos + not_r;
    let new_LoV = LoV * radius_cos + vot_r;
    let NoH_num = NoV + new_NoL;
    let HoH = max(2.0 * new_LoV + 2.0, EPS);

    return clamp01(NoH_num * NoH_num / HoH);
}

fn eval_specular_highlight_raw(
    albedo: vec3<f32>,
    f0: vec3<f32>,
    f82: vec3<f32>,
    roughness: f32,
    is_metal: bool,
    is_hardcoded_metal: bool,
    NoL: f32,
    NoV: f32,
    LoV: f32,
    LoH: f32,
    light_radius: f32,
    skip_new_moon: bool
) -> vec3<f32> {
    const SPECULAR_MAX_VALUE: f32 = 4.0;

    if (skip_new_moon || NoL <= EPS) {
        return vec3<f32>(0.0);
    }

    var fresnel: vec3<f32>;
    if (is_hardcoded_metal) {
        fresnel = fresnel_lazanyi_2019(LoH, f0, f82);
    } else if (is_metal) {
        fresnel = fresnel_schlick(LoH, albedo);
    } else {
        fresnel = fresnel_dielectric(LoH, f0.x);
    }

    if (all(fresnel < vec3<f32>(1e-2))) {
        return vec3<f32>(0.0);
    }

    let albedo_tint = select(vec3<f32>(1.0), albedo, is_hardcoded_metal);
    let NoH_squared = get_NoH_squared(NoL, NoV, LoV, light_radius);
    let alpha_squared = max(roughness * roughness, 1e-6);

    let d = distribution_ggx(NoH_squared, alpha_squared);
    let v = v2_smith_ggx(max(NoL, 1e-2), max(NoV, 1e-2), alpha_squared);

    return min(max0_3((NoL * d * v) * fresnel * albedo_tint), vec3<f32>(SPECULAR_MAX_VALUE));
}

// Improved GGX VNDF importance sampling (Dupuy & Benyoub / zombye 2023)
fn sample_ggx_vndf(viewer_dir_in: vec3<f32>, alpha: vec2<f32>, hash: vec2<f32>) -> vec3<f32> {
    let viewer_dir = normalize(vec3<f32>(alpha * viewer_dir_in.xy, viewer_dir_in.z));
    let phi = TAU * hash.x;
    let cos_theta = fma(1.0 - hash.y, 1.0 + viewer_dir.z, -viewer_dir.z);
    let sin_theta = sqrt(clamp01(1.0 - cos_theta * cos_theta));
    let reflected = vec3<f32>(vec2<f32>(cos(phi), sin(phi)) * sin_theta, cos_theta);
    let halfway = reflected + viewer_dir;
    return normalize(vec3<f32>(alpha * halfway.xy, halfway.z));
}

// --- Pure Subsurface Scattering approximations (shared by diffuse.wgsl & GPU parity probes) ---

const SSS_DENSITY: f32 = 14.0;

fn sss_approx_vps(
    albedo: vec3<f32>,
    sss_amount: f32,
    sheen_amount: f32,
    sss_depth: f32,
    LoV: f32,
    sss_int: f32,
    sheen_on: bool
) -> vec3<f32> {
    if (sss_amount < EPS) {
        return vec3<f32>(0.0);
    }
    var coeff = albedo * inverseSqrt(dot(albedo, LUMINANCE_REC2020) + EPS);
    coeff = 0.75 * clamp01_3(coeff);
    coeff = (vec3<f32>(1.0) - coeff) * (SSS_DENSITY / sss_amount);

    let phase = mix(ISOTROPIC_PHASE, henyey_greenstein_phase(-LoV, 0.7), 0.33);
    let sss_scale = 5.0 * sss_int;
    var sss = (sss_scale * phase * dampen(sss_amount) * PI) * exp2(-coeff * sss_depth);

    if (sheen_on) {
        let sheen = (0.8 * sss_int) * rcp3(albedo + vec3<f32>(EPS))
                  * exp2(-coeff * sss_depth)
                  * henyey_greenstein_phase(-LoV, 0.5)
                  * linear_step(-0.8, -0.2, -LoV);
        sss += sheen * sheen_amount;
    }
    return sss;
}

fn sss_approx_blur(
    albedo: vec3<f32>,
    sheen_amount: f32,
    LoV: f32,
    shadow_x: f32,
    sss_int: f32
) -> vec3<f32> {
    let sss = 0.06 * (5.0 * sss_int) * PI;
    let sheen = 0.8 * rcp3(albedo + vec3<f32>(EPS))
              * henyey_greenstein_phase(-LoV, 0.5)
              * linear_step(-0.8, -0.2, -LoV) * shadow_x;
    return vec3<f32>(sss) + sheen * sheen_amount;
}
