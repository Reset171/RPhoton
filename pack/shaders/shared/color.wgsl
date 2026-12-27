// RPhoton color space conversions & utility transforms.
// Ported 1:1 from Photon Shaders include/utility/color.glsl.
//
// IMPORTANT: Photon computes internally in linear Rec. 2020 (working space),
// while Horizon Shader API 0.2 stages receive and return linear BT.709 (Rec. 709).
// Matrix multiplication convention matches Photon GLSL: row-vector * mat3x3.

const LUMINANCE_REC709: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
const LUMINANCE_REC2020: vec3<f32> = vec3<f32>(0.2627, 0.6780, 0.0593);
const LUMINANCE_AP1: vec3<f32> = vec3<f32>(0.2722, 0.6741, 0.0537);

const PRIMARY_WAVELENGTHS_REC2020: vec3<f32> = vec3<f32>(660.0, 550.0, 440.0);

const XYZ_TO_REC709: mat3x3<f32> = mat3x3<f32>(
     3.2406, -1.5372, -0.4986,
    -0.9689,  1.8758,  0.0415,
     0.0557, -0.2040,  1.0570
);

const REC709_TO_XYZ: mat3x3<f32> = mat3x3<f32>(
    0.4124, 0.3576, 0.1805,
    0.2126, 0.7152, 0.0722,
    0.0193, 0.1192, 0.9505
);

const XYZ_TO_REC2020: mat3x3<f32> = mat3x3<f32>(
     1.7166084, -0.3556621, -0.2533601,
    -0.6666829,  1.6164776,  0.0157685,
     0.0176422, -0.0427763,  0.94222867
);

const REC2020_TO_XYZ: mat3x3<f32> = mat3x3<f32>(
    0.6369736, 0.1446172, 0.1688585,
    0.2627066, 0.6779996, 0.0592938,
    0.0000000, 0.0280728, 1.0608437
);

const REC709_TO_REC2020: mat3x3<f32> = REC709_TO_XYZ * XYZ_TO_REC2020;
const REC2020_TO_REC709: mat3x3<f32> = REC2020_TO_XYZ * XYZ_TO_REC709;

const XYZ_TO_AP1: mat3x3<f32> = mat3x3<f32>(
     1.6410233797, -0.3248032942, -0.2364246952,
    -0.6636628587,  1.6153315917,  0.0167563477,
     0.0117218943, -0.0082844420,  0.9883948585
);

const REC2020_TO_AP1_UNLIT: mat3x3<f32> = REC2020_TO_XYZ * XYZ_TO_AP1;

// Convert Horizon API 0.2 linear BT.709 into Photon working linear Rec. 2020
fn rec709_to_working(c: vec3<f32>) -> vec3<f32> {
    return c * REC709_TO_REC2020;
}

// Convert Photon working linear Rec. 2020 back into Horizon API 0.2 linear BT.709
fn working_to_rec709(c: vec3<f32>) -> vec3<f32> {
    return c * REC2020_TO_REC709;
}

// Convert a gamma-2.2 sRGB constant directly to Photon working linear Rec. 2020
fn from_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(max0_3(c), vec3<f32>(2.2)) * REC709_TO_REC2020;
}

fn luminance_working(c: vec3<f32>) -> f32 {
    return dot(c, LUMINANCE_REC2020);
}

// Photon fast sRGB transfer functions
fn srgb_eotf(linear: vec3<f32>) -> vec3<f32> {
    let l = max0_3(linear);
    return 1.14374 * (-0.126893 * l + sqrt(l));
}

fn srgb_eotf_inv(srgb: vec3<f32>) -> vec3<f32> {
    return srgb * (srgb * (srgb * 0.305306011 + 0.682171111) + 0.012522878);
}

// RGB <-> HSL (exact match to Photon color.glsl)
fn rgb_to_hsl(c: vec3<f32>) -> vec3<f32> {
    let K = vec4<f32>(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    let p = mix(vec4<f32>(c.bg, K.wz), vec4<f32>(c.gb, K.xy), step(c.b, c.g));
    let q = mix(vec4<f32>(p.xyw, c.r), vec4<f32>(c.r, p.yzx), step(p.x, c.r));
    let d = q.x - min(q.w, q.y);
    let e_val = 1e-6;
    return vec3<f32>(abs(q.z + (q.w - q.y) / (6.0 * d + e_val)), d / (q.x + e_val), q.x);
}

fn hsl_to_rgb(c_in: vec3<f32>) -> vec3<f32> {
    let K = vec4<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    let cy = clamp01(c_in.y);
    let cz = clamp01(c_in.z);
    let p = abs(fract(vec3<f32>(c_in.x) + K.xyz) * 6.0 - K.www);
    return cz * mix(K.xxx, clamp01_3(p - K.xxx), cy);
}

// RGB <-> YCoCg
fn rgb_to_ycocg(rgb: vec3<f32>) -> vec3<f32> {
    let cm = mat3x3<f32>(
         0.25, 0.5,  0.25,
         0.5,  0.0, -0.5,
        -0.25, 0.5, -0.25
    );
    return rgb * cm;
}

fn ycocg_to_rgb(ycocg: vec3<f32>) -> vec3<f32> {
    let tmp = ycocg.x - ycocg.z;
    return vec3<f32>(tmp + ycocg.y, ycocg.x + ycocg.z, tmp - ycocg.y);
}

// XYZ <-> CIE LAB
fn cie_lab_f(t: f32) -> f32 {
    let delta = 6.0 / 29.0;
    if (t > cube(delta)) {
        return pow(max0(t), rcp(3.0));
    }
    return rcp(3.0 * delta * delta) * t + (4.0 / 29.0);
}

fn cie_lab_f_inv(t: f32) -> f32 {
    let delta = 6.0 / 29.0;
    if (t > delta) {
        return cube(t);
    }
    return (3.0 * delta * delta) * (t - (4.0 / 29.0));
}

fn xyz_to_lab(xyz_in: vec3<f32>) -> vec3<f32> {
    let xyz = xyz_in / vec3<f32>(95.0489, 100.0, 108.8840);
    let f = vec3<f32>(cie_lab_f(xyz.x), cie_lab_f(xyz.y), cie_lab_f(xyz.z));
    return vec3<f32>(116.0 * f.y - 16.0, 500.0 * (f.x - f.y), 200.0 * (f.y - f.z));
}

fn lab_to_xyz(lab: vec3<f32>) -> vec3<f32> {
    let xyz_n = vec3<f32>(95.0489, 100.0, 108.8840);
    let y = lab.x * rcp(116.0) + (16.0 / 116.0);
    let f_inv = vec3<f32>(
        cie_lab_f_inv(y + lab.y * rcp(500.0)),
        cie_lab_f_inv(y),
        cie_lab_f_inv(y - lab.z * rcp(200.0))
    );
    return xyz_n * f_inv;
}

// Blackbody radiation spectrum in Photon working primaries
fn blackbody(temperature: f32) -> vec3<f32> {
    let lambda = PRIMARY_WAVELENGTHS_REC2020;
    let lambda2 = lambda * lambda;
    let lambda5 = lambda2 * lambda2 * lambda;
    let h = 6.63e-16;
    let k = 1.38e-5;
    let c = 3.0e17;
    let a = lambda5 / (2.0 * h * c * c);
    let b = (h * c) / (k * lambda);
    let d = exp(b / temperature);
    let rgb = a * d - a;
    return min_of3(rgb) / rgb;
}

fn isolate_hue(hsl: vec3<f32>, center: f32, width: f32) -> f32 {
    if (hsl.y < 1e-2 || hsl.z < 1e-2) {
        return 0.0;
    }
    return pulse_periodic(hsl.x * 360.0, center, width, 360.0);
}

// --- Shared Photon blocklight color & falloff (used by diffuse.wgsl & rt_common.wgsl) ---

fn get_blocklight_color_base(bl_i: f32) -> vec3<f32> {
    return from_srgb(vec3<f32>(1.00, 0.75, 0.63)) * bl_i;
}

fn get_blocklight_falloff(
    blocklight: f32,
    skylight: f32,
    ao: f32,
    time_noon: f32,
    darkness_factor: f32,
    time_sec: f32
) -> f32 {
    if (blocklight <= 0.0) {
        return 0.0;
    }
    var falloff = pow8(blocklight) + 0.18 * sqr(blocklight) + 0.16 * dampen(blocklight);
    falloff *= mix(cube(ao), 1.0, clamp01(falloff));
    if (darkness_factor > 0.0) {
        falloff *= mix(
            1.0,
            ao * dampen(abs(cos(2.0 * time_sec))) * 0.67 + 0.2,
            darkness_factor
        );
    }
    falloff *= 1.0 - 0.2 * time_noon * skylight - 0.2 * skylight;
    falloff += min(2.7 * pow12(blocklight), 0.9);
    falloff *= smoothstep(0.0, 0.125, blocklight);
    return falloff;
}

// Undo per-emitter vanilla light-level compensation encoded in [[lights]] for direct RT emitters.
fn lpv_level_comp(level: f32) -> f32 {
    return min(exp((1.0 / 3.0) * (14.0 - level)), 10.0);
}
