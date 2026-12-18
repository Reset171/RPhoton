// RPhoton ACES 1.3 RRT/ODT, splines, chromatic adaptation & color space matrices.
// Ported 1:1 from Photon Shaders include/post_processing/aces/{matrices,utility,tonescales,aces}.glsl.

const AP0_TO_XYZ: mat3x3<f32> = mat3x3<f32>(
    0.9525523959,  0.0000000000,  0.0000936786,
    0.3439664498,  0.7281660966, -0.0721325464,
    0.0000000000,  0.0000000000,  1.0088251844
);
const XYZ_TO_AP0: mat3x3<f32> = mat3x3<f32>(
     1.0498110175, 0.0000000000, -0.0000974845,
    -0.4959030231, 1.3733130458,  0.0982400361,
     0.0000000000, 0.0000000000,  0.9912520182
);
const AP1_TO_XYZ: mat3x3<f32> = mat3x3<f32>(
     0.6624541811, 0.1340042065, 0.1561876870,
     0.2722287168, 0.6740817658, 0.0536895174,
    -0.0055746495, 0.0040607335, 1.0103391003
);
const D60_TO_D65: mat3x3<f32> = mat3x3<f32>(
     0.9872240000, -0.0061132700, 0.0159533000,
    -0.0075983600,  1.0018600000, 0.0053300200,
     0.0030725700, -0.0050959500, 1.0816800000
);
const D65_TO_D60: mat3x3<f32> = mat3x3<f32>(
     1.0130349240,  0.0061053089, -0.0149709632,
     0.0076982300,  0.9981648318, -0.0050320341,
    -0.0028413125,  0.0046851556,  0.9245066529
);

const AP0_TO_AP1: mat3x3<f32> = AP0_TO_XYZ * XYZ_TO_AP1;
const REC2020_TO_AP0: mat3x3<f32> = REC2020_TO_XYZ * D65_TO_D60 * XYZ_TO_AP0;
const AP1_TO_REC2020: mat3x3<f32> = AP1_TO_XYZ * D60_TO_D65 * XYZ_TO_REC2020;

const BRADFORD_CONE_RESPONSE: mat3x3<f32> = mat3x3<f32>(
     0.89510, -0.75020,  0.03890,
     0.26640,  1.71350, -0.06850,
    -0.16140,  0.03670,  1.02960
);
const BRADFORD_CONE_RESPONSE_INV: mat3x3<f32> = mat3x3<f32>(
     0.9869929055,  0.4323052697, -0.0085286646,
    -0.1470542564,  0.5183602715,  0.0400428217,
     0.1599626517,  0.0492912282,  0.9684866958
);

const RRT_GLOW_GAIN: f32 = 0.1;
const RRT_GLOW_MID: f32 = 0.08;
const RRT_RED_SCALE: f32 = 1.0;
const RRT_RED_PIVOT: f32 = 0.03;
const RRT_RED_HUE: f32 = 0.0;
const RRT_RED_WIDTH: f32 = 135.0;
const RRT_SAT_FACTOR: f32 = 0.96;
const ODT_SAT_FACTOR: f32 = 1.0;
const RRT_GAMMA_CURVE: f32 = 0.96;
const CINEMA_WHITE: f32 = 48.0;
const CINEMA_BLACK: f32 = 0.02;

const ACES_SPLINE_M: mat3x3<f32> = mat3x3<f32>(
     0.5, -1.0, 0.5,
    -1.0,  1.0, 0.5,
     0.5,  0.0, 0.0
);

const RCP_LN_10: f32 = 0.4342944819032518;

fn aces_log10(x: f32) -> f32 {
    return log(x) * RCP_LN_10;
}

fn get_chromatic_adaptation_matrix(src_xyz: vec3<f32>, dst_xyz: vec3<f32>) -> mat3x3<f32> {
    let src_lms = src_xyz * BRADFORD_CONE_RESPONSE;
    let dst_lms = dst_xyz * BRADFORD_CONE_RESPONSE;
    let quotient = dst_lms / src_lms;

    let von_kries = mat3x3<f32>(
        quotient.x, 0.0, 0.0,
        0.0, quotient.y, 0.0,
        0.0, 0.0, quotient.z
    );
    return (BRADFORD_CONE_RESPONSE * von_kries) * BRADFORD_CONE_RESPONSE_INV;
}

fn aces_y_to_lin_cv(y: vec3<f32>, y_max: f32, y_min: f32) -> vec3<f32> {
    return (y - vec3<f32>(y_min)) / (y_max - y_min);
}

fn aces_xyz_to_xy_y(xyz: vec3<f32>) -> vec3<f32> {
    let mul = 1.0 / max(xyz.x + xyz.y + xyz.z, 1e-10);
    return vec3<f32>(xyz.x * mul, xyz.y * mul, xyz.y);
}

fn aces_xy_y_to_xyz(xy_y: vec3<f32>) -> vec3<f32> {
    let mul = xy_y.z / max(xy_y.y, 1e-10);
    return vec3<f32>(xy_y.x * mul, xy_y.z, (1.0 - xy_y.x - xy_y.y) * mul);
}

fn aces_rgb_to_saturation(rgb: vec3<f32>) -> f32 {
    let max_c = max(max_of3(rgb), 1e-10);
    let min_c = max(min_of3(rgb), 1e-10);
    return (max_c - min_c) / max_c;
}

fn aces_rgb_to_hue(rgb: vec3<f32>) -> f32 {
    if (rgb.r == rgb.g && rgb.g == rgb.b) {
        return 0.0;
    }
    var hue = (360.0 / TAU) * atan2(2.0 * rgb.r - rgb.g - rgb.b, sqrt(3.0) * (rgb.g - rgb.b));
    if (hue < 0.0) {
        hue += 360.0;
    }
    return hue;
}

fn aces_rgb_to_yc(rgb: vec3<f32>) -> f32 {
    const YC_RADIUS_WEIGHT: f32 = 1.75;
    let chroma = sqrt(max0(
        rgb.b * (rgb.b - rgb.g) + rgb.g * (rgb.g - rgb.r) + rgb.r * (rgb.r - rgb.b)
    ));
    return rcp(3.0) * (rgb.r + rgb.g + rgb.b + YC_RADIUS_WEIGHT * chroma);
}

fn aces_glow_fwd(yc_in: f32, glow_gain_in: f32, glow_mid: f32) -> f32 {
    if (yc_in <= (2.0 / 3.0) * glow_mid) {
        return glow_gain_in;
    } else if (yc_in >= 2.0 * glow_mid) {
        return 0.0;
    }
    return glow_gain_in * (glow_mid / yc_in - 0.5);
}

fn aces_sigmoid_shaper(x: f32) -> f32 {
    let t = max0(1.0 - abs(0.5 * x));
    let y = 1.0 + sign(x) * (1.0 - t * t);
    return 0.5 * y;
}

fn aces_cubic_basis_shaper_fit(x: f32, width: f32) -> f32 {
    let radius = 0.5 * width;
    if (abs(x) < radius) {
        return sqr(cubic_smooth(1.0 - abs(x) / radius));
    }
    return 0.0;
}

fn aces_center_hue(hue: f32, center_h: f32) -> f32 {
    let hc = hue - center_h;
    if (hc < -180.0) {
        return hc + 360.0;
    } else if (hc > 180.0) {
        return hc - 360.0;
    }
    return hc;
}

fn segmented_spline_c5_fwd(x: f32) -> f32 {
    const SLOPE_LOW: f32 = 0.0;
    const SLOPE_HIGH: f32 = 0.0;
    const LOG_MIN: vec2<f32> = vec2<f32>(log(0.18 * exp2(-15.0)) * RCP_LN_10, log(0.0001) * RCP_LN_10);
    const LOG_MID: vec2<f32> = vec2<f32>(log(0.18) * RCP_LN_10, log(4.8) * RCP_LN_10);
    const LOG_MAX: vec2<f32> = vec2<f32>(log(0.18 * exp2(18.0)) * RCP_LN_10, log(1000.0) * RCP_LN_10);

    var coeff_low = array<f32, 6>(
        -4.0000000000, -4.0000000000, -3.1573765773,
        -0.4852499958,  1.8477324706,  1.8477324706
    );
    var coeff_high = array<f32, 6>(
        -0.7185482425, 2.0810307172, 3.6681241237,
         4.0000000000, 4.0000000000, 4.0000000000
    );

    let log_x = aces_log10(max(x, EPS));
    var log_y: f32;

    if (log_x <= LOG_MIN.x) {
        log_y = log_x * SLOPE_LOW + (LOG_MIN.y - SLOPE_LOW * LOG_MIN.x);
    } else if (log_x < LOG_MID.x) {
        let knot_coord = 3.0 * (log_x - LOG_MIN.x) / (LOG_MID.x - LOG_MIN.x);
        let i = min(u32(max0(knot_coord)), 3u);
        let f = fract(knot_coord);
        let cf = vec3<f32>(coeff_low[i], coeff_low[i + 1u], coeff_low[i + 2u]);
        log_y = dot(vec3<f32>(f * f, f, 1.0), ACES_SPLINE_M * cf);
    } else if (log_x <= LOG_MAX.x) {
        let knot_coord = 3.0 * (log_x - LOG_MID.x) / (LOG_MAX.x - LOG_MID.x);
        let i = min(u32(max0(knot_coord)), 3u);
        let f = fract(knot_coord);
        let cf = vec3<f32>(coeff_high[i], coeff_high[i + 1u], coeff_high[i + 2u]);
        log_y = dot(vec3<f32>(f * f, f, 1.0), ACES_SPLINE_M * cf);
    } else {
        log_y = log_x * SLOPE_HIGH + (LOG_MAX.y - SLOPE_HIGH * LOG_MAX.x);
    }

    return pow(10.0, log_y);
}

fn segmented_spline_c9_fwd(x: f32) -> f32 {
    const SLOPE_LOW: f32 = 0.0;
    const SLOPE_HIGH: f32 = 0.04;
    const LOG_MIN: vec2<f32> = vec2<f32>(-2.5406231880, -1.6989699602);
    const LOG_MID: vec2<f32> = vec2<f32>( 0.6812411547,  0.6812412143);
    const LOG_MAX: vec2<f32> = vec2<f32>( 3.0024764538,  1.6812412739);

    var coeff_low = array<f32, 10>(
        -1.6989700043, -1.6989700043, -1.4779000000, -1.2291000000, -0.8648000000,
        -0.4480000000,  0.0051800000,  0.4511080334,  0.9113744414,  0.9113744414
    );
    var coeff_high = array<f32, 10>(
         0.5154386965, 0.8470437783, 1.1358000000, 1.3802000000, 1.5197000000,
         1.5985000000, 1.6467000000, 1.6746091357, 1.6878733390, 1.6878733390
    );

    let log_x = aces_log10(max(x, EPS));
    var log_y: f32;

    if (log_x <= LOG_MIN.x) {
        log_y = log_x * SLOPE_LOW + (LOG_MIN.y - SLOPE_LOW * LOG_MIN.x);
    } else if (log_x < LOG_MID.x) {
        let knot_coord = 7.0 * (log_x - LOG_MIN.x) / (LOG_MID.x - LOG_MIN.x);
        let i = min(u32(max0(knot_coord)), 7u);
        let f = fract(knot_coord);
        let cf = vec3<f32>(coeff_low[i], coeff_low[i + 1u], coeff_low[i + 2u]);
        log_y = dot(vec3<f32>(f * f, f, 1.0), ACES_SPLINE_M * cf);
    } else if (log_x <= LOG_MAX.x) {
        let knot_coord = 7.0 * (log_x - LOG_MID.x) / (LOG_MAX.x - LOG_MID.x);
        let i = min(u32(max0(knot_coord)), 7u);
        let f = fract(knot_coord);
        let cf = vec3<f32>(coeff_high[i], coeff_high[i + 1u], coeff_high[i + 2u]);
        log_y = dot(vec3<f32>(f * f, f, 1.0), ACES_SPLINE_M * cf);
    } else {
        log_y = log_x * SLOPE_HIGH + (LOG_MAX.y - SLOPE_HIGH * LOG_MAX.x);
    }

    return pow(10.0, log_y);
}

fn rrt_sweeteners(aces_in: vec3<f32>) -> vec3<f32> {
    var aces = aces_in;
    let sat = aces_rgb_to_saturation(aces);
    let yc_in = aces_rgb_to_yc(aces);
    let s = aces_sigmoid_shaper(5.0 * sat - 2.0);
    let added_glow = 1.0 + aces_glow_fwd(yc_in, RRT_GLOW_GAIN * s, RRT_GLOW_MID);
    aces *= added_glow;

    let hue = aces_rgb_to_hue(aces);
    let centered_hue = aces_center_hue(hue, RRT_RED_HUE);
    let hue_weight = aces_cubic_basis_shaper_fit(centered_hue, RRT_RED_WIDTH);
    aces.r = aces.r + hue_weight * sat * (RRT_RED_PIVOT - aces.r) * (1.0 - RRT_RED_SCALE);

    var rgb_pre = max0_3(aces) * AP0_TO_AP1;
    let lum = dot(rgb_pre, LUMINANCE_AP1);
    rgb_pre = mix(vec3<f32>(lum), rgb_pre, RRT_SAT_FACTOR);
    rgb_pre = pow(max0_3(rgb_pre), vec3<f32>(RRT_GAMMA_CURVE));
    return rgb_pre;
}

fn aces_rrt(aces: vec3<f32>) -> vec3<f32> {
    let rgb_pre = rrt_sweeteners(aces);
    return vec3<f32>(
        segmented_spline_c5_fwd(rgb_pre.r),
        segmented_spline_c5_fwd(rgb_pre.g),
        segmented_spline_c5_fwd(rgb_pre.b)
    );
}

fn dark_surround_to_dim_surround(linear_cv: vec3<f32>) -> vec3<f32> {
    const DIM_SURROUND_GAMMA: f32 = 0.9811;
    let xyz = linear_cv * AP1_TO_XYZ;
    var xy_y = aces_xyz_to_xy_y(xyz);
    xy_y.z = pow(max0(xy_y.z), DIM_SURROUND_GAMMA);
    return aces_xy_y_to_xyz(xy_y) * XYZ_TO_AP1;
}

fn aces_odt(rgb_pre: vec3<f32>) -> vec3<f32> {
    let rgb_post = vec3<f32>(
        segmented_spline_c9_fwd(rgb_pre.r),
        segmented_spline_c9_fwd(rgb_pre.g),
        segmented_spline_c9_fwd(rgb_pre.b)
    );
    var linear_cv = aces_y_to_lin_cv(rgb_post, CINEMA_WHITE, CINEMA_BLACK);
    linear_cv = dark_surround_to_dim_surround(linear_cv);
    let lum = dot(linear_cv, LUMINANCE_AP1);
    return mix(vec3<f32>(lum), linear_cv, ODT_SAT_FACTOR);
}

fn rrt_and_odt_fit(rgb: vec3<f32>) -> vec3<f32> {
    let a = rgb * (rgb + vec3<f32>(0.0245786)) - vec3<f32>(0.000090537);
    let b = rgb * (0.983729 * rgb + vec3<f32>(0.4329510)) + vec3<f32>(0.238081);
    return a / b;
}
