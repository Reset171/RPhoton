// RPhoton [tonemap] stage: Photon color grading & Lottes tonemapper (Step 4).
// Full 10-operator catalog, white balance matrix, CAS & HDR calibration in Step 8.
// Ported 1:1 from Photon Shaders program/c19_color_grading.fsh & tonemap_operators.glsl.

fn grade_gain(x: vec3<f32>, k: f32) -> vec3<f32> {
    let s = step(vec3<f32>(0.5), x);
    let a = 0.5 * pow(max0_3(2.0 * mix(x, vec3<f32>(1.0) - x, s)), vec3<f32>(k));
    return mix(a, vec3<f32>(1.0) - a, s);
}

fn grade_input(rgb_in: vec3<f32>) -> vec3<f32> {
    let brightness = 0.83 * grade_brightness;
    let contrast = 1.00 * grade_contrast;
    let saturation = 0.98 * grade_saturation;

    var rgb = rgb_in * brightness;

    const LOG_MIDPOINT: f32 = log2(0.18);
    rgb = log2(rgb + vec3<f32>(EPS));
    rgb = contrast * (rgb - vec3<f32>(LOG_MIDPOINT)) + vec3<f32>(LOG_MIDPOINT);
    rgb = max0_3(exp2(rgb) - vec3<f32>(EPS));

    let lum = dot(rgb, LUMINANCE_REC2020);
    rgb = max0_3(mix(vec3<f32>(lum), rgb, saturation));

    return max0_3(rgb);
}

fn tonemap_lottes(rgb_in: vec3<f32>) -> vec3<f32> {
    const A: f32 = 1.5;
    const D: f32 = 0.91;
    const HDR_MAX: f32 = 8.0;
    const MID_IN: f32 = 0.26;
    const MID_OUT: f32 = 0.32;

    const AD: f32 = A * D;
    const MID_IN_A: f32 = pow(MID_IN, A);
    const HDR_MAX_A: f32 = pow(HDR_MAX, A);
    const MID_IN_AD: f32 = pow(MID_IN, AD);
    const HDR_MAX_AD: f32 = pow(HDR_MAX, AD);
    const DENOM: f32 = (HDR_MAX_AD - MID_IN_AD) * MID_OUT;
    const B: f32 = (-MID_IN_A + HDR_MAX_A * MID_OUT) / DENOM;
    const C: f32 = (HDR_MAX_AD * MID_IN_A - HDR_MAX_A * MID_IN_AD * MID_OUT) / DENOM;

    let x = max0_3(rgb_in);
    return pow(x, vec3<f32>(A)) / (pow(x, vec3<f32>(AD)) * B + vec3<f32>(C));
}

fn grade_output(rgb_in: vec3<f32>) -> vec3<f32> {
    var rgb = sqrt(max0_3(rgb_in));
    var hsl = rgb_to_hsl(rgb);

    let orange = isolate_hue(hsl, 30.0, 20.0);
    hsl.y *= 1.0 + GRADE_ORANGE_SAT_BOOST * orange;

    let teal = isolate_hue(hsl, 210.0, 20.0);
    hsl.y *= 1.0 + GRADE_TEAL_SAT_BOOST * teal;

    let green = isolate_hue(hsl, 90.0, 44.0);
    hsl.x += (GRADE_GREEN_HUE_SHIFT / 360.0) * green;
    hsl.y *= 1.0 + GRADE_GREEN_SAT_BOOST * green;

    rgb = hsl_to_rgb(hsl);
    rgb = grade_gain(rgb, 1.05);
    return sqr3(rgb);
}

fn tonemap(input: TonemapInput) -> vec3<f32> {
    var c = rec709_to_working(max0_3(input.color));
    c = grade_input(c);
    c = tonemap_lottes(c);
    c = clamp01_3(working_to_rec709(c));
    c = grade_output(c);
    return clamp(c, vec3<f32>(0.0), vec3<f32>(frame.headroom));
}
