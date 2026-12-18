// RPhoton full 10-operator tonemapping catalog, color grading & vignette.
// Ported 1:1 from Photon Shaders:
// - include/post_processing/tonemap_operators.glsl
// - program/c19_color_grading.{vsh,fsh}

fn tonemap_aces_full(rgb_in: vec3<f32>) -> vec3<f32> {
    var rgb = (rgb_in * 1.6) * REC2020_TO_AP0;
    rgb = aces_rrt(rgb);
    rgb = aces_odt(rgb);
    return rgb * AP1_TO_REC2020;
}

fn tonemap_aces_fit(rgb_in: vec3<f32>) -> vec3<f32> {
    var rgb = (rgb_in * 1.6) * REC2020_TO_AP0;
    rgb = rrt_sweeteners(rgb);
    rgb = rrt_and_odt_fit(rgb);
    let grayscale = vec3<f32>(dot(rgb, LUMINANCE_REC2020));
    rgb = mix(grayscale, rgb, ODT_SAT_FACTOR);
    return rgb * AP1_TO_REC2020;
}

fn tonemap_hejl_2015(rgb: vec3<f32>) -> vec3<f32> {
    const WHITE_POINT: f32 = 5.0;
    let vh = vec4<f32>(rgb, WHITE_POINT);
    let va = (1.425 * vh) + vec4<f32>(0.05);
    let vf = ((vh * va + vec4<f32>(0.004)) / (vh * (va + vec4<f32>(0.55)) + vec4<f32>(0.0491))) - vec4<f32>(0.0821);
    return vf.rgb / vf.www;
}

fn tonemap_hejl_burgess(rgb_in: vec3<f32>) -> vec3<f32> {
    var rgb = max0_3(rgb_in);
    rgb = rgb * min(vec3<f32>(1.0), vec3<f32>(1.0) - 0.8 * exp(rcp(-0.004) * rgb));
    rgb = (rgb * (6.2 * rgb + vec3<f32>(0.5))) / (rgb * (6.2 * rgb + vec3<f32>(1.7)) + vec3<f32>(0.06));
    return srgb_eotf_inv(rgb);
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

fn tonemap_uncharted_2_partial(rgb: vec3<f32>) -> vec3<f32> {
    const A: f32 = 0.15;
    const B: f32 = 0.50;
    const C: f32 = 0.10;
    const D: f32 = 0.20;
    const E: f32 = 0.02;
    const F: f32 = 0.30;
    return ((rgb * (A * rgb + vec3<f32>(C * B)) + vec3<f32>(D * E))
        / (rgb * (A * rgb + vec3<f32>(B)) + vec3<f32>(D * F)))
        - vec3<f32>(E / F);
}

fn tonemap_uncharted_2(rgb: vec3<f32>) -> vec3<f32> {
    const EXPOSURE_BIAS: f32 = 2.0;
    let curr = tonemap_uncharted_2_partial(rgb * EXPOSURE_BIAS);
    let white_scale = vec3<f32>(1.0) / tonemap_uncharted_2_partial(vec3<f32>(11.2));
    return curr * white_scale;
}

fn tonemap_tech(rgb: vec3<f32>) -> vec3<f32> {
    var a = rgb * min(vec3<f32>(1.0), vec3<f32>(1.0) - exp((-1.0 / 0.038) * rgb));
    a = mix(a, rgb, rgb * rgb);
    return a / (a + vec3<f32>(0.6));
}

fn tonemap_ozius(rgb_in: vec3<f32>) -> vec3<f32> {
    const A: vec3<f32> = vec3<f32>(0.46, 0.46, 0.46);
    const B: vec3<f32> = vec3<f32>(0.60, 0.60, 0.60);
    var rgb = max0_3(rgb_in) * 1.6;
    let cr = mix(vec3<f32>(dot(rgb, LUMINANCE_AP1)), rgb, 0.5) + vec3<f32>(1.0);
    rgb = pow(max0_3(rgb / (vec3<f32>(1.0) + rgb)), A);
    return pow(max0_3(rgb * rgb * (-2.0 * rgb + vec3<f32>(3.0))), cr / B);
}

fn tonemap_reinhard(rgb: vec3<f32>) -> vec3<f32> {
    return rgb / (rgb + vec3<f32>(1.0));
}

fn tonemap_reinhard_jodie(rgb: vec3<f32>) -> vec3<f32> {
    let r = rgb / (rgb + vec3<f32>(1.0));
    return mix(rgb / (dot(rgb, LUMINANCE_REC2020) + 1.0), r, r);
}

fn apply_tonemap(rgb: vec3<f32>, mode: u32) -> vec3<f32> {
    switch (mode) {
        case 1u: { return tonemap_aces_fit(rgb); }
        case 2u: { return tonemap_aces_full(rgb); }
        case 3u: { return tonemap_hejl_2015(rgb); }
        case 4u: { return tonemap_hejl_burgess(rgb); }
        case 5u: { return tonemap_tech(rgb); }
        case 6u: { return tonemap_uncharted_2(rgb); }
        case 7u: { return tonemap_ozius(rgb); }
        case 8u: { return tonemap_reinhard(rgb); }
        case 9u: { return tonemap_reinhard_jodie(rgb); }
        default: { return tonemap_lottes(rgb); }
    }
}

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

    if (grade_white_balance != 6500) {
        let src_xyz = blackbody(f32(grade_white_balance)) * REC2020_TO_XYZ;
        let dst_xyz = blackbody(6500.0) * REC2020_TO_XYZ;
        let wb_mat = get_chromatic_adaptation_matrix(src_xyz, dst_xyz);
        rgb = ((rgb * REC2020_TO_XYZ) * wb_mat) * XYZ_TO_REC2020;
    }

    return max0_3(rgb);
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

fn compute_vignette(
    uv: vec2<f32>,
    time_sec: f32,
    biome_cave: f32,
    blindness: f32,
    darkness_factor: f32
) -> f32 {
    const VIGNETTE_SIZE: f32 = 16.0;
    let v_intensity = 0.08 * vignette_intensity;
    let darkness_pulse = 1.0 - dampen(abs(cos(2.0 * time_sec)));
    let v_base = max(VIGNETTE_SIZE * (uv.x * uv.y - uv.x) * (uv.x * uv.y - uv.y), 1e-6);
    let power = v_intensity + 0.1 * biome_cave + 0.3 * blindness + 0.2 * darkness_pulse * darkness_factor;
    return pow(v_base, power);
}
