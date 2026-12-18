// RPhoton [[post]] pass 21 (fragment -> previous):
// FXAA v3.11 edge antialiasing.
// Ported 1:1 from Photon Shaders program/c21_fxaa.fsh.

const FXAA_MAX_ITERATIONS: i32 = 12;
const FXAA_EDGE_THRESHOLD_MIN: f32 = 0.0312;
const FXAA_EDGE_THRESHOLD_MAX: f32 = 0.125;
const FXAA_SUBPIXEL_QUALITY: f32 = 0.75;

var<private> FXAA_QUALITY: array<f32, 12> = array<f32, 12>(
    1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 4.0, 8.0
);

fn fxaa_luma(rgb: vec3<f32>) -> f32 {
    return sqrt(max0(dot(rgb, LUMINANCE_REC709)));
}

fn fxaa_min5(a: f32, b: f32, c: f32, d: f32, e: f32) -> f32 {
    return min(a, min(b, min(c, min(d, e))));
}

fn fxaa_max5(a: f32, b: f32, c: f32, d: f32, e: f32) -> f32 {
    return max(a, max(b, max(c, max(d, e))));
}

fn fxaa_fetch(texel: vec2<i32>, max_t: vec2<i32>) -> vec3<f32> {
    return textureLoad(previous, clamp(texel, vec2<i32>(0), max_t), 0).rgb;
}

fn post(input: PostInput) -> vec4<f32> {
    if (!fxaa_on || debug_view != 0u) {
        return input.color;
    }

    let dims = vec2<i32>(textureDimensions(previous, 0));
    let max_t = dims - vec2<i32>(1);
    let view_px = vec2<f32>(1.0) / max(vec2<f32>(dims), vec2<f32>(1.0));
    let texel = clamp(vec2<i32>(floor(input.pixel)), vec2<i32>(0), max_t);

    let a = fxaa_fetch(texel + vec2<i32>(-1,  1), max_t);
    let b = fxaa_fetch(texel + vec2<i32>( 0,  1), max_t);
    let c = fxaa_fetch(texel + vec2<i32>( 1,  1), max_t);
    let d = fxaa_fetch(texel + vec2<i32>(-1,  0), max_t);
    let e = fxaa_fetch(texel, max_t);
    let f = fxaa_fetch(texel + vec2<i32>( 1,  0), max_t);
    let g = fxaa_fetch(texel + vec2<i32>(-1, -1), max_t);
    let h = fxaa_fetch(texel + vec2<i32>( 0, -1), max_t);
    let i = fxaa_fetch(texel + vec2<i32>( 1, -1), max_t);

    let luma = fxaa_luma(e);
    let luma_u = fxaa_luma(b);
    let luma_l = fxaa_luma(d);
    let luma_r = fxaa_luma(f);
    let luma_d = fxaa_luma(h);

    let luma_min = fxaa_min5(luma, luma_d, luma_u, luma_l, luma_r);
    let luma_max = fxaa_max5(luma, luma_d, luma_u, luma_l, luma_r);
    let luma_range = luma_max - luma_min;

    if (luma_range < max(FXAA_EDGE_THRESHOLD_MIN, luma_max * FXAA_EDGE_THRESHOLD_MAX)) {
        return vec4<f32>(e, 1.0);
    }

    let luma_ul = fxaa_luma(a);
    let luma_ur = fxaa_luma(c);
    let luma_dl = fxaa_luma(g);
    let luma_dr = fxaa_luma(i);

    let luma_horizontal = luma_d + luma_u;
    let luma_vertical = luma_l + luma_r;

    let luma_left_corners = luma_dl + luma_ul;
    let luma_down_corners = luma_dl + luma_dr;
    let luma_right_corners = luma_dr + luma_ur;
    let luma_up_corners = luma_ul + luma_ur;

    let edge_horizontal = abs(-2.0 * luma_l + luma_left_corners)
        + abs(-2.0 * luma + luma_vertical) * 2.0
        + abs(-2.0 * luma_r + luma_right_corners);
    let edge_vertical = abs(-2.0 * luma_u + luma_up_corners)
        + abs(-2.0 * luma + luma_horizontal) * 2.0
        + abs(-2.0 * luma_d + luma_down_corners);

    let is_horizontal = edge_horizontal >= edge_vertical;

    let luma1 = select(luma_l, luma_d, is_horizontal);
    let luma2 = select(luma_r, luma_u, is_horizontal);

    let gradient1 = luma1 - luma;
    let gradient2 = luma2 - luma;
    let is_1_steepest = abs(gradient1) >= abs(gradient2);
    let gradient_scaled = 0.25 * max(abs(gradient1), abs(gradient2));

    var step_length = select(view_px.x, view_px.y, is_horizontal);
    var luma_local_average: f32;
    if (is_1_steepest) {
        step_length = -step_length;
        luma_local_average = 0.5 * (luma1 + luma);
    } else {
        luma_local_average = 0.5 * (luma2 + luma);
    }

    var current_uv = input.uv;
    if (is_horizontal) {
        current_uv.y += step_length * 0.5;
    } else {
        current_uv.x += step_length * 0.5;
    }

    let offset = select(vec2<f32>(0.0, view_px.y), vec2<f32>(view_px.x, 0.0), is_horizontal);
    var uv1 = current_uv - offset;
    var uv2 = current_uv + offset;

    var luma_end_1 = fxaa_luma(textureSampleLevel(previous, linear_sampler, uv1, 0.0).rgb) - luma_local_average;
    var luma_end_2 = fxaa_luma(textureSampleLevel(previous, linear_sampler, uv2, 0.0).rgb) - luma_local_average;

    var reached1 = abs(luma_end_1) >= gradient_scaled;
    var reached2 = abs(luma_end_2) >= gradient_scaled;
    var reached_both = reached1 && reached2;

    if (!reached1) {
        uv1 -= offset;
    }
    if (!reached2) {
        uv2 += offset;
    }

    if (!reached_both) {
        for (var iter: i32 = 2; iter < FXAA_MAX_ITERATIONS; iter = iter + 1) {
            if (!reached1) {
                luma_end_1 = fxaa_luma(textureSampleLevel(previous, linear_sampler, uv1, 0.0).rgb) - luma_local_average;
            }
            if (!reached2) {
                luma_end_2 = fxaa_luma(textureSampleLevel(previous, linear_sampler, uv2, 0.0).rgb) - luma_local_average;
            }
            reached1 = abs(luma_end_1) >= gradient_scaled;
            reached2 = abs(luma_end_2) >= gradient_scaled;
            reached_both = reached1 && reached2;
            if (!reached1) {
                uv1 -= offset * FXAA_QUALITY[iter];
            }
            if (!reached2) {
                uv2 += offset * FXAA_QUALITY[iter];
            }
            if (reached_both) {
                break;
            }
        }
    }

    let distance1 = select(input.uv.y - uv1.y, input.uv.x - uv1.x, is_horizontal);
    let distance2 = select(uv2.y - input.uv.y, uv2.x - input.uv.x, is_horizontal);

    let is_direction_1 = distance1 < distance2;
    let distance_final = min(distance1, distance2);
    let edge_thickness = max(distance1 + distance2, EPS);
    let pixel_offset = -distance_final / edge_thickness + 0.5;

    let is_luma_center_smaller = luma < luma_local_average;
    let end_luma = select(luma_end_2, luma_end_1, is_direction_1);
    let correct_variation = (end_luma < 0.0) != is_luma_center_smaller;
    var final_offset = select(0.0, pixel_offset, correct_variation);

    let luma_average = rcp(12.0) * (2.0 * (luma_horizontal + luma_vertical) + luma_left_corners + luma_right_corners);
    let sub1 = clamp01(abs(luma_average - luma) / max(luma_range, EPS));
    let sub2 = (-2.0 * sub1 + 3.0) * sub1 * sub1;
    let sub_final = sub2 * sub2 * FXAA_SUBPIXEL_QUALITY;
    final_offset = max(final_offset, sub_final);

    var final_uv = input.uv;
    if (is_horizontal) {
        final_uv.y += final_offset * step_length;
    } else {
        final_uv.x += final_offset * step_length;
    }

    let resolved = textureSampleLevel(previous, linear_sampler, clamp01_2(final_uv), 0.0).rgb;
    return vec4<f32>(clamp01_3(resolved), 1.0);
}
