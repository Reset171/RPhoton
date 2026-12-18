// RPhoton [[post]] pass 22 (fragment -> previous):
// FidelityFX Contrast Adaptive Sharpening (CAS) in sRGB + 8-bit Bayer dithering.
// Ported 1:1 from Photon Shaders program/final.fsh.
// Returns linear BT.709 for Horizon's [tonemap] output stage.

fn cas_min5(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>, e: vec3<f32>) -> vec3<f32> {
    return min(a, min(b, min(c, min(d, e))));
}

fn cas_max5(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>, e: vec3<f32>) -> vec3<f32> {
    return max(a, max(b, max(c, max(d, e))));
}

fn cas_fetch_srgb(texel: vec2<i32>, max_t: vec2<i32>) -> vec3<f32> {
    return srgb_eotf(max0_3(textureLoad(previous, clamp(texel, vec2<i32>(0), max_t), 0).rgb));
}

fn post(input: PostInput) -> vec4<f32> {
    if (debug_view != 0u) {
        return input.color;
    }

    if (!cas_on) {
        return vec4<f32>(clamp01_3(input.color.rgb), 1.0);
    }

    let dims = vec2<i32>(textureDimensions(previous, 0));
    let max_t = dims - vec2<i32>(1);
    let texel = clamp(vec2<i32>(floor(input.pixel)), vec2<i32>(0), max_t);

    let a = cas_fetch_srgb(texel + vec2<i32>(-1, -1), max_t);
    let b = cas_fetch_srgb(texel + vec2<i32>( 0, -1), max_t);
    let c = cas_fetch_srgb(texel + vec2<i32>( 1, -1), max_t);
    let d = cas_fetch_srgb(texel + vec2<i32>(-1,  0), max_t);
    let e = cas_fetch_srgb(texel, max_t);
    let f = cas_fetch_srgb(texel + vec2<i32>( 1,  0), max_t);
    let g = cas_fetch_srgb(texel + vec2<i32>(-1,  1), max_t);
    let h = cas_fetch_srgb(texel + vec2<i32>( 0,  1), max_t);
    let i = cas_fetch_srgb(texel + vec2<i32>( 1,  1), max_t);

    var min_color = cas_min5(d, e, f, b, h);
    min_color += cas_min5(min_color, a, c, g, i);

    var max_color = cas_max5(d, e, f, b, h);
    max_color += cas_max5(max_color, a, c, g, i);

    let sharpness = cas_intensity * 2.0 - 1.0;
    var w = clamp01_3(min(min_color, vec3<f32>(2.0) - max_color) / max(max_color, vec3<f32>(EPS)));
    w = vec3<f32>(1.0) - sqr3(vec3<f32>(1.0) - w);
    w *= -1.0 / mix(8.0, 5.0, sharpness);

    let weight_sum = vec3<f32>(1.0) + 4.0 * w;
    var out_srgb = clamp01_3((b + d + f + h) * w + e) / weight_sum;

    if (frame.hdr == 0u) {
        out_srgb = dither_8bit_v3(out_srgb, bayer16(vec2<f32>(texel)));
    }

    return vec4<f32>(clamp01_3(srgb_eotf_inv(out_srgb)), 1.0);
}
