// RPhoton CoD AW multi-pass bloom pyramid shared helpers.
// Ported 1:1 from Photon Shaders:
// - program/c5_c10_bloom_downsample.fsh (13-tap overlapping 4x4 box kernel)
// - program/c12_bloom_gaussian_0.fsh & c13_bloom_gaussian_1.fsh (9-tap binomial blur)
// - program/c14_c18_bloom_upsample.fsh (progressive bicubic upsampling)
//
// Atlas layout in bloom_a / bloom_b (960 x 288, rgba16float, 4px inter-tile gutters):
//   Tile 1: origin (  2, 2), size (480, 270)
//   Tile 2: origin (486, 2), size (240, 135)
//   Tile 3: origin (730, 2), size (120,  68)
//   Tile 4: origin (854, 2), size ( 60,  34)
//   Tile 5: origin (918, 2), size ( 30,  17)

const BLOOM_ATLAS_W: f32 = 960.0;
const BLOOM_ATLAS_H: f32 = 288.0;
const BLOOM_ATLAS_RCP: vec2<f32> = vec2<f32>(1.0 / BLOOM_ATLAS_W, 1.0 / BLOOM_ATLAS_H);

const BT1_ORIG: vec2<i32> = vec2<i32>(  2, 2);
const BT1_SIZE: vec2<i32> = vec2<i32>(480, 270);
const BT2_ORIG: vec2<i32> = vec2<i32>(486, 2);
const BT2_SIZE: vec2<i32> = vec2<i32>(240, 135);
const BT3_ORIG: vec2<i32> = vec2<i32>(730, 2);
const BT3_SIZE: vec2<i32> = vec2<i32>(120,  68);
const BT4_ORIG: vec2<i32> = vec2<i32>(854, 2);
const BT4_SIZE: vec2<i32> = vec2<i32>( 60,  34);
const BT5_ORIG: vec2<i32> = vec2<i32>(918, 2);
const BT5_SIZE: vec2<i32> = vec2<i32>( 30,  17);

const BLOOM_UPSAMPLE_WEIGHT: f32 = 0.25 + (0.90 - 0.25) * (0.5 * BLOOM_SPREAD);

fn bloom_in_tile(px: vec2<i32>, orig: vec2<i32>, sz: vec2<i32>) -> bool {
    return px.x >= orig.x && px.x < (orig.x + sz.x) && px.y >= orig.y && px.y < (orig.y + sz.y);
}

fn bloom_tile_uv(px: vec2<i32>, orig: vec2<i32>, sz: vec2<i32>) -> vec2<f32> {
    return (vec2<f32>(px - orig) + vec2<f32>(0.5)) / vec2<f32>(sz);
}

var<private> BLOOM_BINOMIAL_9: array<f32, 5> = array<f32, 5>(
    0.2734375, 0.21875, 0.109375, 0.03125, 0.00390625
);

// CoD Advanced Warfare 13-tap 6x6 downsample filter on a full texture [0, 1]^2
fn bloom_cod_downsample_full(
    tex: texture_2d<f32>,
    samp: sampler,
    uv_in: vec2<f32>,
    src_px: vec2<f32>
) -> vec3<f32> {
    let pad = 2.5 * src_px;
    let u = clamp(uv_in, pad, vec2<f32>(1.0) - pad);

    var acc = textureSampleLevel(tex, samp, u, 0.0).rgb * 0.125;
    acc += textureSampleLevel(tex, samp, u + vec2<f32>( 1.0,  1.0) * src_px, 0.0).rgb * 0.125;
    acc += textureSampleLevel(tex, samp, u + vec2<f32>(-1.0,  1.0) * src_px, 0.0).rgb * 0.125;
    acc += textureSampleLevel(tex, samp, u + vec2<f32>( 1.0, -1.0) * src_px, 0.0).rgb * 0.125;
    acc += textureSampleLevel(tex, samp, u + vec2<f32>(-1.0, -1.0) * src_px, 0.0).rgb * 0.125;

    acc += textureSampleLevel(tex, samp, u + vec2<f32>( 2.0,  0.0) * src_px, 0.0).rgb * 0.0625;
    acc += textureSampleLevel(tex, samp, u + vec2<f32>(-2.0,  0.0) * src_px, 0.0).rgb * 0.0625;
    acc += textureSampleLevel(tex, samp, u + vec2<f32>( 0.0,  2.0) * src_px, 0.0).rgb * 0.0625;
    acc += textureSampleLevel(tex, samp, u + vec2<f32>( 0.0, -2.0) * src_px, 0.0).rgb * 0.0625;

    acc += textureSampleLevel(tex, samp, u + vec2<f32>( 2.0,  2.0) * src_px, 0.0).rgb * 0.03125;
    acc += textureSampleLevel(tex, samp, u + vec2<f32>(-2.0,  2.0) * src_px, 0.0).rgb * 0.03125;
    acc += textureSampleLevel(tex, samp, u + vec2<f32>( 2.0, -2.0) * src_px, 0.0).rgb * 0.03125;
    acc += textureSampleLevel(tex, samp, u + vec2<f32>(-2.0, -2.0) * src_px, 0.0).rgb * 0.03125;
    return max0_3(acc);
}

// Sample an atlas tile with strict interior clamping (zero cross-tile bleed)
fn bloom_sample_tile_clamped(
    tex: texture_2d<f32>,
    samp: sampler,
    orig: vec2<i32>,
    sz: vec2<i32>,
    local_uv: vec2<f32>
) -> vec3<f32> {
    let sz_f = vec2<f32>(sz);
    let min_px = vec2<f32>(orig) + vec2<f32>(0.5);
    let max_px = vec2<f32>(orig + sz) - vec2<f32>(0.5);
    let px = clamp(vec2<f32>(orig) + local_uv * sz_f, min_px, max_px);
    return max0_3(textureSampleLevel(tex, samp, px * BLOOM_ATLAS_RCP, 0.0).rgb);
}

// CoD AW 13-tap downsample reading from a sub-tile inside bloom_a / bloom_b
fn bloom_cod_downsample_tile(
    tex: texture_2d<f32>,
    samp: sampler,
    orig: vec2<i32>,
    sz: vec2<i32>,
    local_uv: vec2<f32>
) -> vec3<f32> {
    let sz_f = vec2<f32>(sz);
    let d1 = vec2<f32>(1.0) / sz_f;
    let d2 = vec2<f32>(2.0) / sz_f;

    var acc = bloom_sample_tile_clamped(tex, samp, orig, sz, local_uv) * 0.125;
    acc += bloom_sample_tile_clamped(tex, samp, orig, sz, local_uv + vec2<f32>( d1.x,  d1.y)) * 0.125;
    acc += bloom_sample_tile_clamped(tex, samp, orig, sz, local_uv + vec2<f32>(-d1.x,  d1.y)) * 0.125;
    acc += bloom_sample_tile_clamped(tex, samp, orig, sz, local_uv + vec2<f32>( d1.x, -d1.y)) * 0.125;
    acc += bloom_sample_tile_clamped(tex, samp, orig, sz, local_uv + vec2<f32>(-d1.x, -d1.y)) * 0.125;

    acc += bloom_sample_tile_clamped(tex, samp, orig, sz, local_uv + vec2<f32>( d2.x,  0.0)) * 0.0625;
    acc += bloom_sample_tile_clamped(tex, samp, orig, sz, local_uv + vec2<f32>(-d2.x,  0.0)) * 0.0625;
    acc += bloom_sample_tile_clamped(tex, samp, orig, sz, local_uv + vec2<f32>( 0.0,  d2.y)) * 0.0625;
    acc += bloom_sample_tile_clamped(tex, samp, orig, sz, local_uv + vec2<f32>( 0.0, -d2.y)) * 0.0625;

    acc += bloom_sample_tile_clamped(tex, samp, orig, sz, local_uv + vec2<f32>( d2.x,  d2.y)) * 0.03125;
    acc += bloom_sample_tile_clamped(tex, samp, orig, sz, local_uv + vec2<f32>(-d2.x,  d2.y)) * 0.03125;
    acc += bloom_sample_tile_clamped(tex, samp, orig, sz, local_uv + vec2<f32>( d2.x, -d2.y)) * 0.03125;
    acc += bloom_sample_tile_clamped(tex, samp, orig, sz, local_uv + vec2<f32>(-d2.x, -d2.y)) * 0.03125;
    return max0_3(acc);
}

// 9-tap horizontal binomial Gaussian blur within tile bounds (1:1 with Photon c12)
fn bloom_blur_h_tile(
    tex: texture_2d<f32>,
    texel: vec2<i32>,
    orig: vec2<i32>,
    sz: vec2<i32>
) -> vec3<f32> {
    let min_x = orig.x;
    let max_x = orig.x + sz.x - 1;
    var acc = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var i: i32 = -4; i <= 4; i = i + 1) {
        let px = clamp(texel.x + i, min_x, max_x);
        let w = BLOOM_BINOMIAL_9[abs(i)];
        acc += max0_3(textureLoad(tex, vec2<i32>(px, texel.y), 0).rgb) * w;
        wsum += w;
    }
    return acc * rcp(max(wsum, EPS));
}

// 9-tap vertical binomial Gaussian blur within tile bounds (1:1 with Photon c13)
fn bloom_blur_v_tile(
    tex: texture_2d<f32>,
    texel: vec2<i32>,
    orig: vec2<i32>,
    sz: vec2<i32>
) -> vec3<f32> {
    let min_y = orig.y;
    let max_y = orig.y + sz.y - 1;
    var acc = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var i: i32 = -4; i <= 4; i = i + 1) {
        let py = clamp(texel.y + i, min_y, max_y);
        let w = BLOOM_BINOMIAL_9[abs(i)];
        acc += max0_3(textureLoad(tex, vec2<i32>(texel.x, py), 0).rgb) * w;
        wsum += w;
    }
    return acc * rcp(max(wsum, EPS));
}

// Clamped 4-tap bicubic B-spline upsample from an atlas tile (1:1 with Photon bicubic_filter)
fn bloom_bicubic_tile(
    tex: texture_2d<f32>,
    samp: sampler,
    orig: vec2<i32>,
    sz: vec2<i32>,
    local_uv: vec2<f32>
) -> vec3<f32> {
    let sz_f = vec2<f32>(sz);
    var coord = clamp01_2(local_uv) * sz_f - vec2<f32>(0.5);
    let fxy = fract(coord);
    coord -= fxy;

    let xw = bicubic_weights(fxy.x);
    let yw = bicubic_weights(fxy.y);

    let c = coord.xxyy + vec4<f32>(-0.5, 1.5, -0.5, 1.5);
    let s = vec4<f32>(xw.xz + xw.yw, yw.xz + yw.yw);
    let px_off = c + vec4<f32>(xw.yw, yw.yw) / s;

    let orig_f = vec2<f32>(orig);
    let min_px = orig_f + vec2<f32>(0.5);
    let max_px = orig_f + sz_f - vec2<f32>(0.5);

    let p0 = clamp(orig_f + px_off.xz, min_px, max_px) * BLOOM_ATLAS_RCP;
    let p1 = clamp(orig_f + px_off.yz, min_px, max_px) * BLOOM_ATLAS_RCP;
    let p2 = clamp(orig_f + px_off.xw, min_px, max_px) * BLOOM_ATLAS_RCP;
    let p3 = clamp(orig_f + px_off.yw, min_px, max_px) * BLOOM_ATLAS_RCP;

    let s0 = textureSampleLevel(tex, samp, p0, 0.0).rgb;
    let s1 = textureSampleLevel(tex, samp, p1, 0.0).rgb;
    let s2 = textureSampleLevel(tex, samp, p2, 0.0).rgb;
    let s3 = textureSampleLevel(tex, samp, p3, 0.0).rgb;

    let sx = s.x / (s.x + s.y);
    let sy = s.z / (s.z + s.w);
    return max0_3(mix(mix(s3, s2, sx), mix(s1, s0, sx), sy));
}

// Smooth 2D Gaussian-filtered Tile 0 sample (5 bilinear taps = exact 9-tap separable kernel on half-res)
fn bloom_sample_t0_smooth(
    tex: texture_2d<f32>,
    samp: sampler,
    uv: vec2<f32>
) -> vec3<f32> {
    let dims = vec2<f32>(textureDimensions(tex, 0));
    let px = vec2<f32>(1.0) / max(dims, vec2<f32>(1.0));
    let pad = 2.0 * px;
    let u = clamp(uv, pad, vec2<f32>(1.0) - pad);
    let o = vec2<f32>(1.3846154) * px;

    var acc = textureSampleLevel(tex, samp, u, 0.0).rgb * 0.22702703;
    acc += textureSampleLevel(tex, samp, u + vec2<f32>( o.x,  o.y), 0.0).rgb * 0.19324324;
    acc += textureSampleLevel(tex, samp, u + vec2<f32>(-o.x,  o.y), 0.0).rgb * 0.19324324;
    acc += textureSampleLevel(tex, samp, u + vec2<f32>( o.x, -o.y), 0.0).rgb * 0.19324324;
    acc += textureSampleLevel(tex, samp, u + vec2<f32>(-o.x, -o.y), 0.0).rgb * 0.19324324;
    return max0_3(acc);
}
