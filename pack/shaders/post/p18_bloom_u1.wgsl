// RPhoton [[post]] pass 18 (fragment, output = "bloom_a"):
// Progressive bicubic upsample Tile 2 -> Tile 1 (from bloom_b).

fn post(input: PostInput) -> vec4<f32> {
    if (!bloom_on || debug_view != 0u) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let px = vec2<i32>(floor(input.pixel));
    if (bloom_in_tile(px, BT1_ORIG, BT1_SIZE)) {
        let dst = max0_3(textureLoad(bloom_b, px, 0).rgb);
        let uv = bloom_tile_uv(px, BT1_ORIG, BT1_SIZE);
        let src = bloom_sample_tile_clamped(bloom_b, linear_sampler, BT2_ORIG, BT2_SIZE, uv);
        return vec4<f32>(mix(dst, src, BLOOM_UPSAMPLE_WEIGHT), 1.0);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}
