// RPhoton [[post]] pass 15 (fragment, output = "bloom_b"):
// Preserve Tiles 1..3 + progressive bicubic upsample Tile 5 -> Tile 4 (from bloom_a).

fn post(input: PostInput) -> vec4<f32> {
    if (!bloom_on || debug_view != 0u) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let px = vec2<i32>(floor(input.pixel));
    if (bloom_in_tile(px, BT4_ORIG, BT4_SIZE)) {
        let dst = max0_3(textureLoad(bloom_a, px, 0).rgb);
        let uv = bloom_tile_uv(px, BT4_ORIG, BT4_SIZE);
        let src = bloom_sample_tile_clamped(bloom_a, linear_sampler, BT5_ORIG, BT5_SIZE, uv);
        return vec4<f32>(mix(dst, src, BLOOM_UPSAMPLE_WEIGHT), 1.0);
    }
    return textureLoad(bloom_a, px, 0);
}
