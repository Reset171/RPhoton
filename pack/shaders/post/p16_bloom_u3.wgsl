// RPhoton [[post]] pass 16 (fragment, output = "bloom_a"):
// Preserve Tiles 1..2 + progressive bicubic upsample Tile 4 -> Tile 3 (from bloom_b).

fn post(input: PostInput) -> vec4<f32> {
    if (!bloom_on || debug_view != 0u) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let px = vec2<i32>(floor(input.pixel));
    if (bloom_in_tile(px, BT3_ORIG, BT3_SIZE)) {
        let dst = max0_3(textureLoad(bloom_b, px, 0).rgb);
        let uv = bloom_tile_uv(px, BT3_ORIG, BT3_SIZE);
        let src = bloom_sample_tile_clamped(bloom_b, linear_sampler, BT4_ORIG, BT4_SIZE, uv);
        return vec4<f32>(mix(dst, src, BLOOM_UPSAMPLE_WEIGHT), 1.0);
    }
    return textureLoad(bloom_b, px, 0);
}
