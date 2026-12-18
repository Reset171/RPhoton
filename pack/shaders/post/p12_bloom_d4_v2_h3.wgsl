// RPhoton [[post]] pass 12 (fragment, output = "bloom_b"):
// Preserve Tile 1 + V-blur Tile 2 + H-blur Tile 3 + CoD AW 13-tap downsample Tile 4 (from bloom_a).

fn post(input: PostInput) -> vec4<f32> {
    if (!bloom_on || debug_view != 0u) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let px = vec2<i32>(floor(input.pixel));
    if (bloom_in_tile(px, BT1_ORIG, BT1_SIZE)) {
        return textureLoad(bloom_a, px, 0);
    }
    if (bloom_in_tile(px, BT2_ORIG, BT2_SIZE)) {
        return vec4<f32>(bloom_blur_v_tile(bloom_a, px, BT2_ORIG, BT2_SIZE), 1.0);
    }
    if (bloom_in_tile(px, BT3_ORIG, BT3_SIZE)) {
        return vec4<f32>(bloom_blur_h_tile(bloom_a, px, BT3_ORIG, BT3_SIZE), 1.0);
    }
    if (bloom_in_tile(px, BT4_ORIG, BT4_SIZE)) {
        let uv = bloom_tile_uv(px, BT4_ORIG, BT4_SIZE);
        return vec4<f32>(bloom_cod_downsample_tile(bloom_a, linear_sampler, BT3_ORIG, BT3_SIZE, uv), 1.0);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}
