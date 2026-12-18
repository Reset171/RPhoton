// RPhoton [[post]] pass 14 (fragment, output = "bloom_b"):
// Preserve Tiles 1..3 + V-blur Tile 4 + H-blur Tile 5 (from bloom_a).

fn post(input: PostInput) -> vec4<f32> {
    if (!bloom_on || debug_view != 0u) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let px = vec2<i32>(floor(input.pixel));
    if (bloom_in_tile(px, BT4_ORIG, BT4_SIZE)) {
        return vec4<f32>(bloom_blur_v_tile(bloom_a, px, BT4_ORIG, BT4_SIZE), 1.0);
    }
    if (bloom_in_tile(px, BT5_ORIG, BT5_SIZE)) {
        return vec4<f32>(bloom_blur_h_tile(bloom_a, px, BT5_ORIG, BT5_SIZE), 1.0);
    }
    return textureLoad(bloom_a, px, 0);
}
