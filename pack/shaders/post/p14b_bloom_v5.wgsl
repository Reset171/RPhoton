// RPhoton [[post]] pass 14b (fragment, output = "bloom_a"):
// Preserve Tiles 1..4 + V-blur Tile 5 (from bloom_b).

fn post(input: PostInput) -> vec4<f32> {
    if (!bloom_on || debug_view != 0u) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let px = vec2<i32>(floor(input.pixel));
    if (bloom_in_tile(px, BT5_ORIG, BT5_SIZE)) {
        return vec4<f32>(bloom_blur_v_tile(bloom_b, px, BT5_ORIG, BT5_SIZE), 1.0);
    }
    return textureLoad(bloom_b, px, 0);
}
