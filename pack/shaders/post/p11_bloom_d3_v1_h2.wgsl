// RPhoton [[post]] pass 11 (fragment, output = "bloom_a"):
// V-blur Tile 1 + H-blur Tile 2 + CoD AW 13-tap downsample Tile 3 (from bloom_b).

fn post(input: PostInput) -> vec4<f32> {
    if (!bloom_on || debug_view != 0u) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let px = vec2<i32>(floor(input.pixel));
    if (bloom_in_tile(px, BT1_ORIG, BT1_SIZE)) {
        return vec4<f32>(bloom_blur_v_tile(bloom_b, px, BT1_ORIG, BT1_SIZE), 1.0);
    }
    if (bloom_in_tile(px, BT2_ORIG, BT2_SIZE)) {
        return vec4<f32>(bloom_blur_h_tile(bloom_b, px, BT2_ORIG, BT2_SIZE), 1.0);
    }
    if (bloom_in_tile(px, BT3_ORIG, BT3_SIZE)) {
        let uv = bloom_tile_uv(px, BT3_ORIG, BT3_SIZE);
        return vec4<f32>(bloom_cod_downsample_tile(bloom_b, linear_sampler, BT2_ORIG, BT2_SIZE, uv), 1.0);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}
