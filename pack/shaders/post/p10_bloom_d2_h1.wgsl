// RPhoton [[post]] pass 10 (fragment, output = "bloom_b"):
// H-blur Tile 1 (from bloom_a) + CoD AW 13-tap downsample Tile 2 (from bloom_a.T1).

fn post(input: PostInput) -> vec4<f32> {
    if (!bloom_on || debug_view != 0u) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let px = vec2<i32>(floor(input.pixel));
    if (bloom_in_tile(px, BT1_ORIG, BT1_SIZE)) {
        return vec4<f32>(bloom_blur_h_tile(bloom_a, px, BT1_ORIG, BT1_SIZE), 1.0);
    }
    if (bloom_in_tile(px, BT2_ORIG, BT2_SIZE)) {
        let uv = bloom_tile_uv(px, BT2_ORIG, BT2_SIZE);
        return vec4<f32>(bloom_cod_downsample_tile(bloom_a, linear_sampler, BT1_ORIG, BT1_SIZE, uv), 1.0);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}
