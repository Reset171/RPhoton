// RPhoton [[post]] pass 9 (fragment, output = "bloom_a"):
// Tile 1 (480x270) CoD AW 13-tap downsample from bloom_0.

fn post(input: PostInput) -> vec4<f32> {
    if (!bloom_on || debug_view != 0u) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let px = vec2<i32>(floor(input.pixel));
    if (bloom_in_tile(px, BT1_ORIG, BT1_SIZE)) {
        let dims = vec2<f32>(textureDimensions(bloom_0, 0));
        let src_px = vec2<f32>(1.0) / max(dims, vec2<f32>(1.0));
        let uv = bloom_tile_uv(px, BT1_ORIG, BT1_SIZE);
        let c = bloom_cod_downsample_full(bloom_0, linear_sampler, uv, src_px);
        return vec4<f32>(c, 1.0);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}
