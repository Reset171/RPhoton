// RPhoton [[post]] pass 8 (fragment, output = "bloom_0", scale = 0.5):
// Tile 0 (half-res) CoD AW 13-tap downsample from TAA HDR linear Rec. 2020 buffer.

fn post(input: PostInput) -> vec4<f32> {
    if (!bloom_on || debug_view != 0u) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let dims = vec2<f32>(textureDimensions(taa_history, 0));
    let src_px = vec2<f32>(1.0) / max(dims, vec2<f32>(1.0));
    let c = bloom_cod_downsample_full(taa_history, linear_sampler, input.uv, src_px);
    return vec4<f32>(c, 1.0);
}
