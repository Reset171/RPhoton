// RPhoton [[post]] pass 3d (fragment, output = "bloom_0", scale = 0.5):
// Cross-tile SVGF À-Trous pass 3 (stride 4) from ao_history -> bloom_0 scratch.

fn post(input: PostInput) -> vec4<f32> {
    return ao_atrous_filter_pass(ao_history, input.uv, 4);
}
