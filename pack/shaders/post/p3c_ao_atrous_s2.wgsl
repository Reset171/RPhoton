// RPhoton [[post]] pass 3c (fragment, output = "ao_history", scale = 0.5):
// Cross-tile SVGF À-Trous pass 2 (stride 2) from bloom_0 -> ao_history.

fn post(input: PostInput) -> vec4<f32> {
    return ao_atrous_filter_pass(bloom_0, input.uv, 2);
}
