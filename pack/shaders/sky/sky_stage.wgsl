// RPhoton [sky] stage: full Overworld sky in linear Rec. 2020 -> linear BT.709.
// Horizon runs [sky] for skybox dimensions (Overworld); Nether and End sky are drawn
// on depth==0 in [[post]] so all three dimensions render 1:1 with Photon.

fn sky(input: SkyInput) -> vec4<f32> {
    let ray_dir = normalize(input.direction);
    let dither = interleaved_gradient_noise(ray_dir.xz * 512.0 + vec2<f32>(f32(frame.frame_index % 64u)));
    var col_working = vec3<f32>(0.0);
    if (frame.dimension == -1) {
        col_working = render_nether_sky();
    } else if (frame.dimension == 1) {
        col_working = render_end_sky(ray_dir, true);
    } else {
        col_working = render_overworld_sky(ray_dir, dither, true, true);
    }
    return vec4<f32>(max0_3(working_to_rec709(col_working)), 1.0);
}
