// RPhoton before_world pass 2:
// Generates order-2 Spherical Harmonics skylight (9 RGB bands + irradiance_up) from sky_map
// via 256-thread parallel reduction with 4 KiB workgroup storage (WebGPU-safe).
// Ported 1:1 from Photon Shaders program/d4a_generate_sky_sh.csh.

var<workgroup> shared_sh_band: array<vec3<f32>, 256>;

fn compute(input: ComputeInput) {
    if (!sh_skylight) {
        return;
    }

    let i = input.local;
    let skylight_boost = frame_state_buf[FS_LIGHT_DIRECT].w;
    let world_age = frame_state_buf[FS_TIME_MISC].x;

    let sample_idx = i32(i) + 256 * i32(frame.frame_index % 16u);
    let direction = uniform_hemisphere_sample(vec3<f32>(0.0, 1.0, 0.0), r2(sample_idx));
    let radiance = textureSampleLevel(sky_map, linear_sampler, project_sky(direction), 0.0).rgb * skylight_boost;
    let coeff = sh_coeff_order_2(direction);

    var reduced: array<vec3<f32>, 9>;

    // Uniform loop over 9 SH bands; each band uses 3 KiB (padded 4 KiB) workgroup memory
    for (var band = 0u; band < 9u; band = band + 1u) {
        let c = coeff[band / 3u][band % 3u];
        shared_sh_band[i] = radiance * (c * (TAU / 256.0));
        workgroupBarrier();

        if (i < 128u) { shared_sh_band[i] += shared_sh_band[i + 128u]; }
        workgroupBarrier();
        if (i < 64u) { shared_sh_band[i] += shared_sh_band[i + 64u]; }
        workgroupBarrier();
        if (i < 32u) { shared_sh_band[i] += shared_sh_band[i + 32u]; }
        workgroupBarrier();
        if (i < 16u) { shared_sh_band[i] += shared_sh_band[i + 16u]; }
        workgroupBarrier();
        if (i < 8u) { shared_sh_band[i] += shared_sh_band[i + 8u]; }
        workgroupBarrier();
        if (i < 4u) { shared_sh_band[i] += shared_sh_band[i + 4u]; }
        workgroupBarrier();
        if (i < 2u) { shared_sh_band[i] += shared_sh_band[i + 2u]; }
        workgroupBarrier();
        if (i < 1u) { shared_sh_band[i] += shared_sh_band[i + 1u]; }
        workgroupBarrier();

        if (i == 0u) {
            reduced[band] = shared_sh_band[0];
        }
        workgroupBarrier();
    }

    if (i == 0u) {
        let sh_meta = sky_sh_buf[10];
        let prev_epoch = bitcast<u32>(sh_meta.x);
        let prev_age = sh_meta.y;
        let reset = (frame.reset_reasons != 0u)
                 || (prev_epoch != frame.view_epoch)
                 || (abs(world_age - prev_age) > 0.01);
        let alpha = select(0.05, 1.0, reset);

        for (var band = 0u; band < 9u; band = band + 1u) {
            let prev = sky_sh_buf[band].rgb;
            let blended = select(mix(prev, reduced[band], alpha), reduced[band], reset);
            sky_sh_buf[band] = vec4<f32>(blended, 0.0);
        }

        let sh = Sh3(
            mat3x3<f32>(reduced[0], reduced[1], reduced[2]),
            mat3x3<f32>(reduced[3], reduced[4], reduced[5]),
            mat3x3<f32>(reduced[6], reduced[7], reduced[8])
        );
        let irr_up = sh_evaluate_irradiance(sh, vec3<f32>(0.0, 1.0, 0.0), 1.0);
        let prev_irr = sky_sh_buf[9].rgb;
        let blended_irr = select(mix(prev_irr, irr_up, alpha), irr_up, reset);
        sky_sh_buf[9] = vec4<f32>(blended_irr, 0.0);
        sky_sh_buf[10] = vec4<f32>(bitcast<f32>(frame.view_epoch), world_age, 0.0, 0.0);
    }
}
