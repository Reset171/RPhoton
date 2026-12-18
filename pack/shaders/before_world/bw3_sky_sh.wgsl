// RPhoton before_world pass 3:
// Reduces the 191x108 omnidirectional sky_map (with clouds & aurora) into
// 9 order-2 Spherical Harmonics coefficients (sky_sh_buf[0..8]) + zenith irradiance
// (sky_sh_buf[9]) with temporal smoothing (alpha = 0.05).
// Ported 1:1 from Photon Shaders program/d4a_generate_sky_sh.csh.

const SKY_SH_SAMPLES: u32 = 256u;
const SKY_SH_ALPHA: f32 = 0.05;

// Single band workgroup scratch (256 * 16 B = 4 KiB) to stay well within WebGPU shared memory limits.
var<workgroup> shared_sh_band: array<vec3<f32>, 256>;

fn compute(input: ComputeInput) {
    let tid = input.local;
    let in_valid = tid < SKY_SH_SAMPLES;

    var ray_dir = vec3<f32>(0.0, 1.0, 0.0);
    var sky_col = vec3<f32>(0.0);
    if (in_valid) {
        let dither = r2(i32((frame.frame_index % 128u) * SKY_SH_SAMPLES + tid));
        ray_dir = uniform_sphere_sample(dither);
        let sky_uv = project_sky(ray_dir);
        let sampled_uv = sky_uv * vec2<f32>(191.0 / 192.0, 1.0);
        sky_col = textureSampleLevel(sky_map, linear_sampler, sampled_uv, 0.0).rgb;
        if (frame.dimension == -1) {
            sky_col *= 0.85;
        }
    }

    let coeff = sh_coeff_order_2(ray_dir);
    let weight = (4.0 * PI) / f32(SKY_SH_SAMPLES);

    let sh_meta = sky_sh_buf[10];
    let reset_needed = (bitcast<u32>(sh_meta.x) != frame.view_epoch)
                    || (frame.reset_reasons != 0u);
    let blend = select(SKY_SH_ALPHA, 1.0, reset_needed);

    for (var b: u32 = 0u; b < 9u; b = b + 1u) {
        var c_val = 0.0;
        switch (b) {
            case 0u: { c_val = coeff[0].x; }
            case 1u: { c_val = coeff[0].y; }
            case 2u: { c_val = coeff[0].z; }
            case 3u: { c_val = coeff[1].x; }
            case 4u: { c_val = coeff[1].y; }
            case 5u: { c_val = coeff[1].z; }
            case 6u: { c_val = coeff[2].x; }
            case 7u: { c_val = coeff[2].y; }
            default: { c_val = coeff[2].z; }
        }
        shared_sh_band[tid] = select(vec3<f32>(0.0), sky_col * (c_val * weight), in_valid);
        workgroupBarrier();

        var stride: u32 = SKY_SH_SAMPLES >> 1u;
        while (stride > 0u) {
            if (tid < stride) {
                shared_sh_band[tid] += shared_sh_band[tid + stride];
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }

        if (tid == 0u) {
            let prev = sky_sh_buf[b].rgb;
            let next_val = mix(prev, shared_sh_band[0], blend);
            sky_sh_buf[b] = vec4<f32>(next_val, 0.0);
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        let sh = Sh3(
            mat3x3<f32>(sky_sh_buf[0].rgb, sky_sh_buf[1].rgb, sky_sh_buf[2].rgb),
            mat3x3<f32>(sky_sh_buf[3].rgb, sky_sh_buf[4].rgb, sky_sh_buf[5].rgb),
            mat3x3<f32>(sky_sh_buf[6].rgb, sky_sh_buf[7].rgb, sky_sh_buf[8].rgb)
        );
        let irr_up = max0_3(sh_evaluate_irradiance(sh, vec3<f32>(0.0, 1.0, 0.0), 1.0));
        sky_sh_buf[9] = vec4<f32>(irr_up, 1.0);
        sky_sh_buf[10] = vec4<f32>(bitcast<f32>(frame.view_epoch), f32(frame.dimension), 0.0, 1.0);
    }
}
