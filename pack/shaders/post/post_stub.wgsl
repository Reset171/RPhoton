// RPhoton [[post]] pass (Step 4: Nether/End sky composite, Photon vignette & exposure,
// and debug_view inspectors for scattering LUT, sky_map, surface normals & weather).

fn compute_vignette(uv: vec2<f32>, biome_cave: f32) -> f32 {
    const VIGNETTE_SIZE: f32 = 16.0;
    let vig_i = 0.08 * vignette_intensity;
    let darkness_pulse = 1.0 - dampen(abs(cos(2.0 * frame.time)));
    let v = max0(VIGNETTE_SIZE * (uv.x * uv.y - uv.x) * (uv.x * uv.y - uv.y));
    let exponent = vig_i + 0.1 * biome_cave + 0.3 * frame.blindness
                 + 0.2 * darkness_pulse * frame.darkness;
    return pow(v, exponent);
}

fn post(input: PostInput) -> vec4<f32> {
    if (debug_view == DEBUG_SCATTERING_LUT) {
        let sx = clamp(u32(input.uv.x * 32.0), 0u, 31u);
        let sy = clamp(u32(input.uv.y * 64.0), 0u, 63u);
        let sz = 16u;
        let val = scattering_buf[scattering_lut_index(sx, sy, sz)].rgb;
        return vec4<f32>(max0_3(working_to_rec709(val)), 1.0);
    }
    if (debug_view == DEBUG_SKY_MAP) {
        let val = textureSampleLevel(sky_map, linear_sampler, input.uv, 0.0).rgb;
        return vec4<f32>(max0_3(working_to_rec709(val)), 1.0);
    }
    if (debug_view == DEBUG_SURFACE_NORMAL) {
        let surf = surface_at(vec2<i32>(input.pixel));
        if (surf.present) {
            return vec4<f32>(surf.normal * 0.5 + vec3<f32>(0.5), 1.0);
        }
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    if (debug_view == DEBUG_WEATHER) {
        let w = frame_state_buf[FS_WEATHER_STATE];
        return vec4<f32>(clamp01_3(w.xyz), 1.0);
    }

    var scene_lin709 = max0_3(input.color.rgb);

    // Horizon skips [sky] in non-skybox dimensions (Nether, End); render Photon sky on depth == 0
    if (input.depth == 0.0) {
        if (frame.dimension == -1) {
            scene_lin709 = max0_3(working_to_rec709(render_nether_sky()));
        } else if (frame.dimension == 1) {
            let ray_dir = horizon_view_direction(input.uv);
            scene_lin709 = max0_3(working_to_rec709(render_end_sky(ray_dir, true)));
        }
    }

    // Exposure & vignette (1:1 with Photon c4_taa_exposure & c19_color_grading)
    let exposure = exp2(-manual_exposure_value);
    scene_lin709 *= exposure;

    if (vignette_on) {
        let biome_cave = frame_state_buf[FS_BIOME_W1].z;
        scene_lin709 *= compute_vignette(input.uv, biome_cave);
    }

    return vec4<f32>(max0_3(scene_lin709), 1.0);
}
