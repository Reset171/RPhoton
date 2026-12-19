// Shared cross-tile age-adaptive SVGF À-Trous helper for RT GI/AO post denoising.
// Reuses the half-res `bloom_0` post target as ping-pong scratch before p8_bloom_t0 overwrites it
// (zero extra VRAM, zero extra [[resource]] entries, zero 16x16 workgroup tile seams).

fn ao_atrous_decode_normal(texel: vec2<i32>, full_dims: vec2<i32>) -> vec3<f32> {
    let t = clamp(texel, vec2<i32>(0), full_dims - vec2<i32>(1));
    let s = bitcast<vec4<f32>>(textureLoad(scene_surface, t, 0));
    if (s.w <= 0.0) {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    let e = unpack2x16snorm(bitcast<u32>(s.x));
    var n = vec3<f32>(e.x, 1.0 - abs(e.x) - abs(e.y), e.y);
    if (n.y < 0.0) {
        let sn = select(vec2<f32>(-1.0), vec2<f32>(1.0), n.xz >= vec2<f32>(0.0));
        n = vec3<f32>((1.0 - abs(n.z)) * sn.x, n.y, (1.0 - abs(n.x)) * sn.y);
    }
    return normalize_safe3(n);
}

fn ao_atrous_filter_pass(src: texture_2d<f32>, uv: vec2<f32>, stride: i32) -> vec4<f32> {
    let dims = vec2<i32>(textureDimensions(src, 0));
    let max_t = dims - vec2<i32>(1);
    let center_t = clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), max_t);
    let center_val = textureLoad(src, center_t, 0);

    // Non-RT GTAO / SSAO / RT AO Only pass through untouched (100% Photon parity).
    if (!(rt_enabled && frame.has_ray_tracing == 1u && opt_rt_gi_mode() == RT_GI_FULL)) {
        return center_val;
    }

    let center_meta = unpack_ao_meta(textureLoad(ao_meta, center_t, 0).x);
    let center_z = center_meta.x;
    let center_age = center_meta.y;
    if (center_z <= 0.0 || center_age <= 0.0) {
        return center_val;
    }

    // Full cross-tile blur on freshly disoccluded whip-turn pixels (age 1..2), tapering smoothly
    // so stride 2/4 stop completely once settled (no wide recursive diffusion) while a light
    // edge-stopped stride-1 polish (0.10) eliminates residual 2-spp mottling in dark rooms.
    let fresh = 1.0 - smoothstep(1.5, 7.5, center_age);
    if (fresh <= 0.01 && stride > 1) {
        return center_val;
    }
    let nbr_gain = select(fresh, mix(0.10, 1.0, fresh), stride == 1);

    let full_dims = vec2<i32>(textureDimensions(scene_surface));
    let center_n = ao_atrous_decode_normal(center_t * 2, full_dims);
    let z_scale = max(center_z * 0.08, 0.25);

    var acc = max(center_val, vec4<f32>(0.0));
    var w_sum = 1.0;

    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let nt = clamp(center_t + vec2<i32>(dx, dy) * stride, vec2<i32>(0), max_t);
            let nm = unpack_ao_meta(textureLoad(ao_meta, nt, 0).x);
            if (nm.x <= 0.0 || nm.y <= 0.0) {
                continue;
            }
            let kw = select(0.72, 0.54, dx != 0 && dy != 0) * nbr_gain;
            let zw = exp2(-4.0 * abs(nm.x - center_z) / z_scale);
            let nbr_n = ao_atrous_decode_normal(nt * 2, full_dims);
            let nw = pow4(clamp01(dot(nbr_n, center_n)));
            // Favor already-converged neighbors on the same plane next to fresh pixels.
            let age_boost = 1.0 + 0.5 * smoothstep(2.0, 10.0, nm.y) * fresh;
            let w = kw * zw * nw * age_boost;
            acc += max(textureLoad(src, nt, 0), vec4<f32>(0.0)) * w;
            w_sum += w;
        }
    }

    let out_val = acc * rcp(w_sum);
    return vec4<f32>(max0_3(out_val.rgb), clamp01(out_val.a));
}
