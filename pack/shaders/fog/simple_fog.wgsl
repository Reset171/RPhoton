// RPhoton simple & border fog (lava, powder snow, blindness, darkness, cave, Nether, border).
// Ported 1:1 from Photon Shaders include/fog/simple_fog.glsl.
// Pure functions (zero texture/buffer bindings) shared by material, entity, and post passes.

fn spherical_fog(view_dist: f32, start_dist: f32, density: f32) -> f32 {
    return exp2(-density * max0(view_dist - start_dist));
}

fn border_fog_factor(
    scene_pos: vec3<f32>,
    world_dir: vec3<f32>,
    far_dist: f32,
    is_nether: bool
) -> f32 {
    let d_norm = cubic_length(scene_pos.xz) / max(far_dist, 1.0);
    var fog = exp2(-8.0 * pow8(d_norm));
    if (!is_nether) {
        fog = mix(fog, 1.0, 0.75 * dampen(linear_step(0.0, 0.2, world_dir.y)));
    }
    let vert_cutoff = linear_step(-far_dist, -far_dist + 16.0, scene_pos.y);
    return fog * vert_cutoff;
}

fn eval_common_fog(
    view_dist: f32,
    is_sky: bool,
    eye_in: u32,
    blindness: f32,
    darkness: f32,
    biome_cave: f32,
    dimension: i32,
    nether_ambient: vec3<f32>
) -> vec4<f32> {
    const LAVA_FOG_COLOR: vec3<f32> = pow(vec3<f32>(0.839, 0.373, 0.075), vec3<f32>(2.2)) * REC709_TO_REC2020 * 2.0;
    const SNOW_FOG_COLOR: vec3<f32> = pow(vec3<f32>(0.957, 0.988, 0.988), vec3<f32>(2.2)) * REC709_TO_REC2020 * 0.3;
    const CAVE_FOG_COLOR: vec3<f32> = vec3<f32>(0.033);

    var fog = vec4<f32>(0.0, 0.0, 0.0, 1.0);

    if (eye_in == 2u) {
        let lava_f = spherical_fog(view_dist, 0.33, 1.0);
        fog = vec4<f32>(fog.rgb + LAVA_FOG_COLOR - LAVA_FOG_COLOR * lava_f, fog.a * lava_f);
    }
    if (eye_in == 3u) {
        let snow_f = spherical_fog(view_dist, 0.5, 1.0);
        fog = vec4<f32>(fog.rgb + SNOW_FOG_COLOR - SNOW_FOG_COLOR * snow_f, fog.a * snow_f);
    }
    if (blindness > 0.0) {
        fog *= mix(1.0, spherical_fog(view_dist, 2.0, blindness), blindness);
    }
    if (darkness > 0.0) {
        fog *= mix(1.0, spherical_fog(view_dist, 8.0, darkness * 2.0), darkness);
    }
    if (dimension == 0 && cave_fog && !is_sky && biome_cave > 0.0) {
        let cf = spherical_fog(view_dist, 1.0, 0.0033 * biome_cave);
        fog = vec4<f32>(fog.rgb + CAVE_FOG_COLOR - CAVE_FOG_COLOR * cf, fog.a * cf);
    }
    if (dimension == -1) {
        let nf = spherical_fog(view_dist, 0.0, 0.01 * nether_fog_intensity);
        fog = vec4<f32>(fog.rgb + nether_ambient - nether_ambient * nf, fog.a * nf);
    }

    return fog;
}

fn eval_common_fog_alpha(
    view_dist: f32,
    is_sky: bool,
    eye_in: u32,
    blindness: f32,
    darkness: f32,
    biome_cave: f32,
    dimension: i32
) -> f32 {
    var a = 1.0;
    if (eye_in == 2u) {
        a *= spherical_fog(view_dist, 0.33, 1.0);
    }
    if (eye_in == 3u) {
        a *= spherical_fog(view_dist, 0.5, 1.0);
    }
    if (blindness > 0.0) {
        a *= mix(1.0, spherical_fog(view_dist, 2.0, blindness), blindness);
    }
    if (darkness > 0.0) {
        a *= mix(1.0, spherical_fog(view_dist, 8.0, darkness * 2.0), darkness);
    }
    if (dimension == 0 && cave_fog && !is_sky && biome_cave > 0.0) {
        a *= spherical_fog(view_dist, 1.0, 0.0033 * biome_cave);
    }
    if (dimension == -1) {
        a *= spherical_fog(view_dist, 0.0, 0.01 * nether_fog_intensity);
    }
    return a;
}
