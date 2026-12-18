// RPhoton [vertex] stage: waving plants, waving leaves, and Gerstner water displacement.
// Ported 1:1 from Photon Shaders include/vertex/displacement.glsl.
// Note: vertex stage also runs for the shadow map and therefore reads zero kept resources.

fn vertex_gerstner_wave(
    coord: vec2<f32>,
    wave_dir: vec2<f32>,
    t: f32,
    noise_val: f32,
    wavelength: f32
) -> f32 {
    const G: f32 = 9.8;
    let k = TAU / wavelength;
    let w = sqrt(G * k);
    let x = w * t - k * (dot(wave_dir, coord) + noise_val);
    return sqr(sin(x) * 0.5 + 0.5);
}

fn get_water_displacement(world_pos: vec3<f32>, skylight: f32) -> f32 {
    const WAVE_FREQUENCY: f32 = 0.3;
    const WAVE_SPEED: f32 = 0.37;
    const WAVE_ANGLE: f32 = 30.0 * DEGREE;
    const WAVELENGTH: f32 = 1.0;
    const WAVE_DIR: vec2<f32> = vec2<f32>(0.8660254037844387, 0.5);

    let wave = vertex_gerstner_wave(
        world_pos.xy * WAVE_FREQUENCY,
        WAVE_DIR,
        frame.time * WAVE_SPEED,
        0.0,
        WAVELENGTH
    );
    return (wave * 0.05 - 0.025) * (skylight * 0.9 + 0.1);
}

fn vertex_noise_2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = cubic_smooth2(fract(p));
    let h00 = hash1_v3(vec3<f32>(i, 0.0));
    let h10 = hash1_v3(vec3<f32>(i + vec2<f32>(1.0, 0.0), 0.0));
    let h01 = hash1_v3(vec3<f32>(i + vec2<f32>(0.0, 1.0), 0.0));
    let h11 = hash1_v3(vec3<f32>(i + vec2<f32>(1.0, 1.0), 0.0));
    return mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
}

fn get_wind_displacement(
    world_pos: vec3<f32>,
    wind_speed: f32,
    wind_strength_in: f32,
    is_tall_plant_top_vertex: bool
) -> vec3<f32> {
    const WIND_DIR: vec2<f32> = vec2<f32>(0.8660254037844387, 0.5);
    var wind_strength = wind_strength_in;

    if (frame.dimension == 0) {
        let ts = compute_time_state(frame.sun_direction, frame.day_count, frame.day_time);
        let w = compute_weather(
            ts.world_age,
            ts.sunrise,
            ts.midnight,
            frame.wetness,
            frame.temperature * 2.0 - 1.0,
            frame.downfall * 2.0 - 1.0,
            random_weather_variation,
            biome_weather_variation,
            WEATHER_TEMPERATURE_BIAS,
            WEATHER_HUMIDITY_BIAS,
            WEATHER_WIND_BIAS
        );
        wind_strength *= 0.5 + w.wind;
    }

    let t = wind_speed * frame.time;
    // Pure procedural 2D noise (shadow pass vertex pipeline binds frame only, no pack textures)
    var gust_amount = vertex_noise_2d(0.25 * (world_pos.xz + WIND_DIR * t));
    gust_amount *= gust_amount;

    var gust = vec3<f32>(WIND_DIR.x * gust_amount, 0.1 * gust_amount, WIND_DIR.y * gust_amount);

    let wp = 32.0 * world_pos + vec3<f32>(3.0 * t)
           + vec3<f32>(0.0, GOLDEN_ANGLE, 2.0 * GOLDEN_ANGLE);
    var wobble = sin(wp) + 0.5 * sin(2.0 * wp) + 0.25 * sin(4.0 * wp);

    if (is_tall_plant_top_vertex) {
        gust *= 2.0;
        wobble *= 0.5;
    }

    return wind_strength * (gust + 0.1 * wobble);
}

fn vertex(input: VertexInput) -> vec3<f32> {
    let world_pos = input.position + frame.camera_position;
    let skylight = input.light.y;
    let is_top_vertex = input.uv.y < 0.5;

    let wind_speed = 0.3;
    let wind_strength = sqr(skylight) * (0.25 + 0.66 * frame.rain);

    // Displace plants close to the player (camera-relative to_player = -input.position)
    let to_player = -input.position;
    let p_disp_xz = -6.0 * to_player.xz * exp2(-length(to_player * vec3<f32>(6.0, 2.0, 6.0)));
    let player_displacement = vec3<f32>(p_disp_xz.x, 0.0, p_disp_xz.y);

    if (input.material == MAT_WATER || input.fluid == 1u) {
        if (water_displacement) {
            return vec3<f32>(
                input.position.x,
                input.position.y + get_water_displacement(world_pos, skylight),
                input.position.z
            );
        }
        return input.position;
    }

    if (waving_plants) {
        if (input.material == MAT_SMALL_PLANTS
            || input.material == MAT_LIGHT_EYEBLOSSOM
            || input.material == MAT_TALL_PLANTS_LOWER) {
            if (is_top_vertex) {
                let disp = get_wind_displacement(world_pos, wind_speed, wind_strength, false)
                         + player_displacement;
                return input.position + disp;
            }
            return input.position;
        }
        if (input.material == MAT_TALL_PLANTS_UPPER) {
            let disp = get_wind_displacement(world_pos, wind_speed, wind_strength, is_top_vertex)
                     + player_displacement;
            return input.position + disp;
        }
    }

    if (waving_leaves && input.material == MAT_LEAVES) {
        let disp = get_wind_displacement(world_pos, wind_speed, wind_strength * 0.5, false);
        return input.position + disp;
    }

    return input.position;
}
