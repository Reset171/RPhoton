// RPhoton time-of-day weights, world age, biome inference, and daily weather.
// Ported 1:1 from Photon Shaders: shaders.properties & include/weather/core.glsl.

struct TimeState {
    sunrise: f32,
    noon: f32,
    sunset: f32,
    midnight: f32,
    world_age: f32,
    day_factor: f32,
    blue_hour: f32,
    atmosphere_sat_boost_amount: f32,
};

struct BiomeState {
    temperate: f32,
    arid: f32,
    snowy: f32,
    taiga: f32,
    jungle: f32,
    swamp: f32,
    cave: f32,
    pale_garden: f32,
    may_rain: f32,
    may_snow: f32,
    desert_sandstorm: f32,
    temperature_norm: f32,
    humidity_norm: f32,
};

struct Weather {
    temperature: f32, // [0, 1]
    humidity: f32,    // [0, 1]
    wind: f32,        // [0, 1]
};

fn is_night_light(light_dir: vec3<f32>, sun_dir: vec3<f32>) -> bool {
    return dot(light_dir, sun_dir) < 0.0;
}

// Pure time-of-day calculation (1:1 with Photon shaders.properties lines 530-578)
fn compute_time_state(sun_dir: vec3<f32>, day_count: u32, day_time: f32) -> TimeState {
    let sy = sun_dir.y;
    let me_fade = select(1.7, 0.37 + 1.2 * max0(-sy), sy < 0.18);
    let me_weight = sqr(clamp01(1.0 - me_fade * abs(sy - 0.18)));

    let t_sunrise = select(0.0, 1.0, sun_dir.x > 0.0) * me_weight;
    let t_noon = select(0.0, 1.0, sy > 0.0) * (1.0 - me_weight);
    let t_midnight = select(0.0, 1.0, sy < 0.0) * (1.0 - me_weight);
    let t_sunset = select(0.0, 1.0, sun_dir.x < 0.0) * me_weight;

    // World age in seconds repeating every 128 days
    let world_age = (f32(day_count % 128u) * 24000.0 + day_time * 24000.0) / 20.0;

    // Blue hour & atmosphere saturation boost
    let bh_arg = sy + 0.07283;
    let blue_hour = exp(-150.0 * bh_arg * bh_arg);
    let sat_boost = 0.10 + 0.20 * blue_hour;

    // Smooth day factor for clouds
    let df_u = clamp01(abs(sy) / 0.3);
    let day_factor = df_u * df_u * (3.0 - 2.0 * df_u);

    return TimeState(t_sunrise, t_noon, t_sunset, t_midnight, world_age, day_factor, blue_hour, sat_boost);
}

// Moon phase brightness (1:1 with Photon shaders.properties lines 557-569)
fn compute_moon_phase_brightness(moon_phase: u32, enabled: bool) -> f32 {
    if (!enabled) {
        return 1.0;
    }
    switch (moon_phase & 7u) {
        case 0u: { return 1.0; }
        case 1u: { return 0.875; }
        case 2u: { return 0.75; }
        case 3u: { return 0.625; }
        case 4u: { return 0.5; }
        case 5u: { return 0.75; }
        case 6u: { return 0.875; }
        default: { return 1.0; }
    }
}

// Infer Photon biome category weights from Horizon API 0.2 climate & lighting fields
fn compute_biome_state(
    temperature: f32,
    downfall: f32,
    precipitation: u32,
    rain: f32,
    camera_y: f32,
    eye_sky_light: f32,
    sky_color: vec3<f32>,
    sea_lvl: f32
) -> BiomeState {
    // Cave weight: exact Photon formula (below sea_level and zero sky light)
    let cave = clamp01((sea_lvl - camera_y) / (sea_lvl - (sea_lvl - 13.0))) * (1.0 - eye_sky_light);

    let may_rain = select(0.0, 1.0, precipitation == 1u);
    let may_snow = select(0.0, 1.0, precipitation == 2u);

    // Biome classification matching vanilla MC biome climate table & Iris CAT_* categories:
    // - Arid (desert/badlands/savanna): precipitation == 0 && temperature >= 1.0
    // - Taiga (taiga/old_growth_*_taiga: T 0.25..0.30, D 0.8; snowy_taiga: T -0.5, D 0.4)
    // - Snowy (snowy_plains/ice_spikes/frozen_*): precipitation == 2 || temperature < 0.15
    // - Jungle (jungle/bamboo_jungle/sparse_jungle: T 0.95, D 0.8..0.9; excludes mushroom_fields T 0.9)
    // - Swamp (swamp & mangrove_swamp: T 0.8, D 0.9 — regular blue sky #78a7ff, unique climate pair)
    // - Pale Garden (T 0.7, D 0.8 with desaturated grey sky #b9b9b9 vs forest blue sky #79a6ff)
    let arid = select(0.0, 1.0, precipitation == 0u && temperature >= 1.0);
    let is_taiga = (temperature >= 0.22 && temperature <= 0.35 && downfall >= 0.75)
        || (temperature <= -0.45 && downfall >= 0.35 && downfall <= 0.45);
    let taiga = select(0.0, 1.0, arid < 0.5 && is_taiga);
    let snowy = select(0.0, 1.0, arid < 0.5 && taiga < 0.5 && (precipitation == 2u || temperature < 0.15));
    let jungle = select(
        0.0,
        1.0,
        arid < 0.5 && taiga < 0.5 && snowy < 0.5 && temperature >= 0.92 && downfall >= 0.75
    );
    let swamp = select(
        0.0,
        1.0,
        arid < 0.5 && taiga < 0.5 && snowy < 0.5 && jungle < 0.5
            && temperature >= 0.75 && temperature <= 0.85 && downfall >= 0.85
    );
    let is_pale_climate = arid < 0.5 && taiga < 0.5 && snowy < 0.5 && jungle < 0.5 && swamp < 0.5
        && temperature >= 0.65 && temperature <= 0.75 && downfall >= 0.75 && downfall <= 0.85;
    // Horizon API 0.2 provides frame.sky_color in linear BT.709 (pow 2.2): recover sRGB before
    // comparing R/B ratio so pale_garden (#b9b9b9) separates cleanly from forest (#79a6ff).
    let sky_srgb = pow(clamp01_3(sky_color), vec3<f32>(1.0 / 2.2));
    let pale_grey_sky = sky_srgb.b > 0.25 && sky_srgb.r > sky_srgb.b * 0.75;
    let pale_garden = select(0.0, 1.0, is_pale_climate && pale_grey_sky);
    let temperate = clamp01(1.0 - arid - snowy - taiga - jungle - swamp - pale_garden);

    let is_desert_or_mesa = precipitation == 0u && temperature >= 1.9;
    let desert_sandstorm = select(0.0, rain, is_desert_or_mesa);

    // Photon biome_temperature = temperature * 2.0 - 1.0; biome_humidity = rainfall * 2.0 - 1.0
    let temp_norm = temperature * 2.0 - 1.0;
    let hum_norm = downfall * 2.0 - 1.0;

    return BiomeState(
        temperate, arid, snowy, taiga, jungle, swamp, cave, pale_garden,
        may_rain, may_snow, desert_sandstorm, temp_norm, hum_norm
    );
}

const WEATHER_TEMP_SPEED: f32 = 0.37 * GOLDEN_RATIO / 600.0;
const WEATHER_HUM_SPEED: f32 = 0.37 * GOLDEN_RATIO / 600.0;
const WEATHER_WIND_SPEED: f32 = 0.5 * GOLDEN_RATIO / 600.0;

// Pure daily weather evaluation (1:1 with Photon include/weather/core.glsl)
fn compute_weather(
    world_age: f32,
    time_sunrise: f32,
    time_midnight: f32,
    wetness_val: f32,
    biome_temperature: f32,
    biome_humidity: f32,
    use_random: bool,
    use_biome: bool,
    temp_bias: f32,
    hum_bias: f32,
    wind_bias: f32
) -> Weather {
    var temperature = 0.5;
    var humidity = 0.5;
    var wind = 0.5;

    if (use_random) {
        temperature = mix(0.0, 1.0, noise_1d(world_age * WEATHER_TEMP_SPEED + 2.5));
        humidity = mix(0.2, 0.8, noise_1d(world_age * WEATHER_HUM_SPEED + 46.618));
        wind = mix(0.0, 1.0, noise_1d(world_age * WEATHER_WIND_SPEED + 83.236));
    }

    temperature -= 0.2 * time_sunrise + 0.2 * time_midnight;

    if (use_biome) {
        temperature *= 1.0 + (biome_temperature - 0.6) * 0.1;
        humidity *= 1.0 + (biome_humidity + 0.2) * 0.1;
    }

    humidity += wetness_val;
    wind += 0.33 * wetness_val;

    temperature += temp_bias;
    humidity += hum_bias;
    wind += wind_bias;

    return Weather(clamp01(temperature), clamp01(humidity), clamp01(wind));
}

// Lightweight wind-only weather evaluation for [vertex] (skips TimeState trig & temp/humidity noise)
fn compute_weather_wind(
    day_count: u32,
    day_time: f32,
    wetness_val: f32,
    use_random: bool,
    wind_bias: f32
) -> f32 {
    var wind = 0.5;
    if (use_random) {
        let world_age = (f32(day_count % 128u) * 24000.0 + day_time * 24000.0) / 20.0;
        wind = noise_1d(world_age * WEATHER_WIND_SPEED + 83.236);
    }
    wind += 0.33 * wetness_val + wind_bias;
    return clamp01(wind);
}
