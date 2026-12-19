// RPhoton [weather] stage: 1:1 port of Photon Shaders program/gbuffers_weather.fsh
// & include/lighting/colors/weather_color.glsl.

fn weather(input: WeatherInput) -> vec4<f32> {
    const SUNLIGHT_COL: vec3<f32> = vec3<f32>(1.051, 0.985, 0.940);
    const WEATHER_TINT: vec3<f32> = vec3<f32>(0.49, 0.65, 1.00);

    let s = smoothstep(-0.1, 0.5, frame.sun_direction.y);
    let rain_col = mix(0.033, 0.66, s) * SUNLIGHT_COL * WEATHER_TINT;
    let snow_col = mix(0.5, 1.60, s) * SUNLIGHT_COL * WEATHER_TINT;

    // Preserve texture/vertex tint variation and local light attenuation (1:1 with Photon gbuffers_weather.fsh)
    let tex_tint = mix(vec3<f32>(1.0), rec709_to_working(clamp(max0_3(input.color.rgb), vec3<f32>(0.35), vec3<f32>(1.2))), 0.35);
    let light_att = mix(0.35, 1.0, max(clamp01(input.light.x), clamp01(input.light.y)));
    let weather_working = select(rain_col, snow_col, input.snow) * tex_tint * light_att;
    let opacity = select(rain_opacity, SNOW_OPACITY, input.snow);
    let out_alpha = clamp01(input.color.a * opacity);

    // Horizon blends [weather] with standard non-premultiplied SrcAlpha, OneMinusSrcAlpha
    var out_lin709 = max0_3(working_to_rec709(weather_working));

    // Apply distance fade from blindness/darkness/lava/powder snow
    let dist = length(input.position);
    let fade = exp2(-max0(dist - 2.0) * frame.blindness)
             * exp2(-max0(dist - 8.0) * frame.darkness_factor * 2.0);
    out_lin709 *= fade;

    return vec4<f32>(out_lin709, out_alpha);
}
