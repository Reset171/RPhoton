// RPhoton [weather] stage (Step 3 scaffold; full Photon rain/snow shading in Step 7).

fn weather(input: WeatherInput) -> vec4<f32> {
    let opacity = select(rain_opacity, SNOW_OPACITY, input.snow);
    return vec4<f32>(max0_3(input.color.rgb), clamp01(input.color.a * opacity));
}
