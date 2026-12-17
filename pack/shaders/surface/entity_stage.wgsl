// RPhoton [entity] stage (Step 3 scaffold; full entity lighting & shadows in Step 6).

fn entity(input: EntityInput) -> Surface {
    let base = input.albedo.rgb * input.tint.rgb * input.shade;
    let flashed = mix(base, input.overlay.rgb, input.overlay.a);
    let lit = flashed * (input.lightmap + input.colored_light);
    let fog_f = vanilla_fog(input.position);
    let col = mix(lit, frame.fog_color, fog_f);
    set_surface(input.normal, 0.0, f32(input.entity_material));
    return Surface(vec4<f32>(max0_3(col), input.albedo.a * input.tint.a));
}
