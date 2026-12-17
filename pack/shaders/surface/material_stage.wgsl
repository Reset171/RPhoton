// RPhoton [material] & [displacement] stage (Step 3 scaffold; full PBR, shadows & water in Step 6-7).

fn displacement(input: DisplacementInput) -> f32 {
    if (!pom) {
        return 0.0;
    }
    return (1.0 - input.height) * pom_depth * 0.25;
}

fn material(input: MaterialInput) -> Surface {
    let base = input.albedo.rgb * input.tint.rgb * input.shade * input.ao;
    let lit = base * input.lightmap;
    let fog_f = vanilla_fog(input.position);
    let col = mix(lit, frame.fog_color, fog_f);
    set_surface(input.normal, 0.0, f32(input.material));
    return Surface(vec4<f32>(max0_3(col), input.albedo.a));
}
