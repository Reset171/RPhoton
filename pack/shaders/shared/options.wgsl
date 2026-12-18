// RPhoton option overrides (112 WGSL override constants bound from horizon-shaders.toml,
// comfortably under Shader API 0.2's 128-option ceiling) + exact Photon default constants
// and profile-aware resolution helpers.

// Profile (0=Low, 1=Medium, 2=High, 3=Ultra)
override profile: u32 = 2u;

// World & Weather
override waving_plants: bool = true;
override waving_leaves: bool = true;
override slanted_rain: bool = true;
override rain_opacity: f32 = 0.25;
const SNOW_OPACITY: f32 = 0.75;
override sea_level: f32 = 63.0;
override moon_phase_brightness_on: bool = true;
override desert_sandstorm_on: bool = true;
override end_glow: bool = true;
override random_weather_variation: bool = true;
override biome_weather_variation: bool = true;
const WEATHER_TEMPERATURE_BIAS: f32 = 0.0;
const WEATHER_HUMIDITY_BIAS: f32 = 0.0;
const WEATHER_WIND_BIAS: f32 = 0.0;

// Lighting & Shadows
override shadows: bool = true;
override shadow_resolution: u32 = 2u; // ["1024", "1536", "2048", "3072", "4096"]
override shadow_distance: u32 = 2u;   // ["64", "96", "128", "160", "192", "256"]
override sun_path_rotation: i32 = -35;
override shadow_pcf: bool = true;
override shadow_color_opt: u32 = 0u; // 0=Profile, 1=Off, 2=On
override shadow_vps_opt: u32 = 0u;   // 0=Profile, 1=Off, 2=On
override shadow_ssrt_opt: u32 = 0u;  // 0=Profile, 1=Off, 2=On
override shadow_penumbra_scale: f32 = 1.0;
const SHADOW_SSRT_STEPS: i32 = 10;
const PIXELATED_SHADOWS: bool = false;
override sss_sheen: bool = true;
override sss_intensity: f32 = 1.0;
override shading_strength: f32 = 1.0;
override sh_skylight: bool = true;
override cloud_shadows: bool = true;
override cloud_shadows_intensity: f32 = 0.80;
override colored_lights_opt: u32 = 0u; // 0=Profile, 1=Off, 2=On
override handheld_lighting: bool = true;
const HANDHELD_LIGHTING_INTENSITY: f32 = 1.0;
override sun_i: f32 = 1.0;
override moon_i: f32 = 1.0;
override blocklight_i: f32 = 1.0;
override skylight_i: f32 = 1.0;
const BOUNCED_LIGHT_I: f32 = 1.0;
const CAVE_LIGHTING_I: f32 = 1.0;
override nether_use_biome_color: bool = true;
override nether_i: f32 = 1.0;
const NETHER_S: f32 = 0.75;
const END_LIGHT_I: f32 = 0.50;
const END_AMBIENT_I: f32 = 0.75;

// Ambient Occlusion
override vanilla_ao: bool = true;
const VANILLA_AO_INTENSITY: f32 = 1.0;
override ao_in_sunlight: bool = true;
override shader_ao_opt: u32 = 0u; // 0=Profile, 1=None, 2=SSAO, 3=GTAO
const GTAO_RADIUS: f32 = 2.0;

// Sky & Clouds
const SKY_GROUND: bool = false;
override sun_angular_radius: f32 = 2.0;
override moon_angular_radius: f32 = 3.0;
override stars_on: bool = true;
override stars_intensity: f32 = 1.0;
const STARS_COVERAGE: f32 = 0.50;
override galaxy_on: bool = false;
override galaxy_intensity: f32 = 1.0;
override rainbows_on: bool = true;
override lightning_flash_on: bool = true;
override end_sun_effect: bool = true;
override atmosphere_sat_boost: bool = true;
const ATMOSPHERE_SAT_BOOST_INTENSITY: f32 = 1.0;
const ATMOSPHERE_RAIN_DESAT: bool = false;
const ATMOSPHERE_RAIN_DESAT_INTENSITY: f32 = 1.0;
override aurora_normal: u32 = 0u; // 0=Never, 1=Rarely, 2=Always
override aurora_snow: u32 = 1u;
override aurora_brightness: f32 = 1.0;
const AURORA_CLOUD_LIGHTING: f32 = 0.40;
const AURORA_GROUND_LIGHTING: f32 = 0.10;
override crepuscular_rays_on: bool = true;
const CREPUSCULAR_RAYS_INTENSITY: f32 = 1.0;
override clouds_cumulus: bool = true;
override clouds_cumulus_congestus: bool = true;
override clouds_altocumulus: bool = true;
override clouds_cirrus: bool = true;
override clouds_noctilucent: bool = true;
override blocky_clouds: bool = false;
override clouds_scale: f32 = 10.0;
const CLOUDS_CUMULUS_COVERAGE: f32 = 1.0;
const CLOUDS_CUMULUS_DENSITY: f32 = 1.0;

// Fog & Volumetrics
override vl_fog_opt: u32 = 0u; // 0=Profile, 1=Off, 2=On
override lpv_vl_on: bool = true;
override overworld_fog_intensity: f32 = 1.0;
override nether_fog_intensity: f32 = 1.0;
override air_fog_cloudy_noise: bool = true;
override air_fog_colored_shafts_opt: u32 = 0u; // 0=Profile, 1=Off, 2=On
override border_fog: bool = true;
override cave_fog: bool = true;
override bloomy_fog: bool = false;
const BLOOMY_FOG_INTENSITY: f32 = 1.0;

// Materials & Reflections
override normal_mapping: bool = true;
override specular_mapping: bool = true;
override pom: bool = false;
override pom_depth: f32 = 0.25;
override emission_strength: f32 = 1.0;
override hardcoded_specular: bool = true;
override hardcoded_emission: bool = true;
override hardcoded_sss: bool = true;
override rain_puddles: bool = true;
override reflections: bool = true;
override environment_reflections_opt: u32 = 0u; // 0=Profile, 1=Off, 2=On
override sky_reflections: bool = true;
override ssr_roughness_support: bool = true;
override refraction_mode: u32 = 1u; // 0=Off, 1=All, 2=WaterOnly
const REFRACTION_INTENSITY: f32 = 1.0;

// Water
override water_waves: bool = true;
override water_wave_strength: f32 = 1.0;
override water_parallax_opt: u32 = 0u; // 0=Profile, 1=Off, 2=On
override water_displacement: bool = true;
override water_caustics_opt: u32 = 0u; // 0=Profile, 1=Off, 2=On
const WATER_CAUSTICS_INTENSITY: f32 = 1.0;
override water_edge_highlight: bool = true;
const WATER_EDGE_HIGHLIGHT_INTENSITY: f32 = 1.0;
override snells_window: bool = false;
override biome_water_color: bool = true;
override water_texture_mode: u32 = 3u; // 0=Off, 1=Highlight, 2=Vanilla, 3=HighlightUnderground

// Post-Processing, Color Grading & Exposure
override bloom_on: bool = true;
override bloom_intensity: f32 = 1.0;
const BLOOM_SPREAD: f32 = 1.0;
override dof_on: bool = false;
const DOF_INTENSITY: f32 = 1.0;
override dof_focus: f32 = -1.0;
override motion_blur_on: bool = false;
const MOTION_BLUR_INTENSITY: f32 = 1.0;
override taa: bool = true;
override fxaa_on: bool = true;
override cas_on: bool = true;
override cas_intensity: f32 = 0.50;
override vignette_on: bool = true;
override vignette_intensity: f32 = 1.0;
override tonemap_mode: u32 = 0u; // 0=Lottes (Photon default)
override grade_brightness: f32 = 1.0;
override grade_contrast: f32 = 1.0;
override grade_saturation: f32 = 1.0;
override grade_white_balance: i32 = 6500;
const GRADE_ORANGE_SAT_BOOST: f32 = 0.00;
const GRADE_TEAL_SAT_BOOST: f32 = 0.10;
const GRADE_GREEN_SAT_BOOST: f32 = 0.00;
const GRADE_GREEN_HUE_SHIFT: f32 = 0.0;
override purkinje_shift_on: bool = true;
const PURKINJE_SHIFT_INTENSITY: f32 = 1.0;
override auto_exposure_mode: u32 = 0u; // 0=Off (Photon default), 1=Simple, 2=Histogram
override manual_exposure_value: f32 = 0.0;

// Misc & Diagnostics
override white_world: bool = false;
override fancy_nether_portal: bool = true;
override debug_view: u32 = 0u;

// Custom (Hardware Ray Tracing)
override rt_enabled: bool = true;
override rt_reflections_mode: u32 = 2u; // 0=Off, 1=Solid+Water, 2=Full(+Entities)
override rt_reflection_samples: i32 = 2;
override rt_reflection_distance: i32 = 128;
override rt_shadows_mode: u32 = 2u;     // 0=Off, 1=Contact+Colored, 2=FullSunMoon
override rt_shadow_softness: f32 = 1.0;
override rt_gi_mode: u32 = 1u;          // 0=Off, 1=RTAO, 2=RTAO+GI
override rt_gi_samples: i32 = 2;
override rt_gi_intensity: f32 = 1.0;
override rt_block_lights: u32 = 2u;     // 0=Profile, 1=Off, 2=On
override rt_refraction: bool = true;

// --- Profile-aware effective option getters (1:1 with Photon shaders.properties profiles) ---

fn resolve_profile_bool(opt: u32, prof_default: bool) -> bool {
    if (opt == 1u) { return false; }
    if (opt == 2u) { return true; }
    return prof_default;
}

fn opt_shadow_color() -> bool {
    return resolve_profile_bool(shadow_color_opt, profile >= PROFILE_HIGH);
}

fn opt_shadow_vps() -> bool {
    return resolve_profile_bool(shadow_vps_opt, profile >= PROFILE_MEDIUM);
}

fn opt_shadow_ssrt() -> bool {
    return resolve_profile_bool(shadow_ssrt_opt, profile >= PROFILE_HIGH);
}

fn opt_environment_reflections() -> bool {
    return reflections && resolve_profile_bool(environment_reflections_opt, profile >= PROFILE_HIGH);
}

fn opt_shader_ao() -> u32 {
    if (shader_ao_opt == 1u) { return AO_MODE_NONE; }
    if (shader_ao_opt == 2u) { return AO_MODE_SSAO; }
    if (shader_ao_opt == 3u) { return AO_MODE_GTAO; }
    return select(AO_MODE_SSAO, AO_MODE_GTAO, profile >= PROFILE_HIGH);
}

fn opt_vl_fog() -> bool {
    return resolve_profile_bool(vl_fog_opt, profile >= PROFILE_MEDIUM);
}

fn opt_air_fog_colored_shafts() -> bool {
    return resolve_profile_bool(air_fog_colored_shafts_opt, profile >= PROFILE_ULTRA);
}

fn opt_water_caustics() -> bool {
    return resolve_profile_bool(water_caustics_opt, profile >= PROFILE_ULTRA);
}

fn opt_water_parallax() -> bool {
    return resolve_profile_bool(water_parallax_opt, profile >= PROFILE_HIGH);
}

fn opt_colored_lights() -> bool {
    return resolve_profile_bool(colored_lights_opt, profile >= PROFILE_ULTRA);
}

fn opt_rt_reflections_mode() -> u32 {
    if (!rt_enabled || !reflections) { return RT_REFL_OFF; }
    return rt_reflections_mode;
}

fn opt_rt_shadows_mode() -> u32 {
    if (!rt_enabled || !shadows) { return RT_SHADOW_OFF; }
    return rt_shadows_mode;
}

fn opt_rt_gi_mode() -> u32 {
    if (!rt_enabled || opt_shader_ao() == AO_MODE_NONE) { return RT_GI_OFF; }
    return rt_gi_mode;
}

fn opt_rt_block_lights() -> bool {
    if (!rt_enabled || colored_lights_opt == 1u) { return false; }
    return resolve_profile_bool(rt_block_lights, profile >= PROFILE_ULTRA);
}

fn opt_rt_refraction() -> bool {
    return rt_enabled && rt_refraction && refraction_mode != REFRACTION_OFF;
}
