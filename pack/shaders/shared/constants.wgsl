// RPhoton shared constants, material IDs, and enums.
// Ported 1:1 from Photon Shaders (Copyright 2021-2025 Benjamin Stott "SixthSurge").

const EPS: f32 = 1e-6;
const E_CONST: f32 = 2.718281828459045;
const PI: f32 = 3.141592653589793;
const TAU: f32 = 6.283185307179586;
const HALF_PI: f32 = 1.5707963267948966;
const RCP_PI: f32 = 0.3183098861837907;
const DEGREE: f32 = 0.017453292519943295;
const GOLDEN_RATIO: f32 = 1.618033988749895;
const GOLDEN_ANGLE: f32 = 2.399963229728653;
const BLOCKLIGHT_SCALE: f32 = 6.0;

// Quasi-random sequence constants (R1 / R2 / R3)
const PHI1: f32 = 1.6180339887;
const PHI2: f32 = 1.3247179572;
const PHI3: f32 = 1.2207440846;

// Shadow distortion parameters (Photon defaults)
const SHADOW_DEPTH_SCALE: f32 = 0.2;
const SHADOW_DISTORTION_DEFAULT: f32 = 0.85;

// Water / glass / air indices of refraction
const AIR_IOR: f32 = 1.000293;
const WATER_IOR: f32 = 1.333;

// Material IDs (1:1 mapping from Photon block.properties: id = block_id - 10000)
const MAT_DEFAULT: u32 = 0u;
const MAT_WATER: u32 = 1u;
const MAT_SMALL_PLANTS: u32 = 2u;
const MAT_TALL_PLANTS_LOWER: u32 = 3u;
const MAT_TALL_PLANTS_UPPER: u32 = 4u;
const MAT_LEAVES: u32 = 5u;
const MAT_SAND: u32 = 7u;
const MAT_ICE: u32 = 8u;
const MAT_RED_SAND: u32 = 9u;
const MAT_GRANITE_DIORITE: u32 = 10u;
const MAT_OBSIDIAN_NETHER_BRICK: u32 = 11u;
const MAT_METALS: u32 = 12u;
const MAT_GEMS: u32 = 13u;
const MAT_STRONG_SSS: u32 = 14u;
const MAT_WEAK_SSS: u32 = 15u;
const MAT_CHORUS: u32 = 16u;
const MAT_END_STONE: u32 = 17u;
const MAT_METAL_TRANSPARENT: u32 = 18u;
const MAT_WARPED_STEM: u32 = 19u;
const MAT_CRIMSON_STEM: u32 = 23u;
const MAT_COPPER: u32 = 27u;
const MAT_COPPER_TRANSPARENT: u32 = 28u;
const MAT_WOOD: u32 = 29u;
const MAT_WOOD_TRANSPARENT: u32 = 30u;

// Emissive block material IDs (32..63 = Photon 10032..10063)
const MAT_LIGHT_SEA_LANTERN: u32 = 32u;
const MAT_LIGHT_END_ROD: u32 = 33u;
const MAT_LIGHT_GLOW_LICHEN: u32 = 34u;
const MAT_LIGHT_GLOWSTONE: u32 = 35u;
const MAT_LIGHT_TORCH: u32 = 36u;
const MAT_LIGHT_GLOW_BERRIES: u32 = 37u;
const MAT_LIGHT_REDSTONE: u32 = 38u;
const MAT_LIGHT_LAVA: u32 = 39u;
const MAT_LIGHT_FIRE: u32 = 40u;
const MAT_LIGHT_BREWING_STAND: u32 = 41u;
const MAT_LIGHT_JACK_O_LANTERN: u32 = 42u;
const MAT_LIGHT_SOUL: u32 = 43u;
const MAT_LIGHT_BEACON: u32 = 44u;
const MAT_LIGHT_END_PORTAL_FRAME: u32 = 45u;
const MAT_LIGHT_SCULK: u32 = 46u;
const MAT_LIGHT_PINK_GLOW: u32 = 47u;
const MAT_LIGHT_SEA_PICKLE: u32 = 48u;
const MAT_LIGHT_NETHER_PLANTS: u32 = 49u;
const MAT_LIGHT_CANDLES: u32 = 50u;
const MAT_LIGHT_OCHRE_FROGLIGHT: u32 = 51u;
const MAT_LIGHT_VERDANT_FROGLIGHT: u32 = 52u;
const MAT_LIGHT_PEARLESCENT_FROGLIGHT: u32 = 53u;
const MAT_LIGHT_ENCHANTING_TABLE: u32 = 54u;
const MAT_LIGHT_AMETHYST: u32 = 55u;
const MAT_LIGHT_CALIBRATED_SCULK: u32 = 56u;
const MAT_LIGHT_ACTIVE_SCULK: u32 = 57u;
const MAT_LIGHT_REDSTONE_BLOCK: u32 = 58u;
const MAT_LIGHT_EYEBLOSSOM: u32 = 59u;
const MAT_LIGHT_COPPER_TORCH: u32 = 60u;
const MAT_LIGHT_COPPER_BULB: u32 = 61u;
const MAT_LIGHT_NETHER_PORTAL: u32 = 62u;
const MAT_LIGHT_END_PORTAL: u32 = 63u;

const MAT_TRANSPARENT: u32 = 80u;
const MAT_TINT_GLASS_MIN: u32 = 81u;
const MAT_TINT_GLASS_MAX: u32 = 96u;
const MAT_TINTED_GLASS: u32 = 97u;

// Sprite tag bits (matching [[tags]] order in horizon-shaders.toml)
const TAG_WATER: u32 = 1u << 0u;
const TAG_FOLIAGE: u32 = 1u << 1u;
const TAG_LEAVES: u32 = 1u << 2u;
const TAG_GLASS: u32 = 1u << 3u;
const TAG_STAINED_GLASS: u32 = 1u << 4u;
const TAG_ICE: u32 = 1u << 5u;
const TAG_METAL: u32 = 1u << 6u;
const TAG_GEM: u32 = 1u << 7u;
const TAG_EMISSIVE: u32 = 1u << 8u;
const TAG_SSS_STRONG: u32 = 1u << 9u;
const TAG_SSS_WEAK: u32 = 1u << 10u;
const TAG_WOOD: u32 = 1u << 11u;
const TAG_COPPER: u32 = 1u << 12u;
const TAG_PORTAL: u32 = 1u << 13u;
const TAG_SCULK: u32 = 1u << 14u;
const TAG_LAVA: u32 = 1u << 15u;

// Entity material IDs (matching [[entity_materials]] in horizon-shaders.toml)
const EMAT_WEAK_SSS: u32 = 15u;
const EMAT_FULL_EMISSIVE: u32 = 33u;
const EMAT_DIM_EMISSIVE: u32 = 34u;
const EMAT_PARTIAL_EMISSIVE: u32 = 36u;
const EMAT_REDSTONE: u32 = 38u;
const EMAT_SCULK: u32 = 46u;
const EMAT_END_CRYSTAL: u32 = 47u;
const EMAT_SLIME: u32 = 64u;
const EMAT_BOAT: u32 = 101u;

// Profile indices
const PROFILE_LOW: u32 = 0u;
const PROFILE_MEDIUM: u32 = 1u;
const PROFILE_HIGH: u32 = 2u;
const PROFILE_ULTRA: u32 = 3u;

// Shader AO modes
const AO_MODE_NONE: u32 = 0u;
const AO_MODE_SSAO: u32 = 1u;
const AO_MODE_GTAO: u32 = 2u;

// Refraction modes
const REFRACTION_OFF: u32 = 0u;
const REFRACTION_ALL: u32 = 1u;
const REFRACTION_WATER_ONLY: u32 = 2u;

// Water texture modes
const WATER_TEX_OFF: u32 = 0u;
const WATER_TEX_HIGHLIGHT: u32 = 1u;
const WATER_TEX_VANILLA: u32 = 2u;
const WATER_TEX_HIGHLIGHT_UNDERGROUND: u32 = 3u;

// Auto exposure modes
const EXPOSURE_OFF: u32 = 0u;
const EXPOSURE_SIMPLE: u32 = 1u;
const EXPOSURE_HISTOGRAM: u32 = 2u;

// Aurora modes
const AURORA_NEVER: u32 = 0u;
const AURORA_RARELY: u32 = 1u;
const AURORA_ALWAYS: u32 = 2u;

// Tonemapper indices (matching Photon tonemap list)
const TM_LOTTES: u32 = 0u;
const TM_ACES_FIT: u32 = 1u;
const TM_ACES_FULL: u32 = 2u;
const TM_HEJL_2015: u32 = 3u;
const TM_HEJL_BURGESS: u32 = 4u;
const TM_TECH: u32 = 5u;
const TM_UNCHARTED_2: u32 = 6u;
const TM_OZIUS: u32 = 7u;
const TM_REINHARD: u32 = 8u;
const TM_REINHARD_JODIE: u32 = 9u;

// Debug view modes for stage-by-stage E2E parity checks
const DEBUG_NONE: u32 = 0u;
const DEBUG_SKY_MAP: u32 = 1u;
const DEBUG_CLOUDS: u32 = 2u;
const DEBUG_CLOUD_SHADOWS: u32 = 3u;
const DEBUG_AO: u32 = 4u;
const DEBUG_VL_FOG: u32 = 5u;
const DEBUG_SURFACE_NORMAL: u32 = 6u;
const DEBUG_SCATTERING_LUT: u32 = 7u;
const DEBUG_WEATHER: u32 = 8u;

// Custom Horizon Hardware Ray Tracing option indices
const RT_REFL_OFF: u32 = 0u;
const RT_REFL_WORLD: u32 = 1u;
const RT_REFL_FULL: u32 = 2u;

const RT_SHADOW_OFF: u32 = 0u;
const RT_SHADOW_CONTACT: u32 = 1u;
const RT_SHADOW_FULL: u32 = 2u;

const RT_GI_OFF: u32 = 0u;
const RT_GI_AO: u32 = 1u;
const RT_GI_FULL: u32 = 2u;
