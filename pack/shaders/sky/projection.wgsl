// RPhoton sky map projection (192x108 omnidirectional sky LUT).
// Ported 1:1 from Photon Shaders include/sky/projection.glsl (Hillaire EGSR 2020).

const SKY_MAP_WIDTH: i32 = 191;
const SKY_MAP_HEIGHT: i32 = 108;
const SKY_MAP_PIXEL_SIZE: vec2<f32> = vec2<f32>(1.0 / 191.0, 1.0 / 108.0);
// RPhoton renders the kept sky_map at 384x216 (383 sky columns + 1 metadata column) for sharper
// mirror reflections while keeping Photon's exact project_sky/unproject_sky parity math.
const SKY_MAP_TEX_W: f32 = 384.0;
const SKY_MAP_TEX_H: f32 = 216.0;
const SKY_MAP_DATA_X: i32 = 383;
const SKY_MAP_UV_FROM_PROJ_X: f32 = (192.0 / 191.0) * (383.0 / 384.0);
const SKY_MAP_PROJ_FROM_UV_X: f32 = (384.0 / 383.0) * (191.0 / 192.0);

fn sky_map_uv_from_dir(direction: vec3<f32>) -> vec2<f32> {
    let p = project_sky(direction);
    return vec2<f32>(p.x * SKY_MAP_UV_FROM_PROJ_X, p.y);
}

fn sky_map_dir_from_uv(uv: vec2<f32>) -> vec3<f32> {
    return unproject_sky(vec2<f32>(uv.x * SKY_MAP_PROJ_FROM_UV_X, uv.y));
}

fn project_sky(direction: vec3<f32>) -> vec2<f32> {
    let projected_dir = normalize_safe2(direction.xz);

    let azimuth_angle = PI + atan2(projected_dir.x, -projected_dir.y);
    let altitude_angle = HALF_PI - fast_acos(clamp(direction.y, -1.0, 1.0));

    var coord: vec2<f32>;
    coord.x = azimuth_angle * (1.0 / TAU);
    coord.y = 0.5 + 0.5 * sign(altitude_angle) * sqrt(2.0 * RCP_PI * abs(altitude_angle));

    // Horizontal padding (2 texels each side)
    const PAD_AMOUNT: f32 = 2.0;
    const MUL_X: f32 = 1.0 - 2.0 * PAD_AMOUNT * SKY_MAP_PIXEL_SIZE.x;
    const ADD_X: f32 = PAD_AMOUNT * SKY_MAP_PIXEL_SIZE.x;
    coord.x = coord.x * MUL_X + ADD_X;

    coord.x *= 191.0 / 192.0;

    return coord;
}

fn unproject_sky(coord_in: vec2<f32>) -> vec3<f32> {
    var coord = coord_in;
    coord.x *= 192.0 / 191.0;

    const PAD_AMOUNT: f32 = 2.0;
    const MUL_X: f32 = 1.0 / (1.0 - 2.0 * PAD_AMOUNT * SKY_MAP_PIXEL_SIZE.x);
    const ADD_X: f32 = (PAD_AMOUNT * SKY_MAP_PIXEL_SIZE.x) * -MUL_X;
    coord.x = fract(coord.x * MUL_X + ADD_X);

    // Non-linear mapping of altitude angle (EGSR 2020 Section 5.3)
    coord.y = select(sqr(2.0 * coord.y - 1.0), -sqr(1.0 - 2.0 * coord.y), coord.y < 0.5);

    let azimuth_angle = coord.x * TAU - PI;
    let altitude_angle = coord.y * HALF_PI;

    let altitude_cos = cos(altitude_angle);
    let altitude_sin = sin(altitude_angle);
    let azimuth_cos = cos(azimuth_angle);
    let azimuth_sin = sin(azimuth_angle);

    return vec3<f32>(
        altitude_cos * azimuth_sin,
        altitude_sin,
        -altitude_cos * azimuth_cos
    );
}
