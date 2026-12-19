// RPhoton shared math, fast approximations, geometry, rotations, and phase functions.
// Ported 1:1 from Photon Shaders: global.glsl, fast_math.glsl, geometry.glsl,
// phase_functions.glsl, rotation.glsl, slerp.glsl.

// --- Basic helpers ---

fn rcp(x: f32) -> f32 { return 1.0 / x; }
fn rcp2(v: vec2<f32>) -> vec2<f32> { return vec2<f32>(1.0) / v; }
fn rcp3(v: vec3<f32>) -> vec3<f32> { return vec3<f32>(1.0) / v; }
fn rcp4(v: vec4<f32>) -> vec4<f32> { return vec4<f32>(1.0) / v; }

fn clamp01(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }
fn clamp01_2(v: vec2<f32>) -> vec2<f32> { return clamp(v, vec2<f32>(0.0), vec2<f32>(1.0)); }
fn clamp01_3(v: vec3<f32>) -> vec3<f32> { return clamp(v, vec3<f32>(0.0), vec3<f32>(1.0)); }
fn clamp01_4(v: vec4<f32>) -> vec4<f32> { return clamp(v, vec4<f32>(0.0), vec4<f32>(1.0)); }

fn max0(x: f32) -> f32 { return max(x, 0.0); }
fn max0_2(v: vec2<f32>) -> vec2<f32> { return max(v, vec2<f32>(0.0)); }
fn max0_3(v: vec3<f32>) -> vec3<f32> { return max(v, vec3<f32>(0.0)); }
fn min1(x: f32) -> f32 { return min(x, 1.0); }

fn sqr(x: f32) -> f32 { return x * x; }
fn sqr2(v: vec2<f32>) -> vec2<f32> { return v * v; }
fn sqr3(v: vec3<f32>) -> vec3<f32> { return v * v; }
fn sqr4(v: vec4<f32>) -> vec4<f32> { return v * v; }
fn cube(x: f32) -> f32 { return x * x * x; }

fn pow4(x: f32) -> f32 { return sqr(sqr(x)); }
fn pow5(x: f32) -> f32 { return pow4(x) * x; }
fn pow6(x: f32) -> f32 { return sqr(cube(x)); }
fn pow7(x: f32) -> f32 { return pow6(x) * x; }
fn pow8(x: f32) -> f32 { return sqr(pow4(x)); }
fn pow12(x: f32) -> f32 { return cube(pow4(x)); }
fn pow16(x_in: f32) -> f32 {
    var x = x_in * x_in;
    x *= x;
    x *= x;
    x *= x;
    return x;
}
fn pow32(x_in: f32) -> f32 {
    let x = pow16(x_in);
    return x * x;
}
fn pow64(x_in: f32) -> f32 {
    let x = pow32(x_in);
    return x * x;
}
fn pow128(x_in: f32) -> f32 {
    let x = pow64(x_in);
    return x * x;
}
fn pow1d5(x: f32) -> f32 { return x * sqrt(max0(x)); }

fn max_of2(v: vec2<f32>) -> f32 { return max(v.x, v.y); }
fn max_of3(v: vec3<f32>) -> f32 { return max(v.x, max(v.y, v.z)); }
fn max_of4(v: vec4<f32>) -> f32 { return max(v.x, max(v.y, max(v.z, v.w))); }

fn min_of2(v: vec2<f32>) -> f32 { return min(v.x, v.y); }
fn min_of3(v: vec3<f32>) -> f32 { return min(v.x, min(v.y, v.z)); }
fn min_of4(v: vec4<f32>) -> f32 { return min(v.x, min(v.y, min(v.z, v.w))); }

fn length_squared2(v: vec2<f32>) -> f32 { return dot(v, v); }
fn length_squared3(v: vec3<f32>) -> f32 { return dot(v, v); }
fn rcp_length2(v: vec2<f32>) -> f32 { return inverseSqrt(dot(v, v)); }
fn rcp_length3(v: vec3<f32>) -> f32 { return inverseSqrt(dot(v, v)); }

fn normalize_safe2(v: vec2<f32>) -> vec2<f32> {
    let d = dot(v, v);
    return select(v * inverseSqrt(d), vec2<f32>(0.0), d <= 0.0);
}

fn normalize_safe3(v: vec3<f32>) -> vec3<f32> {
    let d = dot(v, v);
    return select(v * inverseSqrt(d), vec3<f32>(0.0), d <= 0.0);
}

fn sign_non_zero2(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(select(-1.0, 1.0, v.x >= 0.0), select(-1.0, 1.0, v.y >= 0.0));
}

fn sign_non_zero3(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        select(-1.0, 1.0, v.x >= 0.0),
        select(-1.0, 1.0, v.y >= 0.0),
        select(-1.0, 1.0, v.z >= 0.0)
    );
}

// --- Remapping & smoothing functions ---

fn linear_step(edge0: f32, edge1: f32, x: f32) -> f32 {
    return clamp01((x - edge0) / (edge1 - edge0));
}

fn linear_step_unclamped(edge0: f32, edge1: f32, x: f32) -> f32 {
    return (x - edge0) / (edge1 - edge0);
}

fn linear_step2(edge0: vec2<f32>, edge1: vec2<f32>, x: vec2<f32>) -> vec2<f32> {
    return clamp01_2((x - edge0) / (edge1 - edge0));
}

fn dampen(x_in: f32) -> f32 {
    let x = clamp01(x_in);
    return x * (2.0 - x);
}

fn lift(x: f32, amount: f32) -> f32 {
    return (x + x * amount) / (1.0 + x * amount);
}

fn lift3(x: vec3<f32>, amount: f32) -> vec3<f32> {
    return (x + x * amount) / (vec3<f32>(1.0) + x * amount);
}

fn cubic_smooth(x: f32) -> f32 { return sqr(x) * (3.0 - 2.0 * x); }
fn cubic_smooth2(x: vec2<f32>) -> vec2<f32> { return sqr2(x) * (vec2<f32>(3.0) - 2.0 * x); }
fn quintic_smooth(x: f32) -> f32 { return cube(x) * (x * (x * 6.0 - 15.0) + 10.0); }

fn get_uv_from_unit_range(val: f32, res: i32) -> f32 {
    let r = f32(res);
    return val * (1.0 - 1.0 / r) + (0.5 / r);
}

fn get_unit_range_from_uv(uv: f32, res: i32) -> f32 {
    let r = f32(res);
    return (uv - 0.5 / r) / (1.0 - 1.0 / r);
}

fn almost_identity(x: f32, m: f32, n: f32) -> f32 {
    if (x > m) {
        return x;
    }
    let a = 2.0 * n - m;
    let b = 2.0 * m - 3.0 * n;
    let t = x / m;
    return (a * t + b) * t * t + n;
}

fn almost_unit_identity(x: f32) -> f32 { return x * x * (2.0 - x); }

fn pulse(x_in: f32, center: f32, width: f32) -> f32 {
    let x = abs(x_in - center) / width;
    return select(1.0 - cubic_smooth(x), 0.0, x > 1.0);
}

fn pulse_periodic(x_in: f32, center: f32, width: f32, period: f32) -> f32 {
    let u = (x_in - center + 0.5 * period) / period;
    let x = fract(u) * period - (0.5 * period);
    return pulse(x, 0.0, width);
}

fn impulse(x: f32, peak: f32) -> f32 {
    let h = peak * x;
    return h * exp(1.0 - h);
}

fn cubic_length(v: vec2<f32>) -> f32 {
    return pow(cube(abs(v.x)) + cube(abs(v.y)), rcp(3.0));
}

fn quartic_length(v: vec2<f32>) -> f32 {
    return sqrt(sqrt(pow4(v.x) + pow4(v.y)));
}

// --- Fast trig & slerp ---

fn fast_acos(x: f32) -> f32 {
    let ax = abs(x);
    let p = (0.0464619 * ax - 0.201877) * ax + 1.57018;
    let res = p * sqrt(max0(1.0 - ax));
    return select(PI - res, res, x >= 0.0);
}

fn fast_acos2(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(fast_acos(v.x), fast_acos(v.y));
}

fn slerp(v0: vec3<f32>, v1: vec3<f32>, t: f32) -> vec3<f32> {
    let cos_theta = dot(v0, v1);
    if (cos_theta > 0.999) {
        return v0;
    }
    let theta = fast_acos(cos_theta);
    let rcp_sin_theta = rcp(sin(theta));
    let w0 = rcp_sin_theta * sin((1.0 - t) * theta);
    let w1 = rcp_sin_theta * sin(t * theta);
    return v0 * w0 + v1 * w1;
}

// --- Rotations ---

fn get_rotation_matrix_2d(angle: f32) -> mat2x2<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return mat2x2<f32>(c, -s, s, c);
}

// Matches Photon's rotation.glsl Rodriguez matrix (with upstream's `- mul.y` typo fixed to `- add.y`)
fn get_rotation_matrix_3d_cs(axis: vec3<f32>, cosine: f32, sine: f32) -> mat3x3<f32> {
    let mul = axis - axis * cosine;
    let add = axis * sine;
    let axis_sq = axis * axis;
    let diag = axis_sq + (cosine - cosine * axis_sq);
    return mat3x3<f32>(
        diag.x,
        axis.x * mul.y - add.z,
        axis.x * mul.z + add.y,
        axis.x * mul.y + add.z,
        diag.y,
        axis.y * mul.z - add.x,
        axis.x * mul.z - add.y,
        axis.y * mul.z + add.x,
        diag.z
    );
}

fn get_rotation_matrix_3d(axis: vec3<f32>, angle: f32) -> mat3x3<f32> {
    return get_rotation_matrix_3d_cs(axis, cos(angle), sin(angle));
}

// --- Geometry intersections ---

fn intersect_sphere_mu(mu: f32, r: f32, sphere_radius: f32) -> vec2<f32> {
    let disc = r * r * (mu * mu - 1.0) + sqr(sphere_radius);
    if (disc < 0.0) {
        return vec2<f32>(-1.0);
    }
    let s = sqrt(disc);
    return vec2<f32>(-r * mu) + vec2<f32>(-s, s);
}

fn intersect_sphere_ray(ray_origin: vec3<f32>, ray_dir: vec3<f32>, sphere_radius: f32) -> vec2<f32> {
    let b = dot(ray_origin, ray_dir);
    let disc = sqr(b) - dot(ray_origin, ray_origin) + sqr(sphere_radius);
    if (disc < 0.0) {
        return vec2<f32>(-1.0);
    }
    let s = sqrt(disc);
    return vec2<f32>(-b) + vec2<f32>(-s, s);
}

fn intersect_spherical_shell_mu(mu: f32, r: f32, inner_r: f32, outer_r: f32) -> vec2<f32> {
    let inner_d = intersect_sphere_mu(mu, r, inner_r);
    let outer_d = intersect_sphere_mu(mu, r, outer_r);
    let inner_hit = inner_d.y >= 0.0;
    let outer_hit = outer_d.y >= 0.0;
    if (!outer_hit) {
        return vec2<f32>(-1.0);
    }
    let d0 = select(max0(outer_d.x), inner_d.y, inner_hit && inner_d.x < 0.0);
    let d1 = select(outer_d.y, inner_d.x, inner_hit && inner_d.x > 0.0);
    return vec2<f32>(d0, d1);
}

fn intersect_spherical_shell_ray(ray_origin: vec3<f32>, ray_dir: vec3<f32>, inner_r: f32, outer_r: f32) -> vec2<f32> {
    let inner_d = intersect_sphere_ray(ray_origin, ray_dir, inner_r);
    let outer_d = intersect_sphere_ray(ray_origin, ray_dir, outer_r);
    let inner_hit = inner_d.y >= 0.0;
    let outer_hit = outer_d.y >= 0.0;
    if (!outer_hit) {
        return vec2<f32>(-1.0);
    }
    let d0 = select(max0(outer_d.x), inner_d.y, inner_hit && inner_d.x < 0.0);
    let d1 = select(outer_d.y, inner_d.x, inner_hit && inner_d.x > 0.0);
    return vec2<f32>(d0, d1);
}

fn intersect_cylindrical_shell(
    ray_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    inner_r: f32,
    outer_r: f32
) -> vec2<f32> {
    let len_o = length(ray_origin.xz);
    let rlen_d = rcp_length2(ray_dir.xz);
    let t1 = (inner_r - len_o) * rlen_d;
    let t2 = (outer_r - len_o) * rlen_d;
    return vec2<f32>(t1, t2);
}

// --- Phase functions ---

const ISOTROPIC_PHASE: f32 = 0.07957747154594767; // 0.25 / PI

fn rayleigh_phase(nu: f32) -> vec3<f32> {
    let depol = vec3<f32>(2.786, 2.842, 2.899) * 1e-2;
    let gamma = depol / (vec3<f32>(2.0) - depol);
    let k = vec3<f32>(3.0) / (16.0 * PI * (vec3<f32>(1.0) + 2.0 * gamma));
    let phase = (vec3<f32>(1.0) + 3.0 * gamma) + (vec3<f32>(1.0) - gamma) * sqr(nu);
    return k * phase;
}

fn henyey_greenstein_phase(nu: f32, g: f32) -> f32 {
    let gg = g * g;
    return (ISOTROPIC_PHASE - ISOTROPIC_PHASE * gg) / pow1d5(1.0 + gg - 2.0 * g * nu);
}

fn cornette_shanks_phase(nu: f32, g: f32) -> f32 {
    let gg = g * g;
    let p1 = 1.5 * (1.0 - gg) / (2.0 + gg);
    let p2 = (1.0 + nu * nu) / pow1d5(1.0 + gg - 2.0 * g * nu);
    return p1 * p2 * ISOTROPIC_PHASE;
}

fn klein_nishina_phase(nu: f32, e_param: f32) -> f32 {
    return e_param / (TAU * (e_param - e_param * nu + 1.0) * log(2.0 * e_param + 1.0));
}

fn klein_nishina_phase_area(nu: f32, e_param: f32, radius: f32) -> f32 {
    let r_eff = max(radius, EPS);
    let cosr = cos(r_eff);
    let sinr = sin(r_eff);
    var mu = nu * cosr + sqrt(max0(1.0 - nu * nu)) * sinr;
    if (nu > cosr) {
        mu = 1.0;
    }
    return e_param / (TAU * (e_param - e_param * mu + 1.0) * log(2.0 * e_param + 1.0));
}

fn nvidia_phase(nu: f32, g: f32, a: f32) -> f32 {
    let gg = g * g;
    return ((1.0 - gg) * (1.0 + a * nu * nu))
        / (PI * pow1d5(1.0 + gg - (2.0 * g * nu)) * 4.0 * (1.0 + (a * (1.0 + 2.0 * gg)) / 3.0));
}

fn nvidia_phase_area(nu: f32, g: f32, a: f32, radius: f32) -> f32 {
    let r_eff = max(radius, EPS);
    let cosr = cos(r_eff);
    let sinr = sin(r_eff);
    var mu = nu * cosr + sqrt(max0(1.0 - nu * nu)) * sinr;
    if (nu > cosr) {
        mu = 1.0;
    }
    let gg = g * g;
    return ((1.0 - gg) * (1.0 + a * mu * mu))
        / (PI * pow1d5(1.0 + gg - (2.0 * g * mu)) * 4.0 * (1.0 + (a * (1.0 + 2.0 * gg)) / 3.0));
}

fn bilambertian_plate_phase(nu: f32, k_d: f32) -> f32 {
    let phase = 2.0 * (-PI * nu * k_d + sqrt(clamp01(1.0 - sqr(nu))) + nu * fast_acos(-nu));
    return phase * rcp(3.0 * PI * PI);
}

// --- Pure Gerstner wave helper (shared by water, caustics, vertex, and GPU parity probes) ---

fn gerstner_wave(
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
