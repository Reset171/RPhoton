// RPhoton quasi-random sequences, hashes, 1D noise, dithering, and hemisphere sampling.
// Ported 1:1 from Photon Shaders: random.glsl, dithering.glsl, sampling.glsl.

// --- R1 / R2 / R3 quasi-random sequences ---
// Pre-folded exact 1/phi constants match GLSL `const` evaluation bit-for-bit.

const R1_ALPHA: f32 = 0.6180339887689539;
const R2_ALPHA: vec2<f32> = vec2<f32>(0.7548776662678016, 0.5698402910299194);
const R3_ALPHA: vec3<f32> = vec3<f32>(0.8191725134077571, 0.6710436067289552, 0.5497004779347402);

fn r1_seed(n: i32, seed: f32) -> f32 {
    return fract(seed + f32(n) * R1_ALPHA);
}

fn r1(n: i32) -> f32 { return r1_seed(n, 0.5); }

fn r1_next(u: f32) -> f32 {
    return fract(u + R1_ALPHA);
}

fn r2_seed(n: i32, seed: vec2<f32>) -> vec2<f32> {
    return fract(seed + f32(n) * R2_ALPHA);
}

fn r2(n: i32) -> vec2<f32> { return r2_seed(n, vec2<f32>(0.5)); }

fn r2_next(u: vec2<f32>) -> vec2<f32> {
    return fract(u + R2_ALPHA);
}

fn r3_seed(n: i32, seed: vec3<f32>) -> vec3<f32> {
    return fract(seed + f32(n) * R3_ALPHA);
}

fn r3(n: i32) -> vec3<f32> { return r3_seed(n, vec3<f32>(0.5)); }

fn r3_next(u: vec3<f32>) -> vec3<f32> {
    return fract(u + R3_ALPHA);
}

// --- Integer hash (lowbias32) ---

fn lowbias32(x_in: u32) -> u32 {
    var x = x_in;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

fn lowbias32_inverse(x_in: u32) -> u32 {
    var x = x_in;
    x ^= x >> 16u;
    x *= 0x43021123u;
    x ^= (x >> 15u) ^ (x >> 30u);
    x *= 0x1d69e2a5u;
    x ^= x >> 16u;
    return x;
}

fn rand_next_float(state: ptr<function, u32>) -> f32 {
    let next = lowbias32(*state);
    *state = next;
    return f32(next) / f32(0xffffffffu);
}

fn rand_next_vec2(state: ptr<function, u32>) -> vec2<f32> {
    return vec2<f32>(rand_next_float(state), rand_next_float(state));
}

fn rand_next_vec3(state: ptr<function, u32>) -> vec3<f32> {
    return vec3<f32>(rand_next_float(state), rand_next_float(state), rand_next_float(state));
}

// --- David Hoskins float hashes (exact Photon implementation) ---

fn hash1_f(p_in: f32) -> f32 {
    var p = fract(p_in * 0.1031);
    p *= p + 33.33;
    p *= p + p;
    return fract(p);
}

fn hash1_v3(p3_in: vec3<f32>) -> f32 {
    var p3 = fract(p3_in * 0.1031);
    p3 += dot(p3, p3.zyx + vec3<f32>(31.32));
    return fract((p3.x + p3.y) * p3.z);
}

fn hash2_v2(p: vec2<f32>) -> vec2<f32> {
    var p3 = fract(vec3<f32>(p.xyx) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + vec3<f32>(33.33));
    return fract((p3.xx + p3.yz) * p3.zy);
}

fn hash2_v3(p3_in: vec3<f32>) -> vec2<f32> {
    var p3 = fract(p3_in * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + vec3<f32>(33.33));
    return fract((p3.xx + p3.yz) * p3.zy);
}

fn hash4_v2(p: vec2<f32>) -> vec4<f32> {
    var p4 = fract(vec4<f32>(p.xyxy) * vec4<f32>(0.1031, 0.1030, 0.0973, 0.1099));
    p4 += dot(p4, p4.wzxy + vec4<f32>(33.33));
    return fract((p4.xxyz + p4.yzzw) * p4.zywx);
}

fn hash4_v3(p: vec3<f32>) -> vec4<f32> {
    var p4 = fract(vec4<f32>(p.xyzx) * vec4<f32>(0.1031, 0.1030, 0.0973, 0.1099));
    p4 += dot(p4, p4.wzxy + vec4<f32>(33.33));
    return fract((p4.xxyz + p4.yzzw) * p4.zywx);
}

// 1D value noise matching GLSL modf semantics
fn noise_1d(x: f32) -> f32 {
    let m = modf(x);
    let i = m.whole;
    let f = cubic_smooth(m.fract);
    return mix(hash1_f(i), hash1_f(i + 1.0), f);
}

// --- Dithering (Bayer & Interleaved Gradient Noise) ---

fn bayer2(a_in: vec2<f32>) -> f32 {
    let a = floor(a_in);
    return fract(dot(a, vec2<f32>(0.5, a.y * 0.75)));
}

fn bayer4(a: vec2<f32>) -> f32 { return 0.25 * bayer2(0.5 * a) + bayer2(a); }
fn bayer8(a: vec2<f32>) -> f32 { return 0.25 * bayer4(0.5 * a) + bayer2(a); }
fn bayer16(a: vec2<f32>) -> f32 { return 0.25 * bayer8(0.5 * a) + bayer2(a); }
fn bayer32(a: vec2<f32>) -> f32 { return 0.25 * bayer16(0.5 * a) + bayer2(a); }

fn interleaved_gradient_noise(pos: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(0.06711056 * pos.x + 0.00583715 * pos.y));
}

fn interleaved_gradient_noise_t(pos: vec2<f32>, t: u32) -> f32 {
    return interleaved_gradient_noise(pos + vec2<f32>(5.588238 * f32(t & 63u)));
}

fn dither_8bit_f(x: f32, pattern: f32) -> f32 {
    return clamp01(x + (pattern - 0.5) / 255.0);
}

fn dither_8bit_v3(rgb: vec3<f32>, pattern: f32) -> vec3<f32> {
    return clamp01_3(rgb + vec3<f32>((pattern - 0.5) / 255.0));
}

// --- Sampling helpers ---

fn vogel_disc_sample(step_index: i32, step_count: i32, rotation: f32) -> vec2<f32> {
    let r = sqrt(f32(step_index) + 0.5) / sqrt(f32(step_count));
    let theta = f32(step_index) * 2.4 + rotation;
    return r * vec2<f32>(cos(theta), sin(theta));
}

fn uniform_sphere_sample(hash_in: vec2<f32>) -> vec3<f32> {
    let hx = hash_in.x * TAU;
    let hy = 2.0 * hash_in.y - 1.0;
    return vec3<f32>(vec2<f32>(sin(hx), cos(hx)) * sqrt(max0(1.0 - hy * hy)), hy);
}

fn uniform_hemisphere_sample(v: vec3<f32>, hash_in: vec2<f32>) -> vec3<f32> {
    let dir = uniform_sphere_sample(hash_in);
    return select(dir, -dir, dot(dir, v) < 0.0);
}

fn cosine_weighted_hemisphere_sample(v: vec3<f32>, hash_in: vec2<f32>) -> vec3<f32> {
    let dir = normalize(uniform_sphere_sample(hash_in) + v);
    return select(dir, -dir, dot(dir, v) < 0.0);
}
