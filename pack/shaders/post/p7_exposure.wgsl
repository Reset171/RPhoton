// RPhoton [[post]] compute pass 7: Auto-Exposure (Off / Simple / 32-bin Histogram)
// & smooth center depth tracking for auto-focus DoF.
// Ported 1:1 from Photon Shaders program/c4_taa_exposure.vsh.
// Single invocation writes frame_state_buf[FS_EXPOSURE] = (exposure, valid, median_lum, center_z).

const AE_MIN_EV: f32 = -1.0;
const AE_MAX_EV: f32 = 0.0;
const AE_RATE_DIM_TO_BRIGHT: f32 = 2.0;
const AE_RATE_BRIGHT_TO_DIM: f32 = 1.0;
const HISTOGRAM_BINS: u32 = 32u;
const HISTOGRAM_TARGET: f32 = 0.50;
const AE_TILES_X: i32 = 32;
const AE_TILES_Y: i32 = 18;
const AE_INV_TILES: vec2<f32> = vec2<f32>(1.0 / f32(AE_TILES_X), 1.0 / f32(AE_TILES_Y));
const AE_TILE_AREA: f32 = (1.0 / f32(AE_TILES_X)) * (1.0 / f32(AE_TILES_Y));

const AE_CALIBRATION: f32 = (12.5 / 100.0 / 1.2); // exp2(0.0) * K / ISO / 1.2
const AE_MIN_LUM: f32 = AE_CALIBRATION / exp2(-AE_MIN_EV);
const AE_MAX_LUM: f32 = AE_CALIBRATION / exp2(-AE_MAX_EV);
const AE_MIN_LOG_LUM: f32 = log2(AE_MIN_LUM);
const AE_MAX_LOG_LUM: f32 = log2(AE_MAX_LUM);

fn ae_bin_from_luminance(lum: f32) -> f32 {
    if (lum <= AE_MIN_LUM) {
        return 0.0;
    }
    let rcp_range = 1.0 / (AE_MAX_LOG_LUM - AE_MIN_LOG_LUM);
    let log_lum = clamp01((log2(lum) - AE_MIN_LOG_LUM) * rcp_range);
    return min(f32(HISTOGRAM_BINS) * log_lum, f32(HISTOGRAM_BINS) - 1.0);
}

fn ae_luminance_from_bin(bin: u32) -> f32 {
    let range = AE_MAX_LOG_LUM - AE_MIN_LOG_LUM;
    let t = f32(bin) * rcp(f32(HISTOGRAM_BINS));
    return exp2(t * range + AE_MIN_LOG_LUM);
}

fn ae_lane_mask(lane: u32) -> vec4<f32> {
    return vec4<f32>(
        select(0.0, 1.0, lane == 0u),
        select(0.0, 1.0, lane == 1u),
        select(0.0, 1.0, lane == 2u),
        select(0.0, 1.0, lane == 3u)
    );
}

fn ae_measure_simple(use_bt5: bool, taa_dims: vec2<i32>) -> f32 {
    let bt5_area = 1.0 / f32(BT5_SIZE.x * BT5_SIZE.y);
    var sum_rgb = vec3<f32>(0.0);
    if (use_bt5) {
        // Raw 13-tap CoD AW mip BT5 (30x17) in bloom_a prevents single-pixel glint flicker
        for (var y: i32 = 0; y < BT5_SIZE.y; y = y + 1) {
            for (var x: i32 = 0; x < BT5_SIZE.x; x = x + 1) {
                sum_rgb += max0_3(textureLoad(bloom_a, BT5_ORIG + vec2<i32>(x, y), 0).rgb);
            }
        }
        let avg_rgb = sum_rgb * bt5_area;
        return clamp(dot(avg_rgb, LUMINANCE_REC2020), AE_MIN_LUM, AE_MAX_LUM);
    }
    let max_t = taa_dims - vec2<i32>(1);
    for (var y: i32 = 0; y < AE_TILES_Y; y = y + 1) {
        for (var x: i32 = 0; x < AE_TILES_X; x = x + 1) {
            let uv = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5)) * AE_INV_TILES;
            let t = clamp(vec2<i32>(uv * vec2<f32>(taa_dims)), vec2<i32>(0), max_t);
            sum_rgb += max0_3(textureLoad(taa_history, t, 0).rgb);
        }
    }
    let avg_rgb = sum_rgb * AE_TILE_AREA;
    return clamp(dot(avg_rgb, LUMINANCE_REC2020), AE_MIN_LUM, AE_MAX_LUM);
}

fn ae_accum_histogram_sample(rgb: vec3<f32>, tile_area: f32) {
    let lum = dot(rgb, LUMINANCE_AP1);
    let bin = ae_bin_from_luminance(lum);
    let b0 = min(u32(bin), HISTOGRAM_BINS - 1u);
    let b1 = min(b0 + 1u, HISTOGRAM_BINS - 1u);
    let w1 = fract(bin);
    let g0 = 32u + (b0 >> 2u);
    let g1 = 32u + (b1 >> 2u);
    frame_state_buf[g0] = frame_state_buf[g0] + ae_lane_mask(b0 & 3u) * ((1.0 - w1) * tile_area);
    frame_state_buf[g1] = frame_state_buf[g1] + ae_lane_mask(b1 & 3u) * (w1 * tile_area);
}

fn ae_measure_histogram(use_bt5: bool, taa_dims: vec2<i32>) -> f32 {
    // 32 histogram bins stored in frame_state_buf[32..39] (8 x vec4<f32>)
    for (var g: u32 = 0u; g < 8u; g = g + 1u) {
        frame_state_buf[32u + g] = vec4<f32>(0.0);
    }
    if (use_bt5) {
        let bt5_area = 1.0 / f32(BT5_SIZE.x * BT5_SIZE.y);
        for (var y: i32 = 0; y < BT5_SIZE.y; y = y + 1) {
            for (var x: i32 = 0; x < BT5_SIZE.x; x = x + 1) {
                let rgb = max0_3(textureLoad(bloom_a, BT5_ORIG + vec2<i32>(x, y), 0).rgb);
                ae_accum_histogram_sample(rgb, bt5_area);
            }
        }
    } else {
        let max_t = taa_dims - vec2<i32>(1);
        for (var y: i32 = 0; y < AE_TILES_Y; y = y + 1) {
            for (var x: i32 = 0; x < AE_TILES_X; x = x + 1) {
                let uv = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5)) * AE_INV_TILES;
                let t = clamp(vec2<i32>(uv * vec2<f32>(taa_dims)), vec2<i32>(0), max_t);
                let rgb = max0_3(textureLoad(taa_history, t, 0).rgb);
                ae_accum_histogram_sample(rgb, AE_TILE_AREA);
            }
        }
    }

    var cdf = 0.0;
    var lum_out = AE_MAX_LUM;
    var found = false;
    for (var k: u32 = 0u; k < HISTOGRAM_BINS; k = k + 1u) {
        let v = frame_state_buf[32u + (k >> 2u)];
        let lane = k & 3u;
        var val = v.x;
        if (lane == 1u) { val = v.y; }
        else if (lane == 2u) { val = v.z; }
        else if (lane == 3u) { val = v.w; }
        cdf += val;
        if (!found && cdf > HISTOGRAM_TARGET) {
            lum_out = ae_luminance_from_bin(k);
            found = true;
        }
    }
    return clamp(lum_out, AE_MIN_LUM, AE_MAX_LUM);
}

fn compute(input: ComputeInput) {
    if (!input.in_bounds || input.cell.x != 0u || input.cell.y != 0u) {
        return;
    }

    let prev_state = frame_state_buf[FS_EXPOSURE];
    let prev_valid = prev_state.y > 0.5
        && ((frame.reset_reasons & (REASON_LOAD | REASON_RESET | REASON_WORLD | REASON_TELEPORT)) == 0u);
    let dt = clamp(frame.delta_time, 0.0, 0.5);

    // Track smoothed center depth for auto-focus DoF (0.1s half-life)
    let depth_dims = vec2<i32>(textureDimensions(scene_depth));
    let center_d = textureLoad(scene_depth, depth_dims / 2, 0);
    let center_z_raw = clamp(linearize_depth_proj(frame.projection_inverse, center_d), 0.05, frame.render_distance);
    var center_z = center_z_raw;
    if (prev_valid && prev_state.w > 0.05 && dt > 0.0) {
        let w_z = exp2(-dt / 0.1);
        center_z = mix(center_z_raw, prev_state.w, w_z);
    }

    var exposure = exp2(-manual_exposure_value);
    var lum_out = AE_CALIBRATION / max(exposure, EPS);

    let mode = auto_exposure_mode;
    if (mode != EXPOSURE_OFF) {
        let use_bt5 = bloom_on && debug_view == 0u;
        let taa_dims = vec2<i32>(textureDimensions(taa_history));
        if (mode == EXPOSURE_SIMPLE) {
            lum_out = ae_measure_simple(use_bt5, taa_dims);
        } else {
            lum_out = ae_measure_histogram(use_bt5, taa_dims);
        }

        let target_exp = AE_CALIBRATION / max(lum_out, EPS);
        var prev_exp = prev_state.x;
        if (!prev_valid || !(prev_exp > 0.0 && prev_exp < 1e4)) {
            prev_exp = target_exp;
        }
        let rate = select(AE_RATE_BRIGHT_TO_DIM, AE_RATE_DIM_TO_BRIGHT, target_exp < prev_exp);
        let blend_w = exp(-rate * dt);
        exposure = mix(target_exp, prev_exp, blend_w);
    }

    frame_state_buf[FS_EXPOSURE] = vec4<f32>(exposure, 1.0, lum_out, center_z);
}
