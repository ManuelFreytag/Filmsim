// MLX Metal kernel body for O(1) Campbell macro-pitch compound shot-noise dye synthesis
// with unit-sum 3x3 dye-cloud spatial correlation and Beer-Lambert transmittance-mean matching.

uint idx = thread_position_in_grid.x;
uint n_pixels = uint(int_params[0]);
if (idx >= n_pixels) return;

uint width = uint(int_params[1]);
uint frame_seed = uint(int_params[2]);
uint n_bins = uint(int_params[3]);
uint row_off = uint(int_params[4]);

float log_e_min = float_params[0];
float inv_log_step = float_params[1];
float inv_pixel_area = float_params[2];

uint py = row_off + idx / width;
uint px = idx - (idx / width) * width;
uint base3 = idx * 3u;
float dev_act = dev_map[idx];
float max_bin_f = float(n_bins - 1u);
uint max_bin_idx = n_bins - 2u;
uint seed_mix = frame_seed ^ 0xA511E9B3u;

for (uint ch = 0u; ch < 3u; ++ch) {
    float eff_e = exposure[base3 + ch] * dev_act / (1.0f + inh_map[base3 + ch]);
    uint tbl_base = ch * n_bins;
    float mu;
    float v2;

    if (eff_e <= 1e-12f) {
        mu = mean_od_lut[tbl_base];
        v2 = var_area_lut[tbl_base];
    } else {
        float log10_e = log(eff_e) * kLn10Inv;
        float t = clamp((log10_e - log_e_min) * inv_log_step, 0.0f, max_bin_f);
        uint bin = min(uint(t), max_bin_idx);
        float frac = t - float(bin);
        mu = mix(mean_od_lut[tbl_base + bin], mean_od_lut[tbl_base + bin + 1u], frac);
        v2 = mix(var_area_lut[tbl_base + bin], var_area_lut[tbl_base + bin + 1u], frac);
    }

    if (mu <= 1e-7f) {
        out_cmy[base3 + ch] = 0.0f;
        continue;
    }

    float var_d = max(v2 * inv_pixel_area, 0.0f);
    if (var_d <= 1e-12f) {
        out_cmy[base3 + ch] = mu;
        continue;
    }

    float w1 = float_params[3u + ch];
    float z_unit;
    float sum_k2;
    if (w1 > 1e-4f) {
        float inv_norm = 1.0f / (1.0f + 2.0f * w1);
        float k0 = inv_norm;
        float k1 = w1 * inv_norm;
        float sum_k2_1d = k0 * k0 + 2.0f * k1 * k1;
        sum_k2 = sum_k2_1d * sum_k2_1d;

        float z_acc = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            float wy = (dy == 0) ? k0 : k1;
            uint ny = uint(int(py) + dy + 1048576);
            for (int dx = -1; dx <= 1; ++dx) {
                float wx = (dx == 0) ? k0 : k1;
                uint nx = uint(int(px) + dx + 1048576);
                uint4 h = pcg4d(uint4(nx, ny, ch, seed_mix));
                float u = float(h.x) * (1.0f / 4294967296.0f);
                z_acc += (wx * wy) * clamp(fast_norm_inv_clamped(u, 1e-5f), -4.5f, 4.5f);
            }
        }
        z_unit = clamp(z_acc / sqrt(sum_k2), -4.5f, 4.5f);
    } else {
        sum_k2 = 1.0f;
        uint4 h = pcg4d(uint4(px + 1048576u, py + 1048576u, ch, seed_mix));
        float u = float(h.x) * (1.0f / 4294967296.0f);
        z_unit = clamp(fast_norm_inv_clamped(u, 1e-5f), -4.5f, 4.5f);
    }

    float var_d_1px = var_d * sum_k2;
    float mu_arith = mu + 0.5f * kLn10 * min(var_d_1px, mu * 0.5f);
    float s2 = log(1.0f + var_d_1px / (mu_arith * mu_arith));
    out_cmy[base3 + ch] = mu_arith * exp(sqrt(s2) * z_unit - 0.5f * s2);
}
