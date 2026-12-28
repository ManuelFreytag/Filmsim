// MLX Metal kernel body for O(1) Campbell macro-pitch compound shot-noise dye synthesis.
// Compiled with crystals_campbell_common.metal as header.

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

for (uint ch = 0u; ch < 3u; ++ch) {
    float eff_e = exposure[base3 + ch] * dev_act / (1.0f + inh_map[base3 + ch]);
    uint tbl_base = ch * n_bins;
    float mu;
    float v2;

    if (eff_e <= 1e-12f) {
        mu = mean_od_lut[tbl_base];
        v2 = var_area_lut[tbl_base];
    } else {
        float log10_e = log(eff_e) * kCampLn10Inv;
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

    uint4 h = camp_pcg4d(uint4(px, py, ch, frame_seed ^ 0xA511E9B3u));
    float u = float(h.x) * (1.0f / 4294967296.0f);
    float z = clamp(camp_norm_inv(u), -4.5f, 4.5f);
    float s2 = log(1.0f + var_d / (mu * mu));
    out_cmy[base3 + ch] = mu * exp(sqrt(s2) * z - 0.5f * s2);
}
