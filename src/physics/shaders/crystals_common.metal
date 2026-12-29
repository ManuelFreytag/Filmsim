#include <metal_stdlib>
using namespace metal;

#ifndef FILM_NEGATIVE
#define FILM_NEGATIVE 0
#endif

constant float kNegHalfLog2E = -0.72134752f;
constant float kCutLog2 = -5.77078016f;
constant float kNegLog2Ten = -3.32192809f;
constant float kLog10Two = 0.3010299957f;
constant float kFixedPointScale = 1048576.0f;
constant float kInvFixedPointScale = 1.0f / 1048576.0f;
constant float kSigmaSubCoeff = 0.35f;
constant float kMaxSigmaSubUm = 1.10f;
constant float kLn10 = 2.30258509f;
constant float kLn10Inv = 1.0f / 2.30258509f;

struct DispatchParams {
    uint W;
    uint H;
    uint n_samples;
    uint frame_seed;
    uint photon_threshold;
    uint tile_x0;
    uint tile_y0;
    uint grid_x;
    uint grid_y;
    int exp_w;
    int exp_h;
    int halo_off_x;
    int halo_off_y;
    float x0_um;
    float y0_um;
    float px_size_um;
    float cell_um;
    float dye_mult;
    float inv_y_step;
    float sigma_sub;
    float var_sub;
};

struct ChannelLayer {
    uint k_offset;
    float mean_r;
    float ln_sig_log2;
    float dye_w;
    float rf[3];
    float pi_es[3];
    float ein[3];
    float p_bound[3];
    float r_max2[3];
    float r_max_ch2;
    float r_max_ch;
    float r_max_full_px;
    float bound_eff_e;
    uint photon_threshold;
};

struct CrystalCandidate {
    uint tier;
    uint uz_bits;
    float gx;
    float gy;
    float uw;
    float pt_d2;
    bool hit;
};

struct CrystalCloud {
    float gx;
    float gy;
    float amp;
    float inv_2var_log2;
    float var_eff;
    bool active;
};

// Counter-based 4D PCG hash (Jarzynski & Olano 2020) — zero global state, deterministic per cell
inline uint4 pcg4d(uint4 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    v ^= v >> 16u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    return v;
}

inline float4 rand4(uint4 seed) {
    return float4(pcg4d(seed)) * (1.0f / 4294967296.0f);
}

// Fast rational inverse-normal approximation (Acklam / Moro style) mapping u in (0,1) -> N(0,1)
inline float fast_norm_inv_clamped(float u, float eps) {
    float p = clamp(u, eps, 1.0f - eps) - 0.5f;
    float r = p * p;
    return p * (((-25.44106f * r + 41.39119f) * r - 18.61500f) * r + 2.506628f) /
               ((((3.130829f * r - 21.06224f) * r + 23.08337f) * r - 8.473511f) * r + 1.0f);
}

inline float fast_norm_inv(float u) {
    return fast_norm_inv_clamped(u, 1e-4f);
}

// Exact T-photon quantum latent-image probability: P(N >= T) for N ~ Poisson(mu)
inline float latent_prob_poisson(float mu, uint threshold) {
    if (mu <= 1e-5f) return 0.0f;
    if (threshold <= 1u) return saturate(1.0f - exp(-mu));
    if (threshold == 4u) {
        if (mu >= 18.0f) return 1.0f;
        float m2 = mu * mu;
        float poly = 1.0f + mu + 0.5f * m2 + (1.0f / 6.0f) * (m2 * mu);
        return saturate(1.0f - exp(-mu) * poly);
    }
    float mu_cap = max(18.0f, float(threshold) + 6.0f * sqrt(float(threshold)) + 6.0f);
    if (mu >= mu_cap) return 1.0f;
    float term = 1.0f;
    float poly = 1.0f;
    for (uint j = 1u; j < threshold; ++j) {
        term *= mu / float(j);
        poly += term;
    }
    return saturate(1.0f - exp(-mu) * poly);
}

// O(1) exact deterministic Poisson(lambda) count draw via 7-step binary search over 128-bin CDF
inline uint sample_poisson_cdf(
    uint ch,
    uint4 seed,
    uint k_offset,
    const threadgroup float* poisson_cdf
) {
    float4 r = rand4(seed);
    float u = clamp(r.x, 0.0f, 0.99999994f);
    uint cdf_base = ch * 128u;
    uint lo = 0u;
    uint hi = 127u;
    for (uint bit = 0u; bit < 7u; ++bit) {
        uint mid = (lo + hi) >> 1u;
        if (u > poisson_cdf[cdf_base + mid]) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return min(k_offset + lo, 1023u);
}

// Linear interpolation in 128-bin threadgroup SRAM table for Ein_cut^-1(y) / ln(10)
inline float lookup_ein_inv(
    float y,
    float inv_y_step,
    const threadgroup float* tg_ein_inv
) {
    float t = clamp(y * inv_y_step, 0.0f, 127.0f);
    uint idx = min(uint(t), 126u);
    return mix(tg_ein_inv[idx], tg_ein_inv[idx + 1u], t - float(idx));
}

inline float box_dist2(float x, float y, float x0, float x1, float y0, float y1) {
    float dx = max(max(x0 - x, 0.0f), x - x1);
    float dy = max(max(y0 - y, 0.0f), y - y1);
    return dx * dx + dy * dy;
}

inline float rect_rect_dist2(
    float ax0, float ax1, float ay0, float ay1,
    float bx0, float bx1, float by0, float by1
) {
    float dx = max(max(ax0 - bx1, bx0 - ax1), 0.0f);
    float dy = max(max(ay0 - by1, by0 - ay1), 0.0f);
    return dx * dx + dy * dy;
}

template <typename FloatBufA, typename FloatBufB>
inline void load_sram_tables(
    uint tid,
    uint tg_size,
    FloatBufA poisson_cdf,
    FloatBufB ein_inv_lut,
    threadgroup float* tg_pcdf,
    threadgroup float* tg_ein_inv
) {
    for (uint idx = tid; idx < 384u; idx += tg_size) {
        tg_pcdf[idx] = poisson_cdf[idx];
    }
    for (uint idx = tid; idx < 128u; idx += tg_size) {
        tg_ein_inv[idx] = ein_inv_lut[idx];
    }
}

template <typename IntBuf, typename FloatBuf>
inline DispatchParams load_dispatch_params(
    IntBuf int_params,
    FloatBuf roi_params
) {
    DispatchParams p;
    p.W = uint(int_params[0]);
    p.H = uint(int_params[1]);
    p.n_samples = uint(int_params[2]);
    p.frame_seed = uint(int_params[3]);
    p.photon_threshold = max(1u, uint(int_params[4]));
    p.tile_x0 = uint(int_params[5]);
    p.tile_y0 = uint(int_params[6]);
    p.grid_x = uint(int_params[7]);
    p.grid_y = uint(int_params[8]);
    p.exp_w = int_params[9];
    p.exp_h = int_params[10];
    p.halo_off_x = int_params[11];
    p.halo_off_y = int_params[12];
    p.x0_um = roi_params[0];
    p.y0_um = roi_params[1];
    p.px_size_um = roi_params[2];
    p.cell_um = roi_params[3];
    p.dye_mult = roi_params[4];
    p.inv_y_step = roi_params[5];
    float sub_pitch_um = p.px_size_um / sqrt(float(p.n_samples));
    p.sigma_sub = min(kSigmaSubCoeff * sub_pitch_um, kMaxSigmaSubUm);
    p.var_sub = p.sigma_sub * p.sigma_sub;
    return p;
}

template <typename FloatBufA, typename FloatBufB>
inline ChannelLayer load_channel_layer(
    uint ch,
    FloatBufA layer_params,
    FloatBufB tier_params,
    float dye_mult,
    float var_sub,
    float px_size_um
) {
    ChannelLayer cl;
    uint lp_base = ch * 4u;
    cl.k_offset = uint(layer_params[lp_base + 0u]);
    cl.mean_r = layer_params[lp_base + 1u];
    cl.ln_sig_log2 = layer_params[lp_base + 2u];
    cl.dye_w = layer_params[lp_base + 3u];

    uint tp_base = ch * 9u;
    float max_r_scale = exp2(2.4f * cl.ln_sig_log2);
    float max_r2_all = 0.0f;
    for (uint t = 0u; t < 3u; ++t) {
        cl.rf[t] = tier_params[tp_base + t];
        cl.pi_es[t] = tier_params[tp_base + 3u + t];
        cl.ein[t] = tier_params[tp_base + 6u + t];
        cl.p_bound[t] = 0.0f;
        float ms = dye_mult * cl.mean_r * cl.rf[t] * max_r_scale;
        cl.r_max2[t] = 8.0f * (ms * ms + var_sub);
        max_r2_all = max(max_r2_all, cl.r_max2[t]);
    }
    cl.r_max_ch2 = max_r2_all;
    cl.r_max_ch = sqrt(max_r2_all);
    cl.r_max_full_px = cl.r_max_ch / max(px_size_um, 1e-4f);
    return cl;
}

inline void update_channel_culling(
    thread ChannelLayer& cl,
    float bound_eff_e,
    uint photon_threshold
) {
    cl.bound_eff_e = bound_eff_e;
    cl.photon_threshold = photon_threshold;
#if FILM_NEGATIVE
    float max_r_scale = exp2(2.4f * cl.ln_sig_log2);
    float r_max_ch2 = 0.0f;
    for (uint t = 0u; t < 3u; ++t) {
        float r_max = cl.mean_r * cl.rf[t] * max_r_scale;
        float mu_max = cl.pi_es[t] * (r_max * r_max) * bound_eff_e;
        cl.p_bound[t] = latent_prob_poisson(mu_max, photon_threshold);
        if (cl.p_bound[t] > 0.0f) {
            r_max_ch2 = max(r_max_ch2, cl.r_max2[t]);
        }
    }
#else
    float min_r_scale = exp2(-2.4f * cl.ln_sig_log2);
    float r_max_ch2 = 0.0f;
    for (uint t = 0u; t < 3u; ++t) {
        float r_min = cl.mean_r * cl.rf[t] * min_r_scale;
        float mu_min = cl.pi_es[t] * (r_min * r_min) * bound_eff_e;
        cl.p_bound[t] = latent_prob_poisson(mu_min, photon_threshold);
        if (cl.p_bound[t] < 1.0f) {
            r_max_ch2 = max(r_max_ch2, cl.r_max2[t]);
        }
    }
#endif
    cl.r_max_ch2 = r_max_ch2;
    cl.r_max_ch = sqrt(r_max_ch2);
}

inline CrystalCandidate sample_crystal_candidate(
    uint cx_u,
    uint cy_u,
    float cell_x0,
    float cell_y0,
    uint k,
    uint ch,
    uint frame_seed,
    float cell_um,
    float sub_cdf0,
    float sub_cdf1,
    const thread ChannelLayer& cl,
    float cell_d2,
    float box_x0,
    float box_x1,
    float box_y0,
    float box_y1
) {
    CrystalCandidate cand;
    cand.hit = false;

    uint4 h = pcg4d(uint4(cx_u, cy_u, (ch << 10u) | k, frame_seed));
    float u_tier = float(h.y) * (1.0f / 4294967296.0f);
    uint tier = (u_tier < sub_cdf0) ? 0u : ((u_tier < sub_cdf1) ? 1u : 2u);
    float uw = float(h.w) * (1.0f / 4294967296.0f);
#if FILM_NEGATIVE
    if (uw >= cl.p_bound[tier] || cell_d2 > cl.r_max2[tier]) {
        return cand;
    }
#else
    if (uw < cl.p_bound[tier] || cell_d2 > cl.r_max2[tier]) {
        return cand;
    }
#endif

    float ux = float(h.x & 0xFFFFu) * (1.0f / 65536.0f);
    float uy = float(h.x >> 16u) * (1.0f / 65536.0f);
    float gx = cell_x0 + ux * cell_um;
    float gy = cell_y0 + uy * cell_um;
    float pt_d2 = box_dist2(gx, gy, box_x0, box_x1, box_y0, box_y1);
    if (pt_d2 > cl.r_max2[tier]) {
        return cand;
    }

    cand.tier = tier;
    cand.uz_bits = h.z;
    cand.gx = gx;
    cand.gy = gy;
    cand.uw = uw;
    cand.pt_d2 = pt_d2;
    cand.hit = true;
    return cand;
}

inline CrystalCloud evaluate_crystal_cloud(
    const thread CrystalCandidate& cand,
    float eff_e,
    float dye_mult,
    float var_sub,
    float inv_y_step,
    uint photon_threshold,
    const thread ChannelLayer& cl,
    const threadgroup float* tg_ein_inv
) {
    CrystalCloud cloud;
    cloud.active = false;

#if FILM_NEGATIVE
    if (eff_e <= 0.0f) {
        return cloud;
    }
#endif

    float uz = float(cand.uz_bits) * (1.0f / 4294967296.0f);
    float z_norm = clamp(fast_norm_inv(uz), -2.4f, 2.4f);
    float r_um = cl.mean_r * cl.rf[cand.tier] * exp2(cl.ln_sig_log2 * z_norm);
    float sigma_dye = dye_mult * r_um;
    float var_dye = sigma_dye * sigma_dye;
    float var_eff = var_dye + var_sub;
    if (cand.pt_d2 > 8.0f * var_eff) {
        return cloud;
    }

    float mu = cl.pi_es[cand.tier] * (r_um * r_um) * eff_e;
#if FILM_NEGATIVE
    if (cand.uw >= latent_prob_poisson(mu, photon_threshold)) {
        return cloud;
    }
#else
    if (cand.uw < latent_prob_poisson(mu, photon_threshold)) {
        return cloud;
    }
#endif

    float amp = (var_sub <= 1e-10f)
        ? (cl.dye_w * cl.rf[cand.tier])
        : lookup_ein_inv(
            (var_dye / var_eff) * cl.ein[cand.tier],
            inv_y_step,
            tg_ein_inv
        );
    cloud.gx = cand.gx;
    cloud.gy = cand.gy;
    cloud.amp = amp;
    cloud.inv_2var_log2 = kNegHalfLog2E / var_eff;
    cloud.var_eff = var_eff;
    cloud.active = true;
    return cloud;
}

inline void splat_cloud_to_tile(
    const thread CrystalCloud& cloud,
    float var_eff,
    float box_x0,
    float box_y0,
    float sub_w,
    float sub_h,
    float inv_sub_w,
    float inv_sub_h,
    uint tile_gx,
    uint active_gx,
    uint active_gy,
    const threadgroup ushort* tg_jxy,
    threadgroup atomic_uint* tg_d
) {
    float r_cut = sqrt(8.0f * var_eff);
    float gx_rel = cloud.gx - box_x0;
    float gy_rel = cloud.gy - box_y0;
    int sx_lo = max(0, int(floor((gx_rel - r_cut) * inv_sub_w)));
    int sx_hi = min(int(active_gx) - 1, int(floor((gx_rel + r_cut) * inv_sub_w)));
    int sy_lo = max(0, int(floor((gy_rel - r_cut) * inv_sub_h)));
    int sy_hi = min(int(active_gy) - 1, int(floor((gy_rel + r_cut) * inv_sub_h)));

    float sub_w_step = sub_w * (1.0f / 256.0f);
    float sub_h_step = sub_h * (1.0f / 256.0f);
    for (int sy_i = sy_lo; sy_i <= sy_hi; ++sy_i) {
        uint row_base = uint(sy_i) * tile_gx;
        float y_cell = float(sy_i) * sub_h - gy_rel + 0.5f * sub_h_step;
        float x_cell = float(sx_lo) * sub_w - gx_rel + 0.5f * sub_w_step;
        for (int sx_i = sx_lo; sx_i <= sx_hi; ++sx_i) {
            uint s_idx = row_base + uint(sx_i);
            ushort packed = tg_jxy[s_idx];
            float dx = fma(float(packed & 0xFFu), sub_w_step, x_cell);
            float dy = fma(float(packed >> 8u), sub_h_step, y_cell);
            float arg = (dx * dx + dy * dy) * cloud.inv_2var_log2;
            if (arg >= kCutLog2) {
                uint fp_val = uint(cloud.amp * exp2(arg) * kFixedPointScale + 0.5f);
                atomic_fetch_add_explicit(&tg_d[s_idx], fp_val, memory_order_relaxed);
            }
            x_cell += sub_w;
        }
    }
}

inline float transmittance_to_od(float sum_T, uint n_samples) {
    return -kLog10Two * log2(max(sum_T / float(n_samples), 1e-6f));
}

template <uint BATCH_MAX>
inline float gather_channel_samples(
    uint ch,
    uint global_px,
    uint global_py,
    float4 j0,
    float eff_e,
    float sub_cdf0,
    float sub_cdf1,
    const thread DispatchParams& p,
    const thread ChannelLayer& cl,
    const threadgroup float* tg_pcdf,
    const threadgroup float* tg_ein_inv
) {
    uint cell_count_tag = 0x80000000u | (ch << 16u);
    float sum_T = 0.0f;

    for (uint s0 = 0u; s0 < p.n_samples; s0 += BATCH_MAX) {
        uint batch_n = (BATCH_MAX == 1u) ? 1u : min(BATCH_MAX, p.n_samples - s0);
        float sx[BATCH_MAX];
        float sy[BATCH_MAX];
        float d_acc[BATCH_MAX];
        float bx0 = 1e30f;
        float bx1 = -1e30f;
        float by0 = 1e30f;
        float by1 = -1e30f;

        for (uint b = 0u; b < batch_n; ++b) {
            uint s = s0 + b;
            float u_px;
            float v_px;
            if (p.grid_x > 0u) {
                float4 jitter = rand4(uint4(global_px, global_py, s, p.frame_seed ^ 0x9E3779B9u));
                u_px = (float(s % p.grid_x) + jitter.x) / float(p.grid_x);
                v_px = (float(s / p.grid_x) + jitter.y) / float(p.grid_y);
            } else {
                u_px = fract(float(s) * 0.754877666f + j0.x);
                v_px = fract(float(s) * 0.569840291f + j0.y);
            }
            sx[b] = p.x0_um + (float(global_px) + u_px) * p.px_size_um;
            sy[b] = p.y0_um + (float(global_py) + v_px) * p.px_size_um;
            d_acc[b] = 0.0f;
            if (BATCH_MAX == 1u) {
                bx0 = sx[0];
                bx1 = sx[0];
                by0 = sy[0];
                by1 = sy[0];
            } else {
                bx0 = min(bx0, sx[b]);
                bx1 = max(bx1, sx[b]);
                by0 = min(by0, sy[b]);
                by1 = max(by1, sy[b]);
            }
        }

        int cx_min = int(floor((bx0 - cl.r_max_ch) / p.cell_um));
        int cx_max = int(floor((bx1 + cl.r_max_ch) / p.cell_um));
        int cy_min = int(floor((by0 - cl.r_max_ch) / p.cell_um));
        int cy_max = int(floor((by1 + cl.r_max_ch) / p.cell_um));

        for (int cy_i = cy_min; cy_i <= cy_max; ++cy_i) {
            float cell_y0 = float(cy_i) * p.cell_um;
            uint cy_u = uint(cy_i + 1048576);
            for (int cx_i = cx_min; cx_i <= cx_max; ++cx_i) {
                float cell_x0 = float(cx_i) * p.cell_um;
                float cell_d2 = (BATCH_MAX == 1u)
                    ? box_dist2(bx0, by0, cell_x0, cell_x0 + p.cell_um, cell_y0, cell_y0 + p.cell_um)
                    : rect_rect_dist2(
                        cell_x0, cell_x0 + p.cell_um, cell_y0, cell_y0 + p.cell_um,
                        bx0, bx1, by0, by1
                    );
                if (cell_d2 > cl.r_max_ch2) {
                    continue;
                }

                uint cx_u = uint(cx_i + 1048576);
                uint n_cryst = sample_poisson_cdf(
                    ch,
                    uint4(cx_u, cy_u, cell_count_tag, p.frame_seed ^ 0x6A09E667u),
                    cl.k_offset,
                    tg_pcdf
                );

                for (uint k = 0u; k < n_cryst; ++k) {
                    CrystalCandidate cand = sample_crystal_candidate(
                        cx_u, cy_u, cell_x0, cell_y0, k, ch, p.frame_seed,
                        p.cell_um, sub_cdf0, sub_cdf1,
                        cl, cell_d2, bx0, bx1, by0, by1
                    );
                    if (!cand.hit) {
                        continue;
                    }
                    CrystalCloud cloud = evaluate_crystal_cloud(
                        cand, eff_e, p.dye_mult, p.var_sub, p.inv_y_step, p.photon_threshold,
                        cl, tg_ein_inv
                    );
                    if (!cloud.active) {
                        continue;
                    }
                    for (uint b = 0u; b < batch_n; ++b) {
                        float dx = sx[b] - cloud.gx;
                        float dy = sy[b] - cloud.gy;
                        float arg = (dx * dx + dy * dy) * cloud.inv_2var_log2;
                        if (arg >= kCutLog2) {
                            d_acc[b] += cloud.amp * exp2(arg);
                        }
                    }
                }
            }
        }

        for (uint b = 0u; b < batch_n; ++b) {
            sum_T += exp2(kNegLog2Ten * min(d_acc[b], 8.0f));
        }
    }

    return sum_T;
}
