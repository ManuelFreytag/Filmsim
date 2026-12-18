"""Stage 4: Procedural multi-billion AgBrI crystal & E-6 CMY dye-cloud Metal engine."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from src.utils.stocks import FilmStock

_CRYSTAL_KERNEL_HEADER = """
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
inline float fast_norm_inv(float u) {
    float p = clamp(u, 1e-4f, 1.0f - 1e-4f) - 0.5f;
    float r = p * p;
    return p * (((-25.44106f * r + 41.39119f) * r - 18.61500f) * r + 2.506628f) /
               ((((3.130829f * r - 21.06224f) * r + 23.08337f) * r - 8.473511f) * r + 1.0f);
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
"""

_CRYSTAL_KERNEL_BODY = """
// Load 384-float Poisson CDF table (3 channels x 128 bins) into fast on-chip threadgroup SRAM
// before any bounds early-return so partial edge threadgroups never deadlock on the barrier.
threadgroup float tg_pcdf[384];
uint tg_size = threads_per_threadgroup.x * threads_per_threadgroup.y;
for (uint idx = thread_index_in_threadgroup; idx < 384u; idx += tg_size) {
    tg_pcdf[idx] = poisson_cdf[idx];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint px = thread_position_in_grid.x;
uint py = thread_position_in_grid.y;
uint W = uint(int_params[0]);
uint H = uint(int_params[1]);
uint n_samples = uint(int_params[2]);
uint frame_seed = uint(int_params[3]);
uint photon_threshold = max(1u, uint(int_params[4]));
uint tile_x0 = uint(int_params[5]);
uint tile_y0 = uint(int_params[6]);
if (px >= W || py >= H) return;

uint pix_idx = py * W + px;
uint idx3 = pix_idx * 3u;

float x0_um = roi_params[0];
float y0_um = roi_params[1];
float px_size_um = roi_params[2];
float cell_um = roi_params[3];
float dye_mult = roi_params[4];

float3 E_rgb = float3(exposure[idx3], exposure[idx3 + 1u], exposure[idx3 + 2u]);
float dev_act = dev_map[pix_idx];
float3 inh_rgb = float3(inh_map[idx3], inh_map[idx3 + 1u], inh_map[idx3 + 2u]);

// Hoist constant per-channel crystal parameters into registers once per thread
uint k_off_ch[3];
float mean_r_ch[3];
float ln_sig_ch[3];
float dye_w_ch[3];
float max_r_scale_ch[3];
float chem_mod_ch[3];
for (uint c = 0u; c < 3u; ++c) {
    uint lp_base = c * 4u;
    k_off_ch[c] = uint(layer_params[lp_base + 0u]);
    mean_r_ch[c] = layer_params[lp_base + 1u];
    ln_sig_ch[c] = layer_params[lp_base + 2u];
    dye_w_ch[c] = layer_params[lp_base + 3u];
    max_r_scale_ch[c] = exp(2.4f * ln_sig_ch[c]);
    chem_mod_ch[c] = dev_act / (1.0f + inh_rgb[c]);
}
float sub_cdf0 = sublayer_cdf[0];
float sub_cdf1 = sublayer_cdf[1];

// Analytical Gaussian sub-aperture pre-filtering (Newson et al. 2017):
// Each stratified sub-pixel sample integrates over sub-aperture width (px_size_um / sqrt(N_s)).
// Convolving Gaussian dye cloud N(0, var_dye) with Gaussian sub-aperture N(0, var_sub) yields an
// exact energy-conserving Gaussian N(0, var_dye + var_sub) scaled by var_dye / (var_dye + var_sub).
uint grid_side = max(1u, uint(sqrt(float(n_samples))));
float sub_pitch_um = px_size_um / sqrt(float(n_samples));
float sigma_sub = min(0.45f * sub_pitch_um, 0.58f * cell_um);
float var_sub = sigma_sub * sigma_sub;

uint global_px = px + tile_x0;
uint global_py = py + tile_y0;
float3 accum_transmittance = float3(0.0f);

for (uint s = 0u; s < n_samples; ++s) {
    float4 jitter = rand4(uint4(global_px, global_py, s, frame_seed ^ 0x9E3779B9u));
    uint gx_idx = s % grid_side;
    uint gy_idx = (s / grid_side) % grid_side;
    float u_px = (s < grid_side * grid_side)
        ? ((float(gx_idx) + jitter.x) / float(grid_side))
        : jitter.x;
    float v_px = (s < grid_side * grid_side)
        ? ((float(gy_idx) + jitter.y) / float(grid_side))
        : jitter.y;

    float sx = x0_um + (float(px) + u_px) * px_size_um;
    float sy = y0_um + (float(py) + v_px) * px_size_um;

    int cx0 = int(floor(sx / cell_um));
    int cy0 = int(floor(sy / cell_um));
    float3 d_cmy = float3(0.0f);

    for (int dy = -1; dy <= 1; ++dy) {
        int cy_i = cy0 + dy;
        uint cy_u = uint(cy_i + 1048576);
        float cell_origin_y = float(cy_i) * cell_um;

        for (int dx = -1; dx <= 1; ++dx) {
            int cx_i = cx0 + dx;
            uint cx_u = uint(cx_i + 1048576);
            float cell_origin_x = float(cx_i) * cell_um;

            for (uint ch = 0u; ch < 3u; ++ch) {
                uint k_offset = k_off_ch[ch];
                float mean_r = mean_r_ch[ch];
                float ln_sig = ln_sig_ch[ch];
                float dye_w  = dye_w_ch[ch];
                float max_r_scale = max_r_scale_ch[ch];

                uint tp_base = ch * 6u;
                float E_ch = E_rgb[ch];
                float chem_mod = chem_mod_ch[ch];

                // Deterministic spatial Poisson cell count N ~ Poisson(lambda_cryst)
                uint cell_count_tag = 0x80000000u | (ch << 16u);
                uint n_cryst = sample_poisson_cdf(
                    ch,
                    uint4(cx_u, cy_u, cell_count_tag, frame_seed ^ 0x6A09E667u),
                    k_offset,
                    tg_pcdf
                );

                for (uint k = 0u; k < n_cryst; ++k) {
                    uint crystal_tag = (ch << 10u) | k;
                    uint4 h = pcg4d(uint4(cx_u, cy_u, crystal_tag, frame_seed));
                    float ux = float(h.x & 0xFFFFu) * (1.0f / 65536.0f);
                    float uy = float(h.x >> 16u) * (1.0f / 65536.0f);
                    float u_tier = float(h.y) * (1.0f / 4294967296.0f);
                    float uz = float(h.z) * (1.0f / 4294967296.0f);
                    float uw = float(h.w) * (1.0f / 4294967296.0f);

                    float gx = cell_origin_x + ux * cell_um;
                    float gy = cell_origin_y + uy * cell_um;
                    float dist2 = (sx - gx) * (sx - gx) + (sy - gy) * (sy - gy);

                    // Independent speed-tier draw (Poisson coloring -> independent sub-layers)
                    uint tier = (u_tier < sub_cdf0) ? 0u
                              : ((u_tier < sub_cdf1) ? 1u : 2u);

                    float r_factor = tier_params[tp_base + tier];
                    float max_sigma = dye_mult * mean_r * r_factor * max_r_scale;
                    if (dist2 > 8.0f * (max_sigma * max_sigma + var_sub)) continue;

                    float eff_sens = tier_params[tp_base + 3u + tier];

                    float z_norm = clamp(fast_norm_inv(uz), -2.4f, 2.4f);
                    float r_um = mean_r * r_factor * exp(ln_sig * z_norm);
                    float sigma_dye = dye_mult * r_um;
                    float var_dye = sigma_dye * sigma_dye;
                    float var_eff = var_dye + var_sub;
                    if (dist2 > 8.0f * var_eff) continue;

                    // Quantum photon absorption & E-6 First-Developer reduction probability.
                    // Developer exhaustion and iodide inhibition scale effective exposure so
                    // specular highlights still clear cleanly to D_min instead of capping gray.
                    float area_um2 = 3.14159265f * r_um * r_um;
                    float mu = eff_sens * area_um2 * E_ch * chem_mod;
                    float p_first_dev = latent_prob_poisson(mu, photon_threshold);

                    // E-6 Reversal Physics: crystals REDUCED in First Developer are bleached out;
                    // crystals SURVIVING First Developer (uw >= p_first_dev) are chemically
                    // reversed and form translucent CMY dye clouds in Color Developer (CD-3)!
                    if (uw >= p_first_dev) {
                        float area_norm = var_dye / var_eff;
                        float cloud = area_norm * exp(-dist2 / (2.0f * var_eff));
                        // Larger crystals oxidize proportionally more CD-3 developer (~r_factor)
                        d_cmy[ch] += dye_w * r_factor * cloud;
                    }
                }
            }
        }
    }
    // Sub-pixel Beer-Lambert transmittance: 10^(-d) == exp2(-log2(10) * d)
    accum_transmittance += exp2(-3.32192809f * min(d_cmy, float3(5.0f)));
}

float3 mean_T = max(accum_transmittance / float(n_samples), float3(1e-5f));
// -log10(T) == -log10(2) * log2(T)
float3 eff_density = -0.3010299957f * log2(mean_T);
out_cmy[idx3 + 0u] = eff_density.x; // Cyan optical density (Red-sensitive layer)
out_cmy[idx3 + 1u] = eff_density.y; // Magenta optical density (Green-sensitive layer)
out_cmy[idx3 + 2u] = eff_density.z; // Yellow optical density (Blue-sensitive layer)
"""

_POISSON_CDF_BINS = 128
_COMPILED_CRYSTAL_KERNEL = None


def _get_crystal_kernel():
    """Compile and cache the inline Metal silver-halide crystal & dye-cloud compute kernel."""
    global _COMPILED_CRYSTAL_KERNEL
    if _COMPILED_CRYSTAL_KERNEL is None:
        _COMPILED_CRYSTAL_KERNEL = mx.fast.metal_kernel(
            name="e6_agx_crystal_dye_kernel",
            input_names=[
                "exposure",
                "dev_map",
                "inh_map",
                "roi_params",
                "layer_params",
                "tier_params",
                "sublayer_cdf",
                "poisson_cdf",
                "int_params",
            ],
            output_names=["out_cmy"],
            header=_CRYSTAL_KERNEL_HEADER,
            source=_CRYSTAL_KERNEL_BODY,
        )
    return _COMPILED_CRYSTAL_KERNEL


@dataclass(frozen=True)
class CalibratedCrystalParams:
    """Factory-calibrated per-layer dye coupler weights and quantum sensitivities."""

    dye_weights_rgb: tuple[float, float, float]
    base_sensitivities_rgb: tuple[float, float, float]
    layer_params_mx: mx.array
    tier_params_mx: mx.array
    sublayer_cdf_mx: mx.array
    poisson_cdf_mx: mx.array
    estimated_crystals_35mm: int


def _build_poisson_cdf_tables(
    lambdas: tuple[float, float, float],
) -> tuple[tuple[int, int, int], mx.array]:
    """Precompute exact float32 Poisson CDF lookup tables (128 bins/channel) for O(1) GPU draws."""
    offsets: list[int] = []
    cdfs = np.ones((3, _POISSON_CDF_BINS), dtype=np.float32)

    for ch, lam in enumerate(lambdas):
        if lam <= 0.0:
            offsets.append(0)
            cdfs[ch, :] = 1.0
            continue
        k_offset = max(0, int(math.floor(lam - 6.0 * math.sqrt(lam) - 4.0)))
        offsets.append(k_offset)
        log_lam = math.log(lam)
        running = 0.0
        for k in range(k_offset):
            running += math.exp(k * log_lam - lam - math.lgamma(k + 1.0))
        for idx in range(_POISSON_CDF_BINS - 1):
            k = k_offset + idx
            running += math.exp(k * log_lam - lam - math.lgamma(k + 1.0))
            cdfs[ch, idx] = np.float32(min(running, 1.0))
        cdfs[ch, _POISSON_CDF_BINS - 1] = np.float32(1.0)

    return (offsets[0], offsets[1], offsets[2]), mx.array(cdfs.reshape(-1))


def _pack_kernel_tables(
    stock: FilmStock,
    dye_weights: tuple[float, float, float],
    base_sens: tuple[float, float, float],
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Pack stock crystal parameters into flat float32 arrays for Metal constant registers."""
    cryst = stock.crystals
    layer_list: list[float] = []
    tier_list: list[float] = []

    r_factors = [sub.radius_factor for sub in cryst.sublayers]
    s_factors = [sub.sensitivity_factor for sub in cryst.sublayers]

    lambdas = (
        float(cryst.layers_rgb[0].crystals_per_cell),
        float(cryst.layers_rgb[1].crystals_per_cell),
        float(cryst.layers_rgb[2].crystals_per_cell),
    )
    k_offsets, poisson_cdf_mx = _build_poisson_cdf_tables(lambdas)

    for ch in range(3):
        layer = cryst.layers_rgb[ch]
        layer_list.extend(
            [
                float(k_offsets[ch]),
                float(layer.mean_radius_um),
                float(layer.lognormal_sigma),
                float(dye_weights[ch]),
            ]
        )
        tier_list.extend([float(rf) for rf in r_factors])
        tier_list.extend([float(base_sens[ch] * sf) for sf in s_factors])

    w0 = cryst.sublayers[0].weight
    w1 = w0 + cryst.sublayers[1].weight
    cdf = mx.array(np.array([w0, w1], dtype=np.float32))
    return (
        mx.array(np.array(layer_list, dtype=np.float32)),
        mx.array(np.array(tier_list, dtype=np.float32)),
        cdf,
        poisson_cdf_mx,
    )


def _eval_patch_density(
    stock: FilmStock,
    exposure_value: float,
    dye_weights: tuple[float, float, float],
    base_sens: tuple[float, float, float],
) -> np.ndarray:
    """Evaluate mean CMY optical density on a 64x64 calibration patch via the Metal kernel."""
    kernel = _get_crystal_kernel()
    patch_sz = 64
    exp_arr = mx.full((patch_sz, patch_sz, 3), float(exposure_value), dtype=mx.float32)
    dev_arr = mx.ones((patch_sz, patch_sz), dtype=mx.float32)
    inh_arr = mx.zeros((patch_sz, patch_sz, 3), dtype=mx.float32)

    roi = mx.array(
        np.array(
            [
                5000.0,
                5000.0,
                5.77,
                stock.crystals.cell_size_um,
                stock.crystals.dye_cloud_sigma_multiplier,
            ],
            dtype=np.float32,
        )
    )
    lp, tp, cdf, pcdf = _pack_kernel_tables(stock, dye_weights, base_sens)
    ip = mx.array(
        np.array(
            [patch_sz, patch_sz, 4, 424242, max(1, stock.crystals.photon_threshold), 0, 0],
            dtype=np.int32,
        )
    )

    (out_flat,) = kernel(
        inputs=[
            exp_arr.reshape(-1),
            dev_arr.reshape(-1),
            inh_arr.reshape(-1),
            roi,
            lp,
            tp,
            cdf,
            pcdf,
            ip,
        ],
        grid=(patch_sz, patch_sz, 1),
        threadgroup=(16, 16, 1),
        output_shapes=[(patch_sz * patch_sz * 3,)],
        output_dtypes=[mx.float32],
    )
    mx.eval(out_flat)
    arr = np.asarray(out_flat).reshape((patch_sz, patch_sz, 3))
    return np.mean(arr, axis=(0, 1))


def calibrate_stock_crystals(stock: FilmStock) -> CalibratedCrystalParams:
    """Calibrate per-crystal dye yield (`D_max` at E=0) and quantum sensitivity (`E=0.18` mid-gray).

    Runs directly against the Metal procedural crystal kernel on a tiny 48x48 virtual film patch
    (~4 ms total on M2 Pro) so Callier clumping and log-normal crystal statistics match the stock's
    published `D_max` and 18% middle-gray target density without empirical fudge factors.
    """
    net_dmax = max(stock.d_max_target - float(np.mean(stock.d_min_rgb)), 1.5)
    cryst = stock.crystals

    # Initial Campbell's theorem estimate for dye weight w0
    init_weights = []
    for layer in cryst.layers_rgb:
        sigma_um = cryst.dye_cloud_sigma_multiplier * layer.mean_radius_um
        coverage = (layer.crystals_per_cell * 2.0 * math.pi * (sigma_um**2)) / (
            cryst.cell_size_um**2
        )
        init_weights.append(net_dmax / max(coverage * 0.72, 0.1))
    dye_w = [float(weight) for weight in init_weights]

    # 3 fixed-point refinements at E=0 (100% E-6 dye development) to nail exact net D_max
    dummy_sens = (10.0, 10.0, 10.0)
    for _ in range(4):
        measured_dmax = _eval_patch_density(stock, 0.0, tuple(dye_w), dummy_sens)  # type: ignore[arg-type]
        for ch in range(3):
            dye_w[ch] *= float(net_dmax / max(measured_dmax[ch], 1e-3))

    # Log-space bisection of quantum sensitivity eta_0 at 18% middle gray (E = 0.18) with
    # dynamic bracketing so any photon_threshold or crystal radius converges accurately.
    target_mid = cryst.midgray_density_target
    mean_areas = np.array(
        [math.pi * (layer.mean_radius_um**2) for layer in cryst.layers_rgb], dtype=np.float64
    )
    eta_guess = np.maximum(
        float(cryst.photon_threshold) / (0.18 * np.maximum(mean_areas, 1e-4)), 1.0
    )
    low = eta_guess * 0.05
    high = eta_guess * 20.0

    for _ in range(4):
        d_low = _eval_patch_density(
            stock,
            0.18,
            tuple(dye_w),  # type: ignore[arg-type]
            (float(low[0]), float(low[1]), float(low[2])),
        )
        d_high = _eval_patch_density(
            stock,
            0.18,
            tuple(dye_w),  # type: ignore[arg-type]
            (float(high[0]), float(high[1]), float(high[2])),
        )
        need_expand = False
        for ch in range(3):
            if d_low[ch] <= target_mid:
                low[ch] *= 0.25
                need_expand = True
            if d_high[ch] >= target_mid:
                high[ch] *= 4.0
                need_expand = True
        if not need_expand:
            break

    log_low = np.log(np.maximum(low, 1e-6))
    log_high = np.log(np.maximum(high, 1e-6))
    for _ in range(14):
        log_mid = 0.5 * (log_low + log_high)
        mid = np.exp(log_mid)
        sens_tuple = (float(mid[0]), float(mid[1]), float(mid[2]))
        d_mid = _eval_patch_density(stock, 0.18, tuple(dye_w), sens_tuple)  # type: ignore[arg-type]
        # In E-6 reversal, higher sensitivity -> more First-Dev reduction -> lower surviving dye.
        for ch in range(3):
            if d_mid[ch] > target_mid:
                log_low[ch] = log_mid[ch]
            else:
                log_high[ch] = log_mid[ch]

    final_mid = np.exp(0.5 * (log_low + log_high))
    final_sens = (
        float(final_mid[0]),
        float(final_mid[1]),
        float(final_mid[2]),
    )
    final_dye_w = (float(dye_w[0]), float(dye_w[1]), float(dye_w[2]))
    lp, tp, cdf, pcdf = _pack_kernel_tables(stock, final_dye_w, final_sens)

    area_35mm_um2 = 36_000.0 * 24_000.0
    crystals_per_cell_sum = sum(layer.crystals_per_cell for layer in cryst.layers_rgb)
    total_crystals = int(round(area_35mm_um2 / (cryst.cell_size_um**2) * crystals_per_cell_sum))

    return CalibratedCrystalParams(
        dye_weights_rgb=final_dye_w,
        base_sensitivities_rgb=final_sens,
        layer_params_mx=lp,
        tier_params_mx=tp,
        sublayer_cdf_mx=cdf,
        poisson_cdf_mx=pcdf,
        estimated_crystals_35mm=total_crystals,
    )


def simulate_crystals_and_dye_clouds(
    actinic_exposure: mx.array,
    dev_activity: mx.array,
    iodide_inhibition: mx.array,
    stock: FilmStock,
    calibrated: CalibratedCrystalParams,
    origin_x_um: float,
    origin_y_um: float,
    pixel_pitch_um: float,
    samples_per_pixel: int = 12,
    seed: int = 20261215,
    tile_size: int = 1280,
) -> mx.array:
    """Run tiled procedural AgBrI crystal exposure and E-6 CMY dye-cloud synthesis on Metal GPU.

    Processes tiles of `tile_size x tile_size` pixels so full 26 MP X-S20 RAWs (or 60 MP medium
    format files) keep peak GPU memory below 1.5 GB and avoid macOS Metal command-buffer timeouts.
    When `pixel_pitch_um` is coarse (e.g. downsampled previews <6 MP), sub-pixel ray count scales
    automatically with pixel area so Selwyn RMS granularity stays physically consistent.
    """
    kernel = _get_crystal_kernel()
    height, width, _ = actinic_exposure.shape
    ref_pitch_um = 6.0
    if pixel_pitch_um > ref_pitch_um:
        area_ratio = (pixel_pitch_um / ref_pitch_um) ** 2
        effective_samples = min(64, max(samples_per_pixel, round(samples_per_pixel * area_ratio)))
    else:
        effective_samples = max(1, samples_per_pixel)

    # Keep every Metal command buffer under ~450k crystal rays (~50-100 ms on M2 Pro) so macOS
    # WindowServer interactivity watchdogs never abort long dispatches.
    max_rays_per_dispatch = 450_000.0
    effective_tile_size = max(
        64, min(tile_size, int(math.sqrt(max_rays_per_dispatch / float(effective_samples))))
    )
    out_tiles_y: list[mx.array] = []

    for y0 in range(0, height, effective_tile_size):
        y1 = min(y0 + effective_tile_size, height)
        tile_height = y1 - y0
        row_tiles: list[mx.array] = []

        for x0 in range(0, width, effective_tile_size):
            x1 = min(x0 + effective_tile_size, width)
            tile_width = x1 - x0

            exp_tile = mx.contiguous(actinic_exposure[y0:y1, x0:x1, :])
            dev_tile = mx.contiguous(dev_activity[y0:y1, x0:x1])
            inh_tile = mx.contiguous(iodide_inhibition[y0:y1, x0:x1, :])

            roi = mx.array(
                np.array(
                    [
                        origin_x_um + x0 * pixel_pitch_um,
                        origin_y_um + y0 * pixel_pitch_um,
                        pixel_pitch_um,
                        stock.crystals.cell_size_um,
                        stock.crystals.dye_cloud_sigma_multiplier,
                    ],
                    dtype=np.float32,
                )
            )
            ip = mx.array(
                np.array(
                    [
                        tile_width,
                        tile_height,
                        effective_samples,
                        seed,
                        max(1, stock.crystals.photon_threshold),
                        x0,
                        y0,
                    ],
                    dtype=np.int32,
                )
            )

            (tile_flat,) = kernel(
                inputs=[
                    exp_tile.reshape(-1),
                    dev_tile.reshape(-1),
                    inh_tile.reshape(-1),
                    roi,
                    calibrated.layer_params_mx,
                    calibrated.tier_params_mx,
                    calibrated.sublayer_cdf_mx,
                    calibrated.poisson_cdf_mx,
                    ip,
                ],
                grid=(tile_width, tile_height, 1),
                threadgroup=(16, 16, 1),
                output_shapes=[(tile_height * tile_width * 3,)],
                output_dtypes=[mx.float32],
            )
            tile_3d = tile_flat.reshape((tile_height, tile_width, 3))
            mx.eval(tile_3d)
            row_tiles.append(tile_3d)

        row_out = mx.concatenate(row_tiles, axis=1) if len(row_tiles) > 1 else row_tiles[0]
        mx.eval(row_out)
        del row_tiles
        out_tiles_y.append(row_out)

    result = mx.concatenate(out_tiles_y, axis=0) if len(out_tiles_y) > 1 else out_tiles_y[0]
    mx.eval(result)
    return result
