"""ISO 12233 slanted-edge MTF (1-120 cy/mm) and emulsion optics energy conservation checks."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
from scipy.signal.windows import tukey

from src.benchmark.sensitometry import invert_hd_density_to_exposure
from src.benchmark.specs import HDCharacteristicResult, SlantedEdgeMTFResult
from src.physics.chemistry import AgitationMode, solve_e6_first_developer_chemistry
from src.physics.crystals import CalibratedCrystalParams, simulate_crystals_and_dye_clouds
from src.physics.lightbox import LightboxTables, build_spectral_densitometer
from src.physics.optics import apply_emulsion_optics
from src.physics.spectral import SpectralTables, apply_actinic_spectral_lut
from src.utils.stocks import FilmStock


def _compute_slanted_edge_mtf_1d(
    eff_exposure: np.ndarray,
    pixel_pitch_um: float,
    expected_slope: float,
    freqs_cymm: np.ndarray,
    oversample: int = 4,
    half_span_um: float = 180.0,
) -> np.ndarray:
    """Compute ISO 12233 4x-oversampled slanted-edge MTF from an effective-exposure image."""
    height, width = eff_exposure.shape
    margin_y = max(16, height // 10)
    roi = np.asarray(eff_exposure[margin_y : height - margin_y, :], dtype=np.float64)
    rh, rw = roi.shape

    c_mid = rw // 2
    search_half = min(rw // 3, int(round(0.5 * rh * abs(expected_slope) + 32)))
    xs_sub = np.arange(c_mid - search_half, c_mid + search_half - 1, dtype=np.float64) + 0.5
    ys_rows = np.arange(rh, dtype=np.float64)
    centroids = np.empty(rh, dtype=np.float64)

    for row_idx in range(rh):
        strip = roi[row_idx, c_mid - search_half : c_mid + search_half]
        deriv = np.maximum(np.diff(strip), 0.0)
        weight_sum = float(np.sum(deriv))
        if weight_sum > 1e-9:
            centroids[row_idx] = float(np.sum(xs_sub * deriv) / weight_sum)
        else:
            centroids[row_idx] = c_mid + expected_slope * (row_idx - 0.5 * rh)

    slope_fit, intercept_fit = np.polyfit(ys_rows, centroids, 1)
    if abs(slope_fit - expected_slope) > 0.05:
        slope_fit = expected_slope
        intercept_fit = float(np.median(centroids - expected_slope * ys_rows))

    cos_theta = 1.0 / math.sqrt(1.0 + slope_fit * slope_fit)
    yy_grid, xx_grid = np.meshgrid(ys_rows, np.arange(rw, dtype=np.float64), indexing="ij")
    dist_um = (xx_grid - (intercept_fit + slope_fit * yy_grid)) * cos_theta * pixel_pitch_um

    bin_um = pixel_pitch_um / float(oversample)
    n_bins = int(round((2.0 * half_span_um) / bin_um))
    bin_idx = np.floor((dist_um + half_span_um) / bin_um).astype(np.int32)
    valid = (bin_idx >= 0) & (bin_idx < n_bins)

    sums = np.bincount(bin_idx[valid], weights=roi[valid], minlength=n_bins)
    counts = np.bincount(bin_idx[valid], minlength=n_bins)
    populated = counts > 0
    esf = np.empty(n_bins, dtype=np.float64)
    esf[populated] = sums[populated] / counts[populated]
    if not np.all(populated):
        idx_all = np.arange(n_bins, dtype=np.float64)
        esf[~populated] = np.interp(idx_all[~populated], idx_all[populated], esf[populated])

    lsf_win = np.diff(esf) * tukey(esf.size - 1, alpha=0.35)
    n_fft = 4096
    spectrum = np.abs(np.fft.rfft(lsf_win, n=n_fft))
    mtf_raw = spectrum / max(float(spectrum[0]), 1e-12)

    fft_freqs_cymm = np.fft.rfftfreq(n_fft, d=bin_um * 1e-3)
    fd_corr = np.sinc(fft_freqs_cymm * (bin_um * 1e-3))
    mtf_corr = mtf_raw / np.maximum(np.abs(fd_corr), 1e-6)
    return np.interp(freqs_cymm, fft_freqs_cymm, mtf_corr)


def _find_mtf_threshold_freq(
    freqs_cymm: np.ndarray, mtf_vals: np.ndarray, threshold: float = 0.50
) -> float:
    """Locate the high-frequency crossing where MTF drops below `threshold` after its peak."""
    peak_idx = int(np.argmax(mtf_vals))
    tail_f = freqs_cymm[peak_idx:]
    tail_m = mtf_vals[peak_idx:]
    below = np.where(tail_m <= threshold)[0]
    if below.size == 0:
        return float(freqs_cymm[-1])
    i1 = int(below[0])
    if i1 == 0:
        return float(tail_f[0])
    i0 = i1 - 1
    m0, m1 = float(tail_m[i0]), float(tail_m[i1])
    f0, f1 = float(tail_f[i0]), float(tail_f[i1])
    if abs(m0 - m1) < 1e-9:
        return f1
    return f0 + (threshold - m0) * (f1 - f0) / (m1 - m0)


def _analytical_optics_mtf(stock: FilmStock, freqs_cymm: np.ndarray) -> np.ndarray:
    """Evaluate photopically weighted pure-optics OTF (Mie turbidity + halation, no chemistry)."""
    f_um = freqs_cymm * 1e-3
    f2_um = f_um * f_um
    optics_vis = np.zeros_like(freqs_cymm)
    for ch, luma_w in enumerate((0.2126, 0.7152, 0.0722)):
        sigma_um = stock.optics.mtf_sigma_um[ch]
        r_hal_um = stock.optics.halation_radius_um[ch]
        alpha = stock.optics.halation_strength[ch]
        mtf_mie = np.exp(-2.0 * (math.pi**2) * (sigma_um**2) * f2_um)
        mtf_hal = np.power(1.0 + 4.0 * (math.pi**2) * (r_hal_um**2) * f2_um, -1.5)
        optics_vis += luma_w * ((1.0 - alpha) * mtf_mie + alpha * mtf_hal)
    return optics_vis


def measure_slanted_edge_mtf(
    stock: FilmStock,
    tables: SpectralTables,
    lightbox_tables: LightboxTables,
    calibrated: CalibratedCrystalParams,
    hd: HDCharacteristicResult,
    pixel_pitch_um: float = 3.0,
    width_px: int = 512,
    height_px: int = 448,
    edge_angle_deg: float = 5.0,
    samples_per_pixel: int = 12,
    crystal_realizations: int = 4,
    seed: int = 20261215,
    push_stops: float = 0.0,
    agitation: AgitationMode = "rotary",
) -> SlantedEdgeMTFResult:
    """Measure ISO 12233 slanted-edge MTF (1-120 cy/mm) and optics energy conservation.

    Exposes a 4:1 contrast slanted edge (`0.09` vs `0.36`, +/-1 EV around midgray) through
    Stages 1 -> 2 -> 3 -> 4, inverts optical density through the measured H&D curve back to
    effective exposure, and averages `crystal_realizations` in transmittance (slit integration).
    """
    densitometer = build_spectral_densitometer(stock, lightbox_tables)

    uniform_probe = mx.full((64, 64, 3), 0.42, dtype=mx.float32)
    uniform_out = apply_emulsion_optics(uniform_probe, stock.optics, pixel_pitch_um=pixel_pitch_um)
    mx.eval(uniform_out)
    energy_err = float(np.max(np.abs(np.asarray(uniform_out) - 0.42)))
    del uniform_probe, uniform_out

    slope = math.tan(math.radians(edge_angle_deg))
    yy, xx = np.meshgrid(
        np.arange(height_px, dtype=np.float32),
        np.arange(width_px, dtype=np.float32),
        indexing="ij",
    )
    edge_x = 0.5 * width_px + slope * (yy - 0.5 * height_px)
    edge_scale = float(2.0 ** (-push_stops))
    edge_rgb = np.repeat(
        np.where(xx >= edge_x, 0.36 * edge_scale, 0.09 * edge_scale).astype(np.float32)[:, :, None],
        3,
        2,
    )

    actinic_0 = apply_actinic_spectral_lut(edge_rgb, tables)
    actinic_opt = apply_emulsion_optics(actinic_0, stock.optics, pixel_pitch_um=pixel_pitch_um)
    dev_act, iodide_inh = solve_e6_first_developer_chemistry(
        actinic_opt,
        stock=stock,
        base_sensitivities_rgb=calibrated.base_sensitivities_rgb,
        pixel_pitch_um=pixel_pitch_um,
        push_stops=push_stops,
        agitation=agitation,
    )
    mx.eval(actinic_opt, dev_act, iodide_inh)
    del actinic_0

    t_vis_accum = np.zeros((height_px, width_px), dtype=np.float64)
    t_cmy_accum = np.zeros((height_px, width_px, 3), dtype=np.float64)
    neg_ln10 = -math.log(10.0)
    n_real = max(1, int(crystal_realizations))

    for r_idx in range(n_real):
        cmy_mx = simulate_crystals_and_dye_clouds(
            actinic_exposure=actinic_opt,
            dev_activity=dev_act,
            iodide_inhibition=iodide_inh,
            stock=stock,
            calibrated=calibrated,
            origin_x_um=3000.0 + r_idx * 4000.0,
            origin_y_um=3000.0,
            pixel_pitch_um=pixel_pitch_um,
            samples_per_pixel=samples_per_pixel,
            seed=seed + r_idx * 7919,
        )
        cmy_np = np.array(cmy_mx, dtype=np.float32, copy=True)
        del cmy_mx
        mx.clear_cache()

        t_vis_accum += densitometer.visual_transmittance(cmy_np).astype(np.float64)
        t_cmy_accum += np.exp(neg_ln10 * cmy_np.astype(np.float64))

    del actinic_opt, dev_act, iodide_inh
    mx.clear_cache()

    d_vis_img = -np.log10(np.maximum(t_vis_accum / float(n_real), 1e-8))
    d_min_vec = np.array(stock.d_min_rgb, dtype=np.float64)[None, None, :]
    d_cmy_img = -np.log10(np.maximum(t_cmy_accum / float(n_real), 1e-8)) + d_min_vec

    freqs_cymm = np.arange(1.0, 121.0, 1.0, dtype=np.float64)
    lh_arr = np.asarray(hd.log10_h, dtype=np.float64)

    eff_vis = invert_hd_density_to_exposure(d_vis_img, lh_arr, np.asarray(hd.density_visual))
    eff_r = invert_hd_density_to_exposure(d_cmy_img[:, :, 0], lh_arr, np.asarray(hd.density_c))
    eff_g = invert_hd_density_to_exposure(d_cmy_img[:, :, 1], lh_arr, np.asarray(hd.density_m))
    eff_b = invert_hd_density_to_exposure(d_cmy_img[:, :, 2], lh_arr, np.asarray(hd.density_y))

    mtf_vis = _compute_slanted_edge_mtf_1d(eff_vis, pixel_pitch_um, slope, freqs_cymm)
    mtf_r = _compute_slanted_edge_mtf_1d(eff_r, pixel_pitch_um, slope, freqs_cymm)
    mtf_g = _compute_slanted_edge_mtf_1d(eff_g, pixel_pitch_um, slope, freqs_cymm)
    mtf_b = _compute_slanted_edge_mtf_1d(eff_b, pixel_pitch_um, slope, freqs_cymm)

    band_mask = (freqs_cymm >= 5.0) & (freqs_cymm <= 15.0)
    band_freqs = freqs_cymm[band_mask]
    band_mtf = mtf_vis[band_mask]
    peak_local = int(np.argmax(band_mtf))

    optics_mtf_vis = _analytical_optics_mtf(stock, freqs_cymm)
    mackie_boost = float(np.max(band_mtf - optics_mtf_vis[band_mask]))

    return SlantedEdgeMTFResult(
        pixel_pitch_um=pixel_pitch_um,
        edge_angle_deg=edge_angle_deg,
        frequencies_cymm=tuple(float(v) for v in freqs_cymm),
        mtf_visual=tuple(float(v) for v in mtf_vis),
        mtf_red=tuple(float(v) for v in mtf_r),
        mtf_green=tuple(float(v) for v in mtf_g),
        mtf_blue=tuple(float(v) for v in mtf_b),
        mackie_peak_5_15_cymm=float(band_mtf[peak_local]),
        mackie_peak_freq_cymm=float(band_freqs[peak_local]),
        mackie_boost_over_optics_5_15=mackie_boost,
        mtf_at_10_cymm=float(np.interp(10.0, freqs_cymm, mtf_vis)),
        mtf_at_30_cymm=float(np.interp(30.0, freqs_cymm, mtf_vis)),
        mtf_at_50_cymm=float(np.interp(50.0, freqs_cymm, mtf_vis)),
        mtf_50_freq_cymm=_find_mtf_threshold_freq(freqs_cymm, mtf_vis, 0.50),
        mtf_50_freq_rgb_cymm=(
            _find_mtf_threshold_freq(freqs_cymm, mtf_r, 0.50),
            _find_mtf_threshold_freq(freqs_cymm, mtf_g, 0.50),
            _find_mtf_threshold_freq(freqs_cymm, mtf_b, 0.50),
        ),
        optics_energy_conservation_err=energy_err,
    )
