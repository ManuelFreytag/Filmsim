"""ISO 12233 slanted-edge MTF (1-120 cy/mm) and emulsion optics energy conservation checks."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
from scipy.signal.windows import tukey

from src.benchmark.sensitometry import invert_hd_density_to_exposure
from src.benchmark.specs import (
    HalationProfileResult,
    HDCharacteristicResult,
    SlantedEdgeMTFResult,
    SpatialChemistryBoundaryResult,
)
from src.physics.chemistry import AgitationMode, solve_developer_chemistry
from src.physics.crystals import CalibratedCrystalParams, simulate_crystals_and_dye_clouds
from src.physics.optics import apply_emulsion_optics
from src.physics.readout import ReadoutTables, build_spectral_densitometer
from src.physics.spectral import SpectralTables, apply_actinic_spectral_lut
from src.utils.stocks import FilmStock


def _compute_slanted_edge_mtf_1d(
    eff_exposure: np.ndarray,
    *,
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
    roi_height, roi_width = roi.shape

    c_mid = roi_width // 2
    edge_half = max(12, int(round(36.0 / max(pixel_pitch_um, 1.0))))
    ys_rows = np.arange(roi_height, dtype=np.float64)
    centroids = np.empty(roi_height, dtype=np.float64)

    for row_idx in range(roi_height):
        row_expected_x = c_mid + expected_slope * (row_idx - 0.5 * roi_height)
        x_lo = max(0, int(math.floor(row_expected_x)) - edge_half)
        x_hi = min(roi_width, int(math.ceil(row_expected_x)) + edge_half + 1)
        strip = roi[row_idx, x_lo:x_hi]
        deriv = np.maximum(np.diff(strip), 0.0)
        weight_sum = float(np.sum(deriv))
        if weight_sum > 1e-9:
            xs_sub = np.arange(x_lo, x_hi - 1, dtype=np.float64) + 0.5
            centroids[row_idx] = float(np.sum(xs_sub * deriv) / weight_sum)
        else:
            centroids[row_idx] = row_expected_x

    slope_fit, intercept_fit = np.polyfit(ys_rows, centroids, 1)
    if abs(slope_fit - expected_slope) > 0.005:
        slope_fit = expected_slope
        intercept_fit = float(np.median(centroids - expected_slope * ys_rows))

    cos_theta = 1.0 / math.sqrt(1.0 + slope_fit * slope_fit)
    yy_grid, xx_grid = np.meshgrid(ys_rows, np.arange(roi_width, dtype=np.float64), indexing="ij")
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


def _first_crossing_below(xs: np.ndarray, ys: np.ndarray, threshold: float) -> float:
    """Linearly interpolate the first x where `ys` drops to or below `threshold`."""
    below = np.where(ys <= threshold)[0]
    if below.size == 0:
        return float(xs[-1])
    i1 = int(below[0])
    if i1 == 0:
        return float(xs[0])
    i0 = i1 - 1
    y0, y1 = float(ys[i0]), float(ys[i1])
    x0, x1 = float(xs[i0]), float(xs[i1])
    if abs(y0 - y1) < 1e-12:
        return x1
    return x0 + (threshold - y0) * (x1 - x0) / (y1 - y0)


def _find_mtf_threshold_freq(
    freqs_cymm: np.ndarray, mtf_vals: np.ndarray, threshold: float = 0.50
) -> float:
    """Locate the high-frequency crossing where MTF drops below `threshold` after its peak."""
    peak_idx = int(np.argmax(mtf_vals))
    return _first_crossing_below(freqs_cymm[peak_idx:], mtf_vals[peak_idx:], threshold)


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
    lightbox_tables: ReadoutTables,
    calibrated: CalibratedCrystalParams,
    *,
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

    uniform_probe = mx.full((64, 64, tables.n_channels), 0.42, dtype=mx.float32)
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
    dev_act, iodide_inh = solve_developer_chemistry(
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
    n_real = max(1, int(crystal_realizations))
    actinic_cryst = actinic_opt[:, :, :3] if actinic_opt.shape[-1] > 3 else actinic_opt

    for r_idx in range(n_real):
        cmy_mx = simulate_crystals_and_dye_clouds(
            actinic_exposure=actinic_cryst,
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
        t_cmy_accum += densitometer.status_transmittance(
            cmy_np, status=hd.densitometry_mode
        ).astype(np.float64)

    del actinic_opt, actinic_cryst, dev_act, iodide_inh
    mx.clear_cache()

    d_vis_img = -np.log10(np.maximum(t_vis_accum / float(n_real), 1e-8))
    d_cmy_img = -np.log10(np.maximum(t_cmy_accum / float(n_real), 1e-8))

    freqs_cymm = np.arange(1.0, 121.0, 1.0, dtype=np.float64)
    lh_arr = np.asarray(hd.log10_h, dtype=np.float64)
    is_neg = stock.is_negative

    eff_vis = invert_hd_density_to_exposure(
        d_vis_img,
        log10_h_curve=lh_arr,
        density_curve=np.asarray(hd.density_visual),
        is_negative=is_neg,
    )
    eff_r = invert_hd_density_to_exposure(
        d_cmy_img[:, :, 0],
        log10_h_curve=lh_arr,
        density_curve=np.asarray(hd.density_c),
        is_negative=is_neg,
    )
    eff_g = invert_hd_density_to_exposure(
        d_cmy_img[:, :, 1],
        log10_h_curve=lh_arr,
        density_curve=np.asarray(hd.density_m),
        is_negative=is_neg,
    )
    eff_b = invert_hd_density_to_exposure(
        d_cmy_img[:, :, 2],
        log10_h_curve=lh_arr,
        density_curve=np.asarray(hd.density_y),
        is_negative=is_neg,
    )

    mtf_vis = _compute_slanted_edge_mtf_1d(
        eff_vis, pixel_pitch_um=pixel_pitch_um, expected_slope=slope, freqs_cymm=freqs_cymm
    )
    mtf_r = _compute_slanted_edge_mtf_1d(
        eff_r, pixel_pitch_um=pixel_pitch_um, expected_slope=slope, freqs_cymm=freqs_cymm
    )
    mtf_g = _compute_slanted_edge_mtf_1d(
        eff_g, pixel_pitch_um=pixel_pitch_um, expected_slope=slope, freqs_cymm=freqs_cymm
    )
    mtf_b = _compute_slanted_edge_mtf_1d(
        eff_b, pixel_pitch_um=pixel_pitch_um, expected_slope=slope, freqs_cymm=freqs_cymm
    )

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


def measure_halation_profile(
    stock: FilmStock,
    tables: SpectralTables,
    lightbox_tables: ReadoutTables,
    calibrated: CalibratedCrystalParams,
    *,
    size_px: int = 384,
    pixel_pitch_um: float = 5.0,
    point_radius_um: float = 40.0,
    peak_exposure: float = 12.0,
    background_exposure: float = 0.015,
    samples_per_pixel: int = 8,
    seed: int = 20261215,
    push_stops: float = 0.0,
    agitation: AgitationMode = "rotary",
) -> HalationProfileResult:
    """Measure radial HDR specular halation glow and highlight-shoulder roll-off on dark ground.

    Reports both noise-free Stage 2 optical scatter excess (R/G/B radial profile past the disc
    rim and red half-decay distance past the 30 um inner rim) and developed Stage 4 slide density
    lift in the `30-100 um` rim-referenced halo ring.
    """
    densitometer = build_spectral_densitometer(stock, lightbox_tables)
    cy = 0.5 * (size_px - 1)
    cx = 0.5 * (size_px - 1)
    yy, xx = np.meshgrid(
        np.arange(size_px, dtype=np.float64),
        np.arange(size_px, dtype=np.float64),
        indexing="ij",
    )
    r_um = np.hypot(xx - cx, yy - cy) * pixel_pitch_um

    scene = np.full((size_px, size_px, 3), background_exposure, dtype=np.float32)
    scene[r_um <= point_radius_um] = float(peak_exposure)

    bg_opt_ref = np.asarray(
        apply_actinic_spectral_lut(
            np.full((1, 1, 3), background_exposure, dtype=np.float32), tables
        ),
        dtype=np.float64,
    )[0, 0]

    actinic_0 = apply_actinic_spectral_lut(scene, tables)
    actinic_opt = apply_emulsion_optics(actinic_0, stock.optics, pixel_pitch_um=pixel_pitch_um)
    dev_act, iodide_inh = solve_developer_chemistry(
        actinic_opt,
        stock=stock,
        base_sensitivities_rgb=calibrated.base_sensitivities_rgb,
        pixel_pitch_um=pixel_pitch_um,
        push_stops=push_stops,
        agitation=agitation,
    )
    actinic_cryst = actinic_opt[:, :, :3] if actinic_opt.shape[-1] > 3 else actinic_opt
    cmy_mx = simulate_crystals_and_dye_clouds(
        actinic_exposure=actinic_cryst,
        dev_activity=dev_act,
        iodide_inhibition=iodide_inh,
        stock=stock,
        calibrated=calibrated,
        origin_x_um=22000.0,
        origin_y_um=22000.0,
        pixel_pitch_um=pixel_pitch_um,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
    )
    mx.eval(actinic_opt, cmy_mx)
    opt_np = np.array(actinic_opt[:, :, :3], dtype=np.float64, copy=True)
    cmy_np = np.array(cmy_mx, dtype=np.float32, copy=True)
    del actinic_0, actinic_opt, actinic_cryst, dev_act, iodide_inh, cmy_mx
    mx.clear_cache()

    far_mask = r_um >= 750.0
    core_mask = r_um <= min(20.0, 0.5 * point_radius_um)
    r_from_rim_um = r_um - point_radius_um
    ring_mask = (r_from_rim_um >= 30.0) & (r_from_rim_um <= 100.0)

    excess_opt = opt_np - bg_opt_ref[None, None, :3]
    ring_excess = np.mean(excess_opt[ring_mask], axis=0)
    r_to_b = float(ring_excess[0] / max(float(ring_excess[2]), 1e-9))

    bin_edges = np.arange(0.0, 301.0, 15.0, dtype=np.float64)
    bin_centers: list[float] = []
    profile_rgb: list[tuple[float, float, float]] = []
    for i in range(bin_edges.size - 1):
        b_mask = (r_from_rim_um >= bin_edges[i]) & (r_from_rim_um < bin_edges[i + 1])
        if np.any(b_mask):
            vals = np.mean(excess_opt[b_mask], axis=0)
            bin_centers.append(float(0.5 * (bin_edges[i] + bin_edges[i + 1])))
            profile_rgb.append((float(vals[0]), float(vals[1]), float(vals[2])))

    # Red optical half-decay distance past the 30 um inner rim
    tail_r = np.array([r for r in bin_centers if r >= 30.0], dtype=np.float64)
    tail_red = np.array(
        [p[0] for r, p in zip(bin_centers, profile_rgb, strict=True) if r >= 30.0],
        dtype=np.float64,
    )
    half_reach_um = 0.0
    if tail_r.size >= 2 and tail_red[0] > 1e-9:
        half_reach_um = _first_crossing_below(tail_r, tail_red, 0.5 * float(tail_red[0])) - float(
            tail_r[0]
        )

    d_vis = densitometer.visual_density(cmy_np)
    cmy_f64 = cmy_np.astype(np.float64)
    core_d = float(np.mean(d_vis[core_mask]))
    bg_d = float(np.mean(d_vis[far_mask]))
    polarity_sign = 1.0 if stock.is_negative else -1.0
    halo_lift_vis = polarity_sign * (float(np.mean(d_vis[ring_mask])) - bg_d)
    halo_lift_cmy = polarity_sign * (
        np.mean(cmy_f64[ring_mask], axis=0) - np.mean(cmy_f64[far_mask], axis=0)
    )

    return HalationProfileResult(
        pixel_pitch_um=pixel_pitch_um,
        point_radius_um=point_radius_um,
        peak_exposure=peak_exposure,
        background_exposure=background_exposure,
        core_density_visual=core_d,
        bg_density_visual=bg_d,
        optical_halo_excess_rgb_30_100=(
            float(ring_excess[0]),
            float(ring_excess[1]),
            float(ring_excess[2]),
        ),
        optical_halo_r_to_b_ratio=r_to_b,
        optical_halo_half_reach_um=half_reach_um,
        halo_density_lift_visual_30_100=float(halo_lift_vis),
        halo_density_lift_cmy_30_100=(
            float(halo_lift_cmy[0]),
            float(halo_lift_cmy[1]),
            float(halo_lift_cmy[2]),
        ),
        radii_um=tuple(bin_centers),
        optical_excess_rgb_profile=tuple(profile_rgb),
    )


def measure_spatial_chemistry_boundary(
    stock: FilmStock,
    tables: SpectralTables,
    lightbox_tables: ReadoutTables,
    calibrated: CalibratedCrystalParams,
    *,
    width_px: int = 512,
    height_px: int = 128,
    pixel_pitch_um: float = 4.0,
    samples_per_pixel: int = 8,
    seed: int = 20261215,
    push_stops: float = 0.0,
    agitation: AgitationMode = "rotary",
) -> SpatialChemistryBoundaryResult:
    """Measure pure Stage 3 2D Mackie-line and inter-image boundary shifts across adjacent fields.

    Skips Stage 2 optical scatter intentionally so edge-vs-interior density and CMY shifts reflect
    only lateral First-Developer exhaustion and cross-layer iodide diffusion.
    """
    densitometer = build_spectral_densitometer(stock, lightbox_tables)
    mid_x = width_px // 2
    xs = np.arange(width_px, dtype=np.float64)
    seam_x = float(mid_x) - 0.5
    dist_left_um = (seam_x - xs) * pixel_pitch_um
    dist_right_um = (xs - seam_x) * pixel_pitch_um

    # Start at 6.0 um (pixel edges >= 4.0 um from seam) to stay outside Stage 4 dye-cloud spread
    # (~3 um) and isolate pure Stage 3 lateral developer exhaustion and iodide diffusion.
    left_edge = (dist_left_um >= 6.0) & (dist_left_um <= 30.0)
    left_int = (dist_left_um >= 280.0) & (dist_left_um <= 600.0)
    right_edge = (dist_right_um >= 6.0) & (dist_right_um <= 30.0)
    right_int = (dist_right_um >= 280.0) & (dist_right_um <= 600.0)

    exp_scale = float(2.0 ** (-push_stops))

    def _run_pair(
        left_rgb: tuple[float, float, float],
        right_rgb: tuple[float, float, float],
        origin_um: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        scene = np.empty((height_px, width_px, 3), dtype=np.float32)
        scene[:, :mid_x, :] = np.array(left_rgb, dtype=np.float32) * exp_scale
        scene[:, mid_x:, :] = np.array(right_rgb, dtype=np.float32) * exp_scale

        actinic = apply_actinic_spectral_lut(scene, tables)
        dev_act, iodide_inh = solve_developer_chemistry(
            actinic,
            stock=stock,
            base_sensitivities_rgb=calibrated.base_sensitivities_rgb,
            pixel_pitch_um=pixel_pitch_um,
            push_stops=push_stops,
            agitation=agitation,
        )
        actinic_cryst = actinic[:, :, :3] if actinic.shape[-1] > 3 else actinic
        cmy_mx = simulate_crystals_and_dye_clouds(
            actinic_exposure=actinic_cryst,
            dev_activity=dev_act,
            iodide_inhibition=iodide_inh,
            stock=stock,
            calibrated=calibrated,
            origin_x_um=origin_um,
            origin_y_um=origin_um,
            pixel_pitch_um=pixel_pitch_um,
            samples_per_pixel=samples_per_pixel,
            seed=seed,
        )
        mx.eval(dev_act, cmy_mx)
        dev_np = np.array(dev_act, dtype=np.float64, copy=True)
        cmy_np = np.array(cmy_mx, dtype=np.float32, copy=True)
        del actinic, actinic_cryst, dev_act, iodide_inh, cmy_mx
        mx.clear_cache()
        d_vis = densitometer.visual_density(cmy_np)
        return dev_np, d_vis, cmy_np.astype(np.float64)

    lum_dev, lum_d_vis, _ = _run_pair((0.04, 0.04, 0.04), (0.72, 0.72, 0.72), origin_um=26000.0)
    dark_int_d = float(np.mean(lum_d_vis[:, left_int]))
    dark_edge_d = float(np.mean(lum_d_vis[:, left_edge]))
    bright_int_d = float(np.mean(lum_d_vis[:, right_int]))
    bright_edge_d = float(np.mean(lum_d_vis[:, right_edge]))
    dev_edge_delta = float(
        abs(np.mean(lum_dev[:, left_edge]) - np.mean(lum_dev[:, left_int]))
        + abs(np.mean(lum_dev[:, right_edge]) - np.mean(lum_dev[:, right_int]))
    )

    _, _, rg_cmy = _run_pair((0.75, 0.04, 0.04), (0.04, 0.75, 0.04), origin_um=30000.0)
    red_shift = np.mean(rg_cmy[:, left_edge, :], axis=(0, 1)) - np.mean(
        rg_cmy[:, left_int, :], axis=(0, 1)
    )
    green_shift = np.mean(rg_cmy[:, right_edge, :], axis=(0, 1)) - np.mean(
        rg_cmy[:, right_int, :], axis=(0, 1)
    )
    chroma_max_shift = float(max(np.max(np.abs(red_shift)), np.max(np.abs(green_shift))))

    polarity_sign = -1.0 if stock.is_negative else 1.0
    return SpatialChemistryBoundaryResult(
        pixel_pitch_um=pixel_pitch_um,
        dark_interior_d_visual=dark_int_d,
        dark_edge_d_visual=dark_edge_d,
        bright_interior_d_visual=bright_int_d,
        bright_edge_d_visual=bright_edge_d,
        dark_edge_density_shift_od=dark_edge_d - dark_int_d,
        bright_edge_density_shift_od=bright_edge_d - bright_int_d,
        border_contrast_boost_od=polarity_sign
        * ((dark_edge_d - bright_edge_d) - (dark_int_d - bright_int_d)),
        dev_activity_edge_delta=dev_edge_delta,
        chroma_max_edge_shift_od=chroma_max_shift,
        red_side_cmy_edge_shift_od=(
            float(red_shift[0]),
            float(red_shift[1]),
            float(red_shift[2]),
        ),
        green_side_cmy_edge_shift_od=(
            float(green_shift[0]),
            float(green_shift[1]),
            float(green_shift[2]),
        ),
    )
