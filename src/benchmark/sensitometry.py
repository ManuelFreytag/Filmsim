"""Virtual sensitometer (H&D curves), ISO 10508 RMS granularity, and Selwyn format scaling."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
from scipy.optimize import minimize
from scipy.signal import fftconvolve

from src.benchmark.specs import (
    DensityGranularityPoint,
    FormatSelwynResult,
    GranularityResult,
    HDChannelFitAudit,
    HDCharacteristicResult,
    HDDatasheetFitResult,
    HDRegionError,
)
from src.physics.chemistry import AgitationMode, solve_developer_chemistry
from src.physics.crystals import (
    CalibratedCrystalParams,
    predict_analytic_hd_cmy,
    simulate_crystals_and_dye_clouds,
)
from src.physics.readout import (
    ReadoutTables,
    build_spectral_densitometer,
    default_densitometry_for_process,
)
from src.physics.spectral import SpectralTables, apply_actinic_spectral_lut
from src.utils.stocks import FILM_FORMATS_MM, CharacteristicCurvesSpec, CrystalSublayer, FilmStock

# Reference 18% middle-gray linear scene exposure anchored to log10_h = 0.0 (0 EV)
MIDGRAY_EXPOSURE = 0.18
LOG10_2 = math.log10(2.0)


def solve_uniform_chemistry(
    actinic_rgb: np.ndarray,
    *,
    stock: FilmStock,
    base_sensitivities_rgb: tuple[float, float, float],
    pixel_pitch_um: float = 6.0,
    push_stops: float = 0.0,
    agitation: AgitationMode = "rotary",
) -> tuple[float, np.ndarray]:
    """Evaluate Stage 3 uniform-field chemistry through the real solver without diffusion."""
    patch = mx.array(np.asarray(actinic_rgb, dtype=np.float32).reshape(1, 1, 3))
    dev_map, inh_map = solve_developer_chemistry(
        patch,
        stock=stock,
        base_sensitivities_rgb=base_sensitivities_rgb,
        pixel_pitch_um=pixel_pitch_um,
        push_stops=push_stops,
        agitation=agitation,
        spatial_diffusion=False,
    )
    return float(dev_map[0, 0]), np.asarray(inh_map[0, 0], dtype=np.float32)


def develop_uniform_patch_strip(
    actinic_patches: np.ndarray,
    stock: FilmStock,
    calibrated: CalibratedCrystalParams,
    *,
    patch_px: int,
    samples_per_pixel: int,
    seed: int,
    origin_um: float,
    pixel_pitch_um: float = 5.76,
    push_stops: float = 0.0,
    agitation: AgitationMode = "rotary",
) -> mx.array:
    """Develop `(N, 3)` uniform actinic patches in one isolated Stage 3 dispatch into CMY."""
    patches_f32 = np.asarray(actinic_patches, dtype=np.float32)
    strip_w = patches_f32.shape[0] * patch_px
    exp_row = mx.array(patches_f32[None, :, :])
    dev_row, inh_row = solve_developer_chemistry(
        exp_row,
        stock=stock,
        base_sensitivities_rgb=calibrated.base_sensitivities_rgb,
        pixel_pitch_um=pixel_pitch_um,
        push_stops=push_stops,
        agitation=agitation,
        spatial_diffusion=False,
    )
    exp_strip = mx.broadcast_to(mx.repeat(exp_row, patch_px, axis=1), (patch_px, strip_w, 3))
    dev_strip = mx.broadcast_to(mx.repeat(dev_row, patch_px, axis=1), (patch_px, strip_w))
    inh_strip = mx.broadcast_to(mx.repeat(inh_row, patch_px, axis=1), (patch_px, strip_w, 3))

    return simulate_crystals_and_dye_clouds(
        actinic_exposure=exp_strip,
        dev_activity=dev_strip,
        iodide_inhibition=inh_strip,
        stock=stock,
        calibrated=calibrated,
        origin_x_um=origin_um,
        origin_y_um=origin_um,
        pixel_pitch_um=pixel_pitch_um,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
    )


def _log_h_at_density(
    log10_h: np.ndarray,
    density: np.ndarray,
    *,
    target_density: float,
) -> float:
    """Interpolate the `log10_h` where a decreasing E-6 reversal curve crosses `target_density`."""
    d_mono = np.minimum.accumulate(np.asarray(density, dtype=np.float64))
    if target_density >= d_mono[0]:
        return float(log10_h[0])
    if target_density <= d_mono[-1]:
        return float(log10_h[-1])
    return float(np.interp(target_density, d_mono[::-1], log10_h[::-1]))


def invert_hd_density_to_exposure(
    density_field: np.ndarray,
    *,
    log10_h_curve: np.ndarray,
    density_curve: np.ndarray,
) -> np.ndarray:
    """Invert an E-6 sensitometric H&D curve to map optical density back to effective exposure."""
    d_mono = np.minimum.accumulate(np.asarray(density_curve, dtype=np.float64))
    d_asc = d_mono[::-1]
    lh_asc = np.asarray(log10_h_curve, dtype=np.float64)[::-1]
    d_clamped = np.clip(np.asarray(density_field, dtype=np.float64), d_asc[0], d_asc[-1])
    log10_h_eff = np.interp(d_clamped, d_asc, lh_asc)
    return MIDGRAY_EXPOSURE * np.power(10.0, log10_h_eff)


def _region_error(*, pred: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> HDRegionError:
    """Compute RMS and peak absolute density error over a boolean region mask."""
    count = int(np.sum(mask))
    if count == 0:
        return HDRegionError(rms_od=0.0, max_abs_od=0.0, n_points=0)
    diff = pred[mask] - ref[mask]
    return HDRegionError(
        rms_od=float(np.sqrt(np.mean(diff * diff))),
        max_abs_od=float(np.max(np.abs(diff))),
        n_points=count,
    )


def _evaluate_hd_datasheet_fit(
    log10_h: np.ndarray,
    cmy_total: np.ndarray,
    char_curves: CharacteristicCurvesSpec,
) -> HDDatasheetFitResult:
    """Evaluate measured R/G/B H&D curves against digitized datasheet points across tone regions."""
    lh_rel = np.asarray(char_curves.log10_h, dtype=np.float64) - float(char_curves.midgray_log10_h)
    in_span = (lh_rel >= float(log10_h[0]) - 1e-9) & (lh_rel <= float(log10_h[-1]) + 1e-9)

    d_ref = np.column_stack([np.asarray(ch, dtype=np.float64) for ch in char_curves.density_rgb])
    d_meas = np.column_stack([np.interp(lh_rel, log10_h, cmy_total[:, ch]) for ch in range(3)])
    overall_mask = in_span[:, None] & (d_ref >= 0.30) & (d_ref <= 3.00)
    pooled = _region_error(pred=d_meas, ref=d_ref, mask=overall_mask)

    audits = tuple(
        HDChannelFitAudit(
            channel=ch_name,
            overall=_region_error(pred=d_meas[:, ch], ref=d_ref[:, ch], mask=overall_mask[:, ch]),
            toe=_region_error(
                pred=d_meas[:, ch],
                ref=d_ref[:, ch],
                mask=in_span & (d_ref[:, ch] >= 0.30) & (d_ref[:, ch] < 0.80),
            ),
            midscale=_region_error(
                pred=d_meas[:, ch],
                ref=d_ref[:, ch],
                mask=in_span & (d_ref[:, ch] >= 0.80) & (d_ref[:, ch] < 2.00),
            ),
            shoulder=_region_error(
                pred=d_meas[:, ch],
                ref=d_ref[:, ch],
                mask=in_span & (d_ref[:, ch] >= 2.00) & (d_ref[:, ch] <= 3.00),
            ),
            d_max_measured=float(np.max(cmy_total[:, ch])),
            d_max_datasheet=float(np.max(d_ref[:, ch])),
        )
        for ch, ch_name in ((0, "red"), (1, "green"), (2, "blue"))
    )

    return HDDatasheetFitResult(
        source=char_curves.source,
        midgray_log10_h=float(char_curves.midgray_log10_h),
        channels=(audits[0], audits[1], audits[2]),
        overall_rms_od=pooled.rms_od,
        overall_max_abs_od=pooled.max_abs_od,
        datasheet_log10_h=char_curves.log10_h,
        datasheet_density_rgb=char_curves.density_rgb,
    )


def measure_hd_curve(
    stock: FilmStock,
    tables: SpectralTables,
    lightbox_tables: ReadoutTables,
    calibrated: CalibratedCrystalParams,
    *,
    n_steps: int = 41,
    log10_h_min: float = -3.0,
    log10_h_max: float = 1.5,
    patch_px: int = 48,
    samples_per_pixel: int = 8,
    seed: int = 20261215,
    push_stops: float = 0.0,
    agitation: AgitationMode = "rotary",
) -> HDCharacteristicResult:
    """Expose a 41-step virtual sensitometer wedge and measure per-channel and visual H&D curves.

    Evaluates each step under uniform Stage 1 spectral upsampling and isolated Stage 3 chemistry
    (no inter-step edge bleed), batches all steps into one Metal crystal dispatch at 35mm pitch
    (`5.76 um/px`), and evaluates per-channel density through process-appropriate ISO 5-3 spectral
    densitometry (Status A for E-6/RA-4, Status M for C-41, or visual for B&W). Relative `log10_h`
    (0 = camera-metered 18% gray `E = 0.18`) maps to physical lux-seconds via
    `log10_H_phys = midgray_log10_h + log10_h` when `stock.characteristic_curves` is defined.
    """
    densitometer = build_spectral_densitometer(stock, lightbox_tables)
    cc = stock.characteristic_curves
    densitometry = (
        cc.densitometry if cc is not None else default_densitometry_for_process(stock.process)
    )
    log10_h = np.linspace(log10_h_min, log10_h_max, n_steps, dtype=np.float64)
    exposures = MIDGRAY_EXPOSURE * np.power(10.0, log10_h)
    ev_relative = log10_h / LOG10_2

    neutral_strip_in = np.repeat(exposures.astype(np.float32)[:, None], 3, axis=1)[None, :, :]
    actinic_steps = np.asarray(apply_actinic_spectral_lut(neutral_strip_in, tables))[0]

    cmy_mx = develop_uniform_patch_strip(
        actinic_steps,
        stock,
        calibrated,
        patch_px=patch_px,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
        origin_um=2000.0,
        pixel_pitch_um=5.76,
        push_stops=push_stops,
        agitation=agitation,
    )
    cmy_net_strip = np.array(cmy_mx, dtype=np.float32, copy=True)
    del cmy_mx
    mx.clear_cache()

    margin = max(2, patch_px // 8)
    cmy_total = np.empty((n_steps, 3), dtype=np.float64)
    vis_density = np.empty(n_steps, dtype=np.float64)

    for idx in range(n_steps):
        x0 = idx * patch_px + margin
        x1 = (idx + 1) * patch_px - margin
        patch_net = cmy_net_strip[margin : patch_px - margin, x0:x1, :]
        mean_t_vis = float(np.mean(densitometer.visual_transmittance(patch_net), dtype=np.float64))
        vis_density[idx] = -math.log10(max(mean_t_vis, 1e-8))
        if densitometry == "visual":
            cmy_total[idx] = vis_density[idx]
        else:
            mean_t_status = np.mean(
                densitometer.status_transmittance(patch_net, status=densitometry),
                axis=(0, 1),
                dtype=np.float64,
            )
            cmy_total[idx] = -np.log10(np.maximum(mean_t_status, 1e-8))

    d_c, d_m, d_y = cmy_total[:, 0], cmy_total[:, 1], cmy_total[:, 2]

    def _channel_gamma(curve: np.ndarray) -> float:
        lh_05 = _log_h_at_density(log10_h, curve, target_density=0.50)
        lh_20 = _log_h_at_density(log10_h, curve, target_density=2.00)
        return 1.50 / max(lh_05 - lh_20, 1e-6)

    gamma_vis = _channel_gamma(vis_density)
    gamma_cmy = (_channel_gamma(d_c), _channel_gamma(d_m), _channel_gamma(d_y))
    gamma_max = float(np.max(-np.diff(vis_density) / np.diff(log10_h)))

    lh_d03 = _log_h_at_density(log10_h, vis_density, target_density=0.30)
    lh_d25 = _log_h_at_density(log10_h, vis_density, target_density=2.50)
    latitude_stops = (lh_d03 - lh_d25) / LOG10_2

    mid_d_vis = float(np.interp(0.0, log10_h, vis_density))
    mid_d_cmy = (
        float(np.interp(0.0, log10_h, d_c)),
        float(np.interp(0.0, log10_h, d_m)),
        float(np.interp(0.0, log10_h, d_y)),
    )

    active_mask = (vis_density >= 0.30) & (vis_density <= 2.50)
    if np.any(active_mask):
        active_cmy = cmy_total[active_mask]
        max_mismatch = float(np.max(np.max(active_cmy, axis=1) - np.min(active_cmy, axis=1)))
    else:
        max_mismatch = 0.0

    lh_net_d1 = _log_h_at_density(
        log10_h, vis_density, target_density=densitometer.d_min_visual + 1.00
    )
    exposure_at_net_d1 = float(MIDGRAY_EXPOSURE * (10.0**lh_net_d1))

    datasheet_fit = (
        _evaluate_hd_datasheet_fit(log10_h, cmy_total, cc)
        if (cc is not None and push_stops == 0.0)
        else None
    )
    midgray_lh = float(cc.midgray_log10_h) if cc is not None else None

    return HDCharacteristicResult(
        log10_h=tuple(float(v) for v in log10_h),
        exposure_linear=tuple(float(v) for v in exposures),
        ev_relative=tuple(float(v) for v in ev_relative),
        density_c=tuple(float(v) for v in d_c),
        density_m=tuple(float(v) for v in d_m),
        density_y=tuple(float(v) for v in d_y),
        density_visual=tuple(float(v) for v in vis_density),
        d_min_visual=float(np.min(vis_density)),
        d_max_visual=float(np.max(vis_density)),
        d_min_cmy=(float(np.min(d_c)), float(np.min(d_m)), float(np.min(d_y))),
        d_max_cmy=(float(np.max(d_c)), float(np.max(d_m)), float(np.max(d_y))),
        midgray_density_visual=mid_d_vis,
        midgray_density_cmy=mid_d_cmy,
        gamma_midscale=float(gamma_vis),
        gamma_midscale_cmy=(float(gamma_cmy[0]), float(gamma_cmy[1]), float(gamma_cmy[2])),
        gamma_max=gamma_max,
        exposure_latitude_stops=float(latitude_stops),
        log10_h_at_d03=lh_d03,
        log10_h_at_d25=lh_d25,
        max_channel_mismatch_od=max_mismatch,
        exposure_at_net_d1=exposure_at_net_d1,
        densitometry_mode=densitometry,
        midgray_log10_h=midgray_lh,
        datasheet_fit=datasheet_fit,
    )


def circular_aperture_kernel(diameter_um: float, pixel_pitch_um: float) -> np.ndarray:
    """Build a normalized 2D circular disk micro-densitometer aperture kernel."""
    radius_px = 0.5 * diameter_um / pixel_pitch_um
    half = int(math.ceil(radius_px))
    coords = np.arange(-half, half + 1, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    disk = ((xx * xx + yy * yy) <= (radius_px * radius_px)).astype(np.float64)
    return disk / float(np.sum(disk))


def _measure_radial_nps_bands(
    d_vis_hires: np.ndarray, sample_pitch_um: float
) -> tuple[float, float, float, float]:
    """Compute windowed 2D Noise Power Spectrum (OD^2 * um^2) averaged in 3 frequency bands.

    Bands cover clumping/mottle (10-40 cy/mm), visible grain (40-100 cy/mm), and fine micro-grain
    (100-250 cy/mm), plus the coarse-to-fine power ratio (`low / high`).
    """
    h, w = d_vis_hires.shape
    delta = d_vis_hires.astype(np.float64) - float(np.mean(d_vis_hires, dtype=np.float64))
    window_2d = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    w_norm = float(np.sum(window_2d * window_2d))
    spec = np.fft.rfft2(delta * window_2d)
    nps_2d = ((sample_pitch_um * sample_pitch_um) / max(w_norm, 1e-12)) * (
        spec.real * spec.real + spec.imag * spec.imag
    )

    pitch_mm = sample_pitch_um * 1e-3
    fy_cymm = np.fft.fftfreq(h, d=pitch_mm)[:, None]
    fx_cymm = np.fft.rfftfreq(w, d=pitch_mm)[None, :]
    f_r = np.hypot(fy_cymm, fx_cymm)

    def _band_mean(f_lo: float, f_hi: float) -> float:
        mask = (f_r >= f_lo) & (f_r < f_hi)
        return float(np.mean(nps_2d[mask])) if np.any(mask) else 0.0

    nps_low = _band_mean(10.0, 40.0)
    nps_mid = _band_mean(40.0, 100.0)
    nps_high = _band_mean(100.0, 250.0)
    ratio = nps_low / max(nps_high, 1e-12)
    return nps_low, nps_mid, nps_high, ratio


def _tune_and_measure_aperture_patch(
    stock: FilmStock,
    densitometer,
    calibrated: CalibratedCrystalParams,
    disk: np.ndarray,
    *,
    target_net_d: float,
    initial_exposure: float,
    sample_pitch_um: float,
    patch_px: int,
    probe_origin_um: float,
    patch_origin_um: float,
    seed: int,
    push_stops: float,
    agitation: AgitationMode,
    tol: float,
    slope_div: float,
    max_step_log10: float | None = None,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Tune uniform exposure to `target_net_d`, render a high-res patch, and compute aperture RMS.

    Returns `(exposure, dev_val, inh_val, cmy_hires, t_vis_map, measured_net_d, rms_visual)`.
    """
    exp_val = max(float(initial_exposure), 1e-5)
    probe_px = 256
    for _ in range(4):
        actinic_vec = np.array([exp_val, exp_val, exp_val], dtype=np.float32)
        dev_val, inh_val = solve_uniform_chemistry(
            actinic_vec,
            stock=stock,
            base_sensitivities_rgb=calibrated.base_sensitivities_rgb,
            pixel_pitch_um=6.0,
            push_stops=push_stops,
            agitation=agitation,
        )
        probe_cmy = simulate_crystals_and_dye_clouds(
            actinic_exposure=mx.full((probe_px, probe_px, 3), exp_val, dtype=mx.float32),
            dev_activity=mx.full((probe_px, probe_px), dev_val, dtype=mx.float32),
            iodide_inhibition=mx.array(np.broadcast_to(inh_val, (probe_px, probe_px, 3)).copy()),
            stock=stock,
            calibrated=calibrated,
            origin_x_um=probe_origin_um,
            origin_y_um=probe_origin_um,
            pixel_pitch_um=sample_pitch_um,
            samples_per_pixel=1,
            seed=seed,
        )
        probe_t = float(
            np.mean(densitometer.visual_transmittance(np.asarray(probe_cmy)), dtype=np.float64)
        )
        err = (-math.log10(max(probe_t, 1e-8)) - densitometer.d_min_visual) - target_net_d
        if abs(err) < tol:
            break
        delta_log10 = err / slope_div
        if max_step_log10 is not None:
            delta_log10 = float(np.clip(delta_log10, -max_step_log10, max_step_log10))
        exp_val *= float(10.0**delta_log10)

    actinic_vec = np.array([exp_val, exp_val, exp_val], dtype=np.float32)
    dev_val, inh_val = solve_uniform_chemistry(
        actinic_vec,
        stock=stock,
        base_sensitivities_rgb=calibrated.base_sensitivities_rgb,
        pixel_pitch_um=6.0,
        push_stops=push_stops,
        agitation=agitation,
    )
    cmy_mx = simulate_crystals_and_dye_clouds(
        actinic_exposure=mx.full((patch_px, patch_px, 3), exp_val, dtype=mx.float32),
        dev_activity=mx.full((patch_px, patch_px), dev_val, dtype=mx.float32),
        iodide_inhibition=mx.array(np.broadcast_to(inh_val, (patch_px, patch_px, 3)).copy()),
        stock=stock,
        calibrated=calibrated,
        origin_x_um=patch_origin_um,
        origin_y_um=patch_origin_um,
        pixel_pitch_um=sample_pitch_um,
        samples_per_pixel=1,
        seed=seed,
    )
    cmy_hires = np.array(cmy_mx, dtype=np.float32, copy=True)
    del cmy_mx
    mx.clear_cache()

    t_vis_map = densitometer.visual_transmittance(cmy_hires)
    t_vis_ap = fftconvolve(t_vis_map.astype(np.float64), disk, mode="valid")
    d_vis_ap = -np.log10(np.maximum(t_vis_ap, 1e-8))
    measured_net_d = float(np.mean(d_vis_ap) - densitometer.d_min_visual)
    rms_visual = 1000.0 * float(np.std(d_vis_ap))
    return exp_val, dev_val, inh_val, cmy_hires, t_vis_map, measured_net_d, rms_visual


def _sample_aperture_rms_at_net_density(
    stock: FilmStock,
    densitometer,
    calibrated: CalibratedCrystalParams,
    disk: np.ndarray,
    *,
    label: str,
    target_net_d: float,
    initial_exposure: float,
    sample_pitch_um: float,
    patch_px: int,
    origin_um: float,
    seed: int,
    push_stops: float,
    agitation: AgitationMode,
) -> DensityGranularityPoint:
    """Tune exposure near `target_net_d` and measure 48 um circular-aperture RMS granularity."""
    exp_val, _, _, _, _, measured_net_d, rms_visual = _tune_and_measure_aperture_patch(
        stock,
        densitometer,
        calibrated,
        disk,
        target_net_d=target_net_d,
        initial_exposure=initial_exposure,
        sample_pitch_um=sample_pitch_um,
        patch_px=patch_px,
        probe_origin_um=origin_um,
        patch_origin_um=origin_um + 1000.0,
        seed=seed,
        push_stops=push_stops,
        agitation=agitation,
        tol=0.01,
        slope_div=1.4,
        max_step_log10=0.45,
    )
    return DensityGranularityPoint(
        label=label,
        target_net_density=float(target_net_d),
        measured_net_density_visual=measured_net_d,
        rms_visual=rms_visual,
        exposure_linear=float(exp_val),
    )


def measure_iso10508_granularity(
    stock: FilmStock,
    lightbox_tables: ReadoutTables,
    calibrated: CalibratedCrystalParams,
    *,
    exposure_at_net_d1: float,
    sample_pitch_um: float = 0.25,
    aperture_diameter_um: float = 48.0,
    patch_size_px: int = 1536,
    selwyn_patch_px: int = 256,
    selwyn_ref_long_px: int = 6000,
    selwyn_samples: int = 16,
    seed: int = 20261215,
    push_stops: float = 0.0,
    agitation: AgitationMode = "rotary",
    hd: HDCharacteristicResult | None = None,
) -> GranularityResult:
    """Measure ISO 10508 diffuse RMS granularity, radial NPS texture, and Selwyn scaling.

    Fine-tunes exposure at `sample_pitch_um` so sub-micron Callier clumping lands at net D = 1.00,
    computes radial 2D Noise Power Spectrum bands before aperture smoothing, convolves Beer-Lambert
    visual transmittance with a 48.0 um circular aperture via 2D FFT, optionally evaluates highlight
    (net D = 0.30) and shadow (net D = 2.00) RMS when `hd` is supplied, and reports Selwyn format
    scaling across `apsc`, `35mm`, and `645`.
    """
    densitometer = build_spectral_densitometer(stock, lightbox_tables)
    disk = circular_aperture_kernel(aperture_diameter_um, sample_pitch_um)

    exp_d1, dev_val, inh_val, cmy_hires, t_vis_map, measured_net_d, rms_visual = (
        _tune_and_measure_aperture_patch(
            stock,
            densitometer,
            calibrated,
            disk,
            target_net_d=1.00,
            initial_exposure=exposure_at_net_d1,
            sample_pitch_um=sample_pitch_um,
            patch_px=patch_size_px,
            probe_origin_um=4000.0,
            patch_origin_um=8000.0,
            seed=seed,
            push_stops=push_stops,
            agitation=agitation,
            tol=0.005,
            slope_div=1.6,
            max_step_log10=None,
        )
    )

    d_vis_hires = -np.log10(np.maximum(t_vis_map.astype(np.float64), 1e-8))
    nps_low, nps_mid, nps_high, nps_ratio = _measure_radial_nps_bands(d_vis_hires, sample_pitch_um)
    del d_vis_hires, t_vis_map

    rms_cmy_list: list[float] = []
    neg_ln10 = np.float32(-math.log(10.0))
    for ch in range(3):
        t_ch = np.exp(neg_ln10 * cmy_hires[:, :, ch]).astype(np.float64)
        t_ch_ap = fftconvolve(t_ch, disk, mode="valid")
        d_ch_ap = -np.log10(np.maximum(t_ch_ap, 1e-8))
        rms_cmy_list.append(1000.0 * float(np.std(d_ch_ap)))
    del cmy_hires

    multi_density_points: list[DensityGranularityPoint] = []
    if hd is not None:
        lh_arr = np.asarray(hd.log10_h, dtype=np.float64)
        vis_arr = np.asarray(hd.density_visual, dtype=np.float64)
        sub_patch_px = max(patch_size_px, disk.shape[0] + 64)

        lh_hi = _log_h_at_density(
            lh_arr, vis_arr, target_density=densitometer.d_min_visual + 0.30
        )
        hi_pt = _sample_aperture_rms_at_net_density(
            stock,
            densitometer,
            calibrated,
            disk,
            label="highlight",
            target_net_d=0.30,
            initial_exposure=MIDGRAY_EXPOSURE * (10.0**lh_hi),
            sample_pitch_um=sample_pitch_um,
            patch_px=sub_patch_px,
            origin_um=15000.0,
            seed=seed,
            push_stops=push_stops,
            agitation=agitation,
        )
        mid_pt = DensityGranularityPoint(
            label="midtone",
            target_net_density=1.00,
            measured_net_density_visual=measured_net_d,
            rms_visual=rms_visual,
            exposure_linear=exp_d1,
        )
        lh_sh = _log_h_at_density(
            lh_arr, vis_arr, target_density=densitometer.d_min_visual + 2.00
        )
        sh_pt = _sample_aperture_rms_at_net_density(
            stock,
            densitometer,
            calibrated,
            disk,
            label="shadow",
            target_net_d=2.00,
            initial_exposure=MIDGRAY_EXPOSURE * (10.0**lh_sh),
            sample_pitch_um=sample_pitch_um,
            patch_px=sub_patch_px,
            origin_um=18000.0,
            seed=seed,
            push_stops=push_stops,
            agitation=agitation,
        )
        multi_density_points = [hi_pt, mid_pt, sh_pt]

    selwyn_results: list[FormatSelwynResult] = []
    for fmt in ("apsc", "35mm", "645"):
        long_mm, _ = FILM_FORMATS_MM[fmt]
        pitch_um = (long_mm * 1000.0) / float(selwyn_ref_long_px)
        cmy_fmt_mx = simulate_crystals_and_dye_clouds(
            actinic_exposure=mx.full(
                (selwyn_patch_px, selwyn_patch_px, 3), exp_d1, dtype=mx.float32
            ),
            dev_activity=mx.full((selwyn_patch_px, selwyn_patch_px), dev_val, dtype=mx.float32),
            iodide_inhibition=mx.array(
                np.broadcast_to(inh_val, (selwyn_patch_px, selwyn_patch_px, 3)).copy()
            ),
            stock=stock,
            calibrated=calibrated,
            origin_x_um=12000.0,
            origin_y_um=12000.0,
            pixel_pitch_um=pitch_um,
            samples_per_pixel=selwyn_samples,
            seed=seed,
        )
        cmy_fmt = np.array(cmy_fmt_mx, dtype=np.float32, copy=True)
        del cmy_fmt_mx
        mx.clear_cache()

        d_vis_fmt = densitometer.visual_density(cmy_fmt)
        sigma_d = float(np.std(d_vis_fmt))
        selwyn_results.append(
            FormatSelwynResult(
                film_format=fmt,
                film_long_mm=long_mm,
                pixel_pitch_um=pitch_um,
                mean_net_density_visual=float(np.mean(d_vis_fmt) - densitometer.d_min_visual),
                sigma_density_visual=sigma_d,
                rms_per_pixel=1000.0 * sigma_d,
                selwyn_g_od_um=sigma_d * pitch_um * math.sqrt(2.0),
            )
        )

    by_fmt = {item.film_format: item.sigma_density_visual for item in selwyn_results}
    sigma_35 = max(by_fmt["35mm"], 1e-9)

    return GranularityResult(
        aperture_diameter_um=aperture_diameter_um,
        sample_pitch_um=sample_pitch_um,
        patch_size_px=patch_size_px,
        exposure_at_net_d1=exp_d1,
        measured_net_density_visual=measured_net_d,
        rms_visual=rms_visual,
        rms_cmy=(rms_cmy_list[0], rms_cmy_list[1], rms_cmy_list[2]),
        datasheet_rms_target=stock.rms_granularity,
        selwyn_formats=tuple(selwyn_results),
        selwyn_ratio_apsc_to_35mm=by_fmt["apsc"] / sigma_35,
        selwyn_ratio_645_to_35mm=by_fmt["645"] / sigma_35,
        nps_low_10_40=nps_low,
        nps_mid_40_100=nps_mid,
        nps_high_100_250=nps_high,
        nps_coarse_to_fine_ratio=nps_ratio,
        multi_density_rms=tuple(multi_density_points),
    )


@dataclass(frozen=True)
class CrystalSublayerFitResult:
    """Result of fitting crystal speed sub-layers to digitized manufacturer H&D curves."""

    sublayers: tuple[CrystalSublayer, ...]
    d_max_target: float
    midgray_log10_h: float
    rms_od_rgb: tuple[float, float, float]
    max_abs_od_rgb: tuple[float, float, float]


def fit_stock_sublayers_to_datasheet(
    stock: FilmStock,
    readout_tables: ReadoutTables,
    *,
    maxiter: int = 800,
) -> CrystalSublayerFitResult:
    """Fit crystal speed sub-layer parameters to `stock.characteristic_curves` via Nelder-Mead.

    Optimizes sub-layer weights, relative speed sensitivities, physical `midgray_log10_h`, and
    `net_dmax` against ISO 5-3 spectral densitometry over the active dynamic range while keeping
    `midgray_density_target` and `radius_factor` anchored to preserve ISO 10508 granularity.
    """
    char_curves = stock.characteristic_curves
    if char_curves is None:
        raise ValueError(f"Stock '{stock.key}' has no digitized characteristic_curves to fit")
    if len(stock.crystals.sublayers) != 3:
        n_subs = len(stock.crystals.sublayers)
        raise ValueError(f"fit_stock_sublayers_to_datasheet expects 3 sublayers, got {n_subs}")

    densitometer = build_spectral_densitometer(stock, readout_tables)
    lh_ds = np.asarray(char_curves.log10_h, dtype=np.float64)
    d_ds = np.column_stack([np.asarray(ch, dtype=np.float64) for ch in char_curves.density_rgb])
    dmax_ref = np.max(d_ds, axis=0)
    dmin_ref = np.min(d_ds, axis=0)
    if stock.is_negative:
        active_mask = (d_ds >= dmin_ref[None, :] + 0.10) & (d_ds <= dmax_ref[None, :] - 0.10)
    else:
        active_mask = (d_ds >= 0.30) & (d_ds <= 3.00)
    mean_dmin = stock.mean_d_min
    dmax_floor = 0.6 if stock.is_negative else 1.8

    slow0, med0, fast0 = stock.crystals.sublayers
    x0 = np.array(
        [
            slow0.weight,
            fast0.weight,
            math.log(max(slow0.sensitivity_factor, 0.05)),
            math.log(max(fast0.sensitivity_factor, 1.10)),
            char_curves.midgray_log10_h,
            stock.net_dmax,
        ],
        dtype=np.float64,
    )

    def _unpack(
        params: np.ndarray,
    ) -> tuple[tuple[CrystalSublayer, ...], float, float] | None:
        w_slow, w_fast = float(params[0]), float(params[1])
        w_med = 1.0 - w_slow - w_fast
        sf_slow, sf_fast = math.exp(float(params[2])), math.exp(float(params[3]))
        midgray_lh, cand_net_dmax = float(params[4]), float(params[5])
        if not (
            w_slow >= 0.05
            and w_fast >= 0.05
            and w_med >= 0.05
            and 0.02 <= sf_slow <= 0.90
            and 1.10 <= sf_fast <= 25.0
            and (lh_ds[0] + 0.1) <= midgray_lh <= (lh_ds[-1] - 0.1)
            and dmax_floor <= cand_net_dmax <= 4.5
        ):
            return None
        cand_subs = (
            CrystalSublayer(
                name=slow0.name,
                weight=w_slow,
                radius_factor=slow0.radius_factor,
                sensitivity_factor=sf_slow,
            ),
            CrystalSublayer(
                name=med0.name, weight=w_med, radius_factor=1.0, sensitivity_factor=1.0
            ),
            CrystalSublayer(
                name=fast0.name,
                weight=w_fast,
                radius_factor=fast0.radius_factor,
                sensitivity_factor=sf_fast,
            ),
        )
        return cand_subs, midgray_lh, cand_net_dmax

    def _predict_status_density(
        subs: tuple[CrystalSublayer, ...], midgray_lh: float, cand_net_dmax: float
    ) -> np.ndarray:
        exposures = 0.18 * np.power(10.0, lh_ds - midgray_lh)
        cmy_net = predict_analytic_hd_cmy(
            exposures,
            stock=stock,
            sublayers_rgb=(subs, subs, subs),
            net_dmax_rgb=(cand_net_dmax, cand_net_dmax, cand_net_dmax),
        )
        return densitometer.status_density(cmy_net, status=char_curves.densitometry)

    def _objective(params: np.ndarray) -> float:
        unpacked = _unpack(params)
        if unpacked is None:
            return 1e6
        cand_subs, midgray_lh, cand_net_dmax = unpacked
        d_pred = _predict_status_density(cand_subs, midgray_lh, cand_net_dmax)
        curve_mse = float(np.mean((d_pred[active_mask] - d_ds[active_mask]) ** 2))
        dmax_pred = densitometer.status_density(
            np.full((1, 3), cand_net_dmax, dtype=np.float64), status=char_curves.densitometry
        )[0]
        dmax_mse = float(np.mean((dmax_pred - dmax_ref) ** 2))
        return curve_mse + 0.1 * dmax_mse

    res = minimize(
        _objective,
        x0,
        method="Nelder-Mead",
        options={"maxiter": int(maxiter), "xatol": 1e-4, "fatol": 1e-6},
    )
    unpacked = _unpack(res.x) or _unpack(x0)
    assert unpacked is not None
    best_subs, best_midgray_lh, best_net_dmax = unpacked
    d_pred = _predict_status_density(best_subs, best_midgray_lh, best_net_dmax)

    ch_diffs = [d_pred[active_mask[:, ch], ch] - d_ds[active_mask[:, ch], ch] for ch in range(3)]
    rms_rgb = tuple(float(np.sqrt(np.mean(d * d))) if d.size else 0.0 for d in ch_diffs)
    max_rgb = tuple(float(np.max(np.abs(d))) if d.size else 0.0 for d in ch_diffs)

    return CrystalSublayerFitResult(
        sublayers=best_subs,
        d_max_target=float(best_net_dmax + mean_dmin),
        midgray_log10_h=float(best_midgray_lh),
        rms_od_rgb=(rms_rgb[0], rms_rgb[1], rms_rgb[2]),
        max_abs_od_rgb=(max_rgb[0], max_rgb[1], max_rgb[2]),
    )
