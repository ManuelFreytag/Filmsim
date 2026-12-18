"""Virtual sensitometer (H&D curves), ISO 10508 RMS granularity, and Selwyn format scaling."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
from scipy.signal import fftconvolve

from src.benchmark.specs import (
    FormatSelwynResult,
    GranularityResult,
    HDCharacteristicResult,
)
from src.physics.chemistry import AgitationMode, solve_e6_first_developer_chemistry
from src.physics.crystals import CalibratedCrystalParams, simulate_crystals_and_dye_clouds
from src.physics.lightbox import LightboxTables, build_spectral_densitometer
from src.physics.spectral import SpectralTables, apply_actinic_spectral_lut
from src.utils.stocks import FILM_FORMATS_MM, FilmStock

# Reference 18% middle-gray linear scene exposure anchored to log10_h = 0.0 (0 EV)
MIDGRAY_EXPOSURE = 0.18
LOG10_2 = math.log10(2.0)


def solve_uniform_chemistry(
    actinic_rgb: np.ndarray,
    stock: FilmStock,
    base_sensitivities_rgb: tuple[float, float, float],
    pixel_pitch_um: float = 6.0,
    push_stops: float = 0.0,
    agitation: AgitationMode = "rotary",
) -> tuple[float, np.ndarray]:
    """Evaluate Stage 3 uniform-field chemistry through the real PDE solver on an 8x8 patch."""
    patch = mx.array(np.broadcast_to(np.asarray(actinic_rgb, dtype=np.float32), (8, 8, 3)).copy())
    dev_map, inh_map = solve_e6_first_developer_chemistry(
        patch,
        stock=stock,
        base_sensitivities_rgb=base_sensitivities_rgb,
        pixel_pitch_um=pixel_pitch_um,
        push_stops=push_stops,
        agitation=agitation,
    )
    mx.eval(dev_map, inh_map)
    dev_val = float(np.mean(np.asarray(dev_map)))
    inh_val = np.mean(np.asarray(inh_map), axis=(0, 1)).astype(np.float32)
    return dev_val, inh_val


def _log_h_at_density(log10_h: np.ndarray, density: np.ndarray, target_density: float) -> float:
    """Interpolate the `log10_h` where a decreasing E-6 reversal curve crosses `target_density`."""
    d_mono = np.minimum.accumulate(np.asarray(density, dtype=np.float64))
    if target_density >= d_mono[0]:
        return float(log10_h[0])
    if target_density <= d_mono[-1]:
        return float(log10_h[-1])
    return float(np.interp(target_density, d_mono[::-1], log10_h[::-1]))


def invert_hd_density_to_exposure(
    density_field: np.ndarray,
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


def measure_hd_curve(
    stock: FilmStock,
    tables: SpectralTables,
    lightbox_tables: LightboxTables,
    calibrated: CalibratedCrystalParams,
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
    (no inter-step edge bleed), then batches all steps into one Metal crystal dispatch at 35mm
    pitch (`5.76 um/px`).
    """
    densitometer = build_spectral_densitometer(stock, lightbox_tables)
    log10_h = np.linspace(log10_h_min, log10_h_max, n_steps, dtype=np.float64)
    exposures = MIDGRAY_EXPOSURE * np.power(10.0, log10_h)
    ev_relative = log10_h / LOG10_2

    neutral_strip_in = np.repeat(exposures.astype(np.float32)[:, None], 3, axis=1)[None, :, :]
    actinic_steps = np.asarray(apply_actinic_spectral_lut(neutral_strip_in, tables))[0]

    exp_strip = np.empty((patch_px, n_steps * patch_px, 3), dtype=np.float32)
    dev_strip = np.empty((patch_px, n_steps * patch_px), dtype=np.float32)
    inh_strip = np.empty((patch_px, n_steps * patch_px, 3), dtype=np.float32)

    for idx in range(n_steps):
        dev_val, inh_val = solve_uniform_chemistry(
            actinic_steps[idx],
            stock,
            calibrated.base_sensitivities_rgb,
            pixel_pitch_um=5.76,
            push_stops=push_stops,
            agitation=agitation,
        )
        x0, x1 = idx * patch_px, (idx + 1) * patch_px
        exp_strip[:, x0:x1, :] = actinic_steps[idx]
        dev_strip[:, x0:x1] = dev_val
        inh_strip[:, x0:x1, :] = inh_val

    cmy_mx = simulate_crystals_and_dye_clouds(
        actinic_exposure=mx.array(exp_strip),
        dev_activity=mx.array(dev_strip),
        iodide_inhibition=mx.array(inh_strip),
        stock=stock,
        calibrated=calibrated,
        origin_x_um=2000.0,
        origin_y_um=2000.0,
        pixel_pitch_um=5.76,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
    )
    cmy_net_strip = np.array(cmy_mx, dtype=np.float32, copy=True)
    del cmy_mx
    mx.clear_cache()

    margin = max(2, patch_px // 8)
    d_min_rgb = np.array(stock.d_min_rgb, dtype=np.float64)
    cmy_total = np.empty((n_steps, 3), dtype=np.float64)
    vis_density = np.empty(n_steps, dtype=np.float64)

    for idx in range(n_steps):
        x0 = idx * patch_px + margin
        x1 = (idx + 1) * patch_px - margin
        patch_net = cmy_net_strip[margin : patch_px - margin, x0:x1, :]
        cmy_total[idx] = np.mean(patch_net, axis=(0, 1), dtype=np.float64) + d_min_rgb
        mean_t_vis = float(np.mean(densitometer.visual_transmittance(patch_net), dtype=np.float64))
        vis_density[idx] = -math.log10(max(mean_t_vis, 1e-8))

    d_c, d_m, d_y = cmy_total[:, 0], cmy_total[:, 1], cmy_total[:, 2]

    def _channel_gamma(curve: np.ndarray) -> float:
        lh_05 = _log_h_at_density(log10_h, curve, 0.50)
        lh_20 = _log_h_at_density(log10_h, curve, 2.00)
        return 1.50 / max(lh_05 - lh_20, 1e-6)

    gamma_vis = _channel_gamma(vis_density)
    gamma_cmy = (_channel_gamma(d_c), _channel_gamma(d_m), _channel_gamma(d_y))
    gamma_max = float(np.max(-np.diff(vis_density) / np.diff(log10_h)))

    lh_d03 = _log_h_at_density(log10_h, vis_density, 0.30)
    lh_d25 = _log_h_at_density(log10_h, vis_density, 2.50)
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

    lh_net_d1 = _log_h_at_density(log10_h, vis_density, densitometer.d_min_visual + 1.00)
    exposure_at_net_d1 = float(MIDGRAY_EXPOSURE * (10.0**lh_net_d1))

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
    )


def circular_aperture_kernel(diameter_um: float, pixel_pitch_um: float) -> np.ndarray:
    """Build a normalized 2D circular disk micro-densitometer aperture kernel."""
    radius_px = 0.5 * diameter_um / pixel_pitch_um
    half = int(math.ceil(radius_px))
    coords = np.arange(-half, half + 1, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    disk = ((xx * xx + yy * yy) <= (radius_px * radius_px)).astype(np.float64)
    return disk / float(np.sum(disk))


def measure_iso10508_granularity(
    stock: FilmStock,
    lightbox_tables: LightboxTables,
    calibrated: CalibratedCrystalParams,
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
) -> GranularityResult:
    """Measure ISO 10508 diffuse RMS granularity (48.0 um circular aperture) and Selwyn scaling.

    Fine-tunes exposure at `sample_pitch_um` so sub-micron Callier clumping lands at net D = 1.00,
    convolves Beer-Lambert visual transmittance with a circular aperture via 2D FFT, and reports
    `RMS = 1000 * sigma_D` alongside Selwyn format scaling across `apsc`, `35mm`, and `645`.
    """
    densitometer = build_spectral_densitometer(stock, lightbox_tables)

    exp_d1 = float(exposure_at_net_d1)
    probe_px = 256
    for _ in range(4):
        actinic_vec = np.array([exp_d1, exp_d1, exp_d1], dtype=np.float32)
        dev_val, inh_val = solve_uniform_chemistry(
            actinic_vec,
            stock,
            calibrated.base_sensitivities_rgb,
            pixel_pitch_um=6.0,
            push_stops=push_stops,
            agitation=agitation,
        )
        probe_cmy = simulate_crystals_and_dye_clouds(
            actinic_exposure=mx.full((probe_px, probe_px, 3), exp_d1, dtype=mx.float32),
            dev_activity=mx.full((probe_px, probe_px), dev_val, dtype=mx.float32),
            iodide_inhibition=mx.array(np.broadcast_to(inh_val, (probe_px, probe_px, 3)).copy()),
            stock=stock,
            calibrated=calibrated,
            origin_x_um=4000.0,
            origin_y_um=4000.0,
            pixel_pitch_um=sample_pitch_um,
            samples_per_pixel=1,
            seed=seed,
        )
        probe_t = float(
            np.mean(densitometer.visual_transmittance(np.asarray(probe_cmy)), dtype=np.float64)
        )
        err = (-math.log10(max(probe_t, 1e-8)) - densitometer.d_min_visual) - 1.00
        if abs(err) < 0.005:
            break
        exp_d1 *= float(10.0 ** (err / 1.6))

    actinic_vec = np.array([exp_d1, exp_d1, exp_d1], dtype=np.float32)
    dev_val, inh_val = solve_uniform_chemistry(
        actinic_vec,
        stock,
        calibrated.base_sensitivities_rgb,
        pixel_pitch_um=6.0,
        push_stops=push_stops,
        agitation=agitation,
    )

    cmy_hires_mx = simulate_crystals_and_dye_clouds(
        actinic_exposure=mx.full((patch_size_px, patch_size_px, 3), exp_d1, dtype=mx.float32),
        dev_activity=mx.full((patch_size_px, patch_size_px), dev_val, dtype=mx.float32),
        iodide_inhibition=mx.array(
            np.broadcast_to(inh_val, (patch_size_px, patch_size_px, 3)).copy()
        ),
        stock=stock,
        calibrated=calibrated,
        origin_x_um=8000.0,
        origin_y_um=8000.0,
        pixel_pitch_um=sample_pitch_um,
        samples_per_pixel=1,
        seed=seed,
    )
    cmy_hires = np.array(cmy_hires_mx, dtype=np.float32, copy=True)
    del cmy_hires_mx
    mx.clear_cache()

    disk = circular_aperture_kernel(aperture_diameter_um, sample_pitch_um)
    t_vis_map = densitometer.visual_transmittance(cmy_hires)
    t_vis_ap = fftconvolve(t_vis_map.astype(np.float64), disk, mode="valid")
    d_vis_ap = -np.log10(np.maximum(t_vis_ap, 1e-8))
    measured_net_d = float(np.mean(d_vis_ap) - densitometer.d_min_visual)
    rms_visual = 1000.0 * float(np.std(d_vis_ap))

    rms_cmy_list: list[float] = []
    neg_ln10 = np.float32(-math.log(10.0))
    for ch in range(3):
        t_ch = np.exp(neg_ln10 * cmy_hires[:, :, ch]).astype(np.float64)
        t_ch_ap = fftconvolve(t_ch, disk, mode="valid")
        d_ch_ap = -np.log10(np.maximum(t_ch_ap, 1e-8))
        rms_cmy_list.append(1000.0 * float(np.std(d_ch_ap)))
    del cmy_hires, t_vis_map, t_vis_ap, d_vis_ap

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
    )
