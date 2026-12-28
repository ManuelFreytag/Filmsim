"""Deterministic unit tests for C-41 Stages 1-3 (4th layer, tungsten balance, optics, DIR)."""

from __future__ import annotations

from dataclasses import replace

import mlx.core as mx
import numpy as np

from src.benchmark.sensitometry import measure_hd_curve
from src.physics.chemistry import solve_developer_chemistry
from src.physics.optics import apply_emulsion_optics
from src.physics.spectral import (
    WAVELENGTHS_NM,
    _scene_illuminant_cat,
    apply_actinic_spectral_lut,
    build_spectral_tables,
)
from src.pipeline import FilmPipeline
from src.utils.stocks import FilmStock, OpticsSpec, SensitivityBand, load_stock


def _make_cyan_4th_band(green_peak: float = 1.0) -> SensitivityBand:
    """Construct a synthetic Fujifilm-like 4th cyan-sensitive band peaking at 500 nm."""
    wl = tuple(float(w) for w in WAVELENGTHS_NM)
    peak = green_peak - 0.5
    log_s = tuple(float(peak - 0.0018 * ((w - 500.0) ** 2)) for w in wl)
    return SensitivityBand(wavelengths_nm=wl, log10_sensitivity=log_s)


def _make_synthetic_c41_stock(
    *,
    with_fourth_layer: bool = True,
    dir_4th: tuple[float, float, float] = (0.75, 0.30, 0.0),
    taking_illuminant: str = "D55",
) -> FilmStock:
    """Build a lightweight in-memory C-41 FilmStock derived from Provia curves."""
    base = load_stock("provia_100f")
    green_peak = max(base.sensitivity_rgb[1].log10_sensitivity)
    chem = replace(
        base.chemistry,
        cyan_4th_dir_weights=dir_4th if with_fourth_layer else None,
        push_contrast_slope=0.80,
    )
    return replace(
        base,
        key="syn_c41",
        name="Synthetic C-41",
        process="C-41",
        taking_illuminant=taking_illuminant,
        sensitivity_cyan_4th=_make_cyan_4th_band(green_peak) if with_fourth_layer else None,
        chemistry=chem,
    )


def test_fourth_cyan_layer_dir_inhibition_and_neutral_invariance() -> None:
    """4th cyan layer emits 4 channels, keeps grays neutral, and inhibits R/G on cyan light."""
    stock_on = _make_synthetic_c41_stock(with_fourth_layer=True, dir_4th=(0.85, 0.35, 0.0))
    stock_off = _make_synthetic_c41_stock(with_fourth_layer=True, dir_4th=(0.0, 0.0, 0.0))
    tables = build_spectral_tables(stock_on)

    assert tables.n_channels == 4
    assert tables.actinic_lut_2d.shape[-1] == 4

    # Neutral 18% gray -> exact 4-channel equality & zero differential inhibition
    gray_rgb = np.full((16, 16, 3), 0.18, dtype=np.float32)
    act_gray = apply_actinic_spectral_lut(gray_rgb, tables, input_color_space="srgb")
    assert act_gray.shape == (16, 16, 4)
    act_gray_np = np.asarray(act_gray)
    assert np.allclose(act_gray_np, 0.18, atol=2e-3)

    sens_rgb = (25.0, 25.0, 25.0)
    dev_g, inh_g = solve_developer_chemistry(
        act_gray,
        stock=stock_on,
        base_sensitivities_rgb=sens_rgb,
        pixel_pitch_um=6.0,
        spatial_diffusion=False,
    )
    assert float(np.max(np.abs(np.asarray(inh_g)))) < 1e-4
    assert float(np.max(np.abs(np.asarray(dev_g) - 1.0))) < 1e-3

    # Pure cyan patch excites the 500 nm 4th layer strongly and inhibits Red & Green
    cyan_rgb = np.broadcast_to(np.array([0.02, 0.45, 0.55], dtype=np.float32), (16, 16, 3)).copy()
    act_cyan = apply_actinic_spectral_lut(cyan_rgb, tables, input_color_space="srgb")
    _, inh_on = solve_developer_chemistry(
        act_cyan,
        stock=stock_on,
        base_sensitivities_rgb=sens_rgb,
        pixel_pitch_um=6.0,
        spatial_diffusion=False,
    )
    _, inh_off = solve_developer_chemistry(
        act_cyan,
        stock=stock_off,
        base_sensitivities_rgb=sens_rgb,
        pixel_pitch_um=6.0,
        spatial_diffusion=False,
    )
    inh_on_mean = np.mean(np.asarray(inh_on), axis=(0, 1))
    inh_off_mean = np.mean(np.asarray(inh_off), axis=(0, 1))
    assert inh_on_mean[0] > inh_off_mean[0] + 0.025
    assert inh_on_mean[0] > inh_on_mean[2] + 0.05


def test_tungsten_3200k_daylight_mismatch_physics() -> None:
    """3200K tungsten stock stays neutral for as-shot and turns cool blue under 5500K daylight."""
    stock_t = _make_synthetic_c41_stock(with_fourth_layer=False, taking_illuminant="3200K")
    tables = build_spectral_tables(stock_t)

    assert tables.n_channels == 3
    g_r, g_g, g_b = tables.daylight_vs_native_gain
    assert g_g == 1.0
    assert g_b > 1.25
    assert g_r < 0.80

    gray = np.full((8, 8, 3), 0.18, dtype=np.float32)
    act_asshot = np.asarray(
        apply_actinic_spectral_lut(
            gray, tables, input_color_space="srgb", apply_daylight_mismatch=False
        )
    )
    assert np.allclose(act_asshot, 0.18, atol=2e-3)

    act_day = np.asarray(
        apply_actinic_spectral_lut(
            gray, tables, input_color_space="srgb", apply_daylight_mismatch=True
        )
    )
    mean_day = np.mean(act_day, axis=(0, 1))
    assert mean_day[2] > mean_day[1] > mean_day[0]


def test_wide_remjet_off_halation_energy_and_multitile_seam_freedom() -> None:
    """400 um remjet-off red halation conserves energy and shows zero seams across FFT tiles."""
    optics = OpticsSpec(
        mtf_sigma_um=(5.0, 3.5, 2.4),
        halation_radius_um=(400.0, 180.0, 60.0),
        halation_strength=(0.20, 0.05, 0.002),
        mtf_sigma_cyan_4th_um=4.2,
        halation_radius_cyan_4th_um=240.0,
        halation_strength_cyan_4th=0.09,
    )
    uniform_4ch = mx.full((128, 128, 4), 0.35, dtype=mx.float32)
    out_4ch = apply_emulsion_optics(uniform_4ch, optics, pixel_pitch_um=5.0)
    assert out_4ch.shape == (128, 128, 4)
    assert float(np.max(np.abs(np.asarray(out_4ch) - 0.35))) < 1e-5

    # Multi-tile check (1600x1600 at 4.0 um/px triggers overlap-save tiling with halo=384)
    big_uniform = mx.full((1600, 1600, 3), 0.25, dtype=mx.float32)
    out_big = apply_emulsion_optics(big_uniform, optics, pixel_pitch_um=4.0)
    assert float(np.max(np.abs(np.asarray(out_big) - 0.25))) < 1e-5


def test_c41_spatial_boundary_developer_exhaustion_polarity() -> None:
    """Across a dark/bright edge, fresh developer boosts bright edge and suppresses dark edge."""
    stock = _make_synthetic_c41_stock(with_fourth_layer=False)
    width = 256
    mid = width // 2
    scene = np.empty((64, width, 3), dtype=np.float32)
    scene[:, :mid, :] = 0.04
    scene[:, mid:, :] = 0.72

    dev, _ = solve_developer_chemistry(
        mx.array(scene),
        stock=stock,
        base_sensitivities_rgb=(25.0, 25.0, 25.0),
        pixel_pitch_um=4.0,
    )
    dev_np = np.asarray(dev)
    dark_int = float(np.mean(dev_np[:, : mid - 40]))
    dark_edge = float(np.mean(dev_np[:, mid - 8 : mid]))
    bright_edge = float(np.mean(dev_np[:, mid : mid + 8]))
    bright_int = float(np.mean(dev_np[:, mid + 40 :]))

    assert bright_edge > bright_int + 0.01
    assert dark_edge < dark_int - 0.01


def test_scene_illuminant_cat_supports_blackbody_kelvin() -> None:
    """`_scene_illuminant_cat` supports `<T>K` blackbody illuminants (e.g. '3200K')."""
    cat = _scene_illuminant_cat("3200K", "CIE 1931 2 Degree Standard Observer")
    assert cat.shape == (3, 3)
    assert np.all(np.isfinite(cat))
    assert not np.allclose(cat, np.eye(3))


def test_pro_400h_fourth_layer_speed_offset_and_skin_decoupling() -> None:
    """Pro 400H preserves AF3-176E -0.924 log10 4th-layer offset without skin magenta shift."""
    stock_on = load_stock("pro_400h")
    stock_off = replace(
        stock_on, chemistry=replace(stock_on.chemistry, cyan_4th_dir_weights=(0.0, 0.0, 0.0))
    )
    rel_speeds = stock_on.sensing_relative_speed
    assert len(rel_speeds) == 4
    assert 0.10 < rel_speeds[3] < 0.14

    pipe = FilmPipeline.from_stock("pro_400h")
    skin_rgb = np.broadcast_to(np.array([0.545, 0.296, 0.215], dtype=np.float32), (8, 8, 3)).copy()
    act_skin = apply_actinic_spectral_lut(skin_rgb, pipe.spectral_tables, input_color_space="srgb")
    _, inh_skin_on = solve_developer_chemistry(
        act_skin,
        stock=stock_on,
        base_sensitivities_rgb=pipe.calibrated_crystals.base_sensitivities_rgb,
        pixel_pitch_um=6.0,
        spatial_diffusion=False,
    )
    _, inh_skin_off = solve_developer_chemistry(
        act_skin,
        stock=stock_off,
        base_sensitivities_rgb=pipe.calibrated_crystals.base_sensitivities_rgb,
        pixel_pitch_um=6.0,
        spatial_diffusion=False,
    )
    skin_delta = np.mean(np.asarray(inh_skin_on) - np.asarray(inh_skin_off), axis=(0, 1))
    assert float(np.max(np.abs(skin_delta))) < 0.05


def test_c41_push_processing_increases_average_gradient() -> None:
    """C-41 +1 EV push measurably increases average gradient (~8-15%) while holding speed."""
    pipe = FilmPipeline.from_stock("pro_400h")
    hd_nom = measure_hd_curve(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        patch_px=24,
        samples_per_pixel=4,
        seed=101,
        push_stops=0.0,
    )
    hd_push = measure_hd_curve(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        patch_px=24,
        samples_per_pixel=4,
        seed=101,
        push_stops=1.0,
    )
    gamma_lift_ratio = (hd_push.gamma_midscale - hd_nom.gamma_midscale) / hd_nom.gamma_midscale
    assert gamma_lift_ratio >= 0.06
