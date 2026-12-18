"""Physics and GPU performance tests for the 64^3 Jakob & Hanika (2019) spectral upsampling LUT."""

from __future__ import annotations

import io
import math
import time
import warnings
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import tifffile
from PIL import Image, ImageCms

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import colour

from src.physics.lightbox import (
    build_d_min_spectrum,
    build_dye_curve,
    build_lightbox_tables,
    build_spectral_densitometer,
    gamut_map_linear_rgb,
    gamut_map_linear_rgb_cpu,
)
from src.physics.spectral import (
    D65_WHITE_XYZ,
    DISPLAY_P3_TO_SRGB,
    DISPLAY_P3_TO_XYZ_D65,
    REC2020_TO_SRGB,
    REC2020_TO_XYZ_D65,
    SRGB_TO_REC2020,
    SRGB_TO_XYZ_D65,
    WAVELENGTHS_NM,
    _cie_cmfs_and_illuminant,
    _get_jakob2019_rec2020_coefficients,
    _get_jakob2019_srgb_coefficients,
    _smooth_srgb_basis_spectra,
    apply_actinic_spectral_lut,
    build_sensitivity_curve,
    build_spectral_tables,
    evaluate_actinic_lut_cpu,
    jakob_hanika_sigmoid_reflectance,
    linear_srgb_to_rec2020,
)
from src.pipeline import DevelopConfig, E6Pipeline
from src.utils.export import (
    _DISPLAY_P3_TO_XYZ_D65,
    get_icc_profile_bytes,
    linear_to_srgb,
    save_developed_outputs,
)
from src.utils.raw_loader import _SRGB_TO_REC2020, load_linear_scene
from src.utils.stocks import (
    DEFAULT_SPECTRAL_WAVELENGTHS_NM,
    DyeProfile,
    SensitivityBand,
    _parse_tabulated_curve,
    load_stock,
)


def test_jakob2019_actinic_lut_preserves_neutral_axis_within_1e4() -> None:
    """Verify neutral axis `R == G == B` maps to `E_R == E_G == E_B` within `1e-4` across HDR."""
    for stock_key in ("provia_100f", "velvia_50"):
        stock = load_stock(stock_key)
        tables = build_spectral_tables(stock, lut_size=64)
        assert tables.rgb_to_actinic_lut.shape == (64, 64, 64, 3)
        assert tables.rgb_to_actinic_lut.dtype == np.float32

        grays_01 = np.linspace(0.0, 1.0, 257, dtype=np.float32)
        grays_hdr = np.array([1.25, 2.0, 4.5, 12.0], dtype=np.float32)
        grays = np.concatenate([grays_01, grays_hdr])
        neutral_img = np.stack([grays, grays, grays], axis=-1)[None, :, :]

        actinic_gpu = np.asarray(apply_actinic_spectral_lut(neutral_img, tables))[0]
        actinic_cpu = evaluate_actinic_lut_cpu(neutral_img, tables.rgb_to_actinic_lut)[0]

        channel_spread_gpu = np.max(actinic_gpu, axis=1) - np.min(actinic_gpu, axis=1)
        assert float(np.max(channel_spread_gpu)) < 1e-4

        np.testing.assert_allclose(actinic_gpu, neutral_img[0], atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(actinic_gpu, actinic_cpu, atol=1e-5, rtol=1e-5)


def test_jakob2019_sigmoid_spectra_are_nonnegative_and_capture_narrowband_metamerism() -> None:
    """Verify sigmoid spectra avoid negative lobes, match CIE XYZ, and capture metamerism."""
    cmfs, _, d65_spd = _cie_cmfs_and_illuminant("D55")
    coeffs_lut = _get_jakob2019_srgb_coefficients(64, d65_spd, cmfs)
    spectra = jakob_hanika_sigmoid_reflectance(coeffs_lut.reshape(-1, 3), WAVELENGTHS_NM)

    # Physical reflectance invariant: Jakob-Hanika sigmoid spectra lie strictly in [0, 1],
    # whereas the legacy 3x3 linear basis exhibits unphysical negative reflectance lobes (< 0).
    assert float(np.min(spectra)) >= 0.0
    assert float(np.max(spectra)) <= 1.0
    legacy_basis = _smooth_srgb_basis_spectra(WAVELENGTHS_NM, d65_spd, cmfs)
    assert float(np.min(legacy_basis)) < -0.05

    # Check CIE XYZ tristimulus reconstruction accuracy on interior chromatic test nodes
    y_norm = float(np.sum(d65_spd * cmfs[:, 1]))
    observer_w = (d65_spd[:, None] * cmfs) / y_norm
    grid = np.linspace(0.0, 1.0, 64, dtype=np.float64)
    sample_indices = [(50, 10, 6), (8, 48, 12), (10, 6, 52), (48, 32, 4), (36, 8, 46)]
    for ir, ig, ib in sample_indices:
        rgb = np.array([grid[ir], grid[ig], grid[ib]], dtype=np.float64)
        target_xyz = rgb @ SRGB_TO_XYZ_D65.T
        refl = jakob_hanika_sigmoid_reflectance(coeffs_lut[ir, ig, ib], WAVELENGTHS_NM)
        recovered_xyz = refl @ observer_w
        np.testing.assert_allclose(recovered_xyz, target_xyz, atol=5e-4)

    # Non-linear spectral metamerism on Velvia 50 in Rec.2020 working space:
    # 1. Narrowband emerald green has cleaner green-layer selectivity than the 3x3 linear matrix.
    # 2. Saturated neon red and deep violet-blue achieve stronger primary-layer quantum efficiency.
    # 3. Yellow `[0.9, 0.9, 0.02]` forms a sharp long-pass reflectance step rather than linear sum.
    stock = load_stock("velvia_50")
    tables = build_spectral_tables(stock, lut_size=64)
    assert tables.input_color_space == "rec2020"
    test_colors_srgb = np.array(
        [
            [[0.95, 0.03, 0.01]],  # Neon red tail light
            [[0.03, 0.85, 0.06]],  # Narrowband emerald foliage
            [[0.03, 0.04, 0.92]],  # Deep cobalt / violet-blue
            [[0.45, 0.00, 0.01]],  # Half-red component
            [[0.00, 0.45, 0.01]],  # Half-green component
            [[0.45, 0.45, 0.02]],  # Combined warm yellow (non-additive sigmoid step)
        ],
        dtype=np.float32,
    )
    test_colors_2020 = linear_srgb_to_rec2020(test_colors_srgb)
    jh_exp = np.asarray(apply_actinic_spectral_lut(test_colors_2020, tables))[:, 0, :]
    lin_exp = np.maximum(test_colors_2020[:, 0, :] @ tables.rgb_to_actinic_matrix.T, 0.0)

    assert float(jh_exp[0, 0]) > float(lin_exp[0, 0])  # Stronger primary Red exposure on neon red
    assert float(jh_exp[2, 2]) > float(lin_exp[2, 2])  # Stronger primary Blue exposure on violet
    emerald_purity_jh = float(jh_exp[1, 1]) / float(jh_exp[1, 0] + jh_exp[1, 2] + 1e-6)
    emerald_purity_lin = float(lin_exp[1, 1]) / float(lin_exp[1, 0] + lin_exp[1, 2] + 1e-6)
    assert emerald_purity_jh > emerald_purity_lin

    # Non-linear metamerism: E(red + green) != E(red) + E(green) unlike any 3x3 linear matrix
    non_additive_diff = float(np.max(np.abs(jh_exp[5] - (jh_exp[3] + jh_exp[4]))))
    assert non_additive_diff > 0.01


def test_unbounded_hdr_scaling_is_continuous_and_unclipped() -> None:
    """Verify bright specular/emissive HDR colors above 1.0 scale linearly without clipping."""
    stock = load_stock("provia_100f")
    tables = build_spectral_tables(stock, lut_size=64)

    # Use non-multiple-of-4 pixel count (5 pixels) to also exercise scalar tail handling in Metal.
    unit_patch = np.array(
        [
            [
                [1.0, 0.18, 0.04],
                [0.12, 1.0, 0.22],
                [0.25, 0.08, 1.0],
                [1.0, 0.85, 0.10],
                [0.50, 0.50, 0.50],
            ]
        ],
        dtype=np.float32,
    )
    e_1x = np.asarray(apply_actinic_spectral_lut(unit_patch, tables))
    e_4x = np.asarray(apply_actinic_spectral_lut(unit_patch * 4.0, tables))
    cpu_4x = evaluate_actinic_lut_cpu(unit_patch * 4.0, tables.rgb_to_actinic_lut)

    np.testing.assert_allclose(e_4x, e_1x * 4.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(e_4x, cpu_4x, rtol=1e-5, atol=1e-5)


def test_gpu_actinic_lut_adds_under_3ms_on_26mp_frame() -> None:
    """Verify Metal GPU 64^3 spectral upsampling LUT adds `< 3 ms` on a 26.1 MP X-S20 frame."""
    stock = load_stock("provia_100f")
    tables = build_spectral_tables(stock, lut_size=64)

    # Full Fujifilm X-S20 26.1 MP frame dimensions (4176 x 6252 x 3)
    frame_mx = mx.full((4176, 6252, 3), 0.18, dtype=mx.float32)
    mat_mx = mx.array(tables.rgb_to_actinic_matrix.T)
    mx.eval(frame_mx, mat_mx)

    # Warm-up both legacy 3x3 linear projection and 64^3 Jakob-Hanika Metal LUT kernel
    warm_lin = mx.maximum(frame_mx @ mat_mx, 0.0)
    warm_lut = apply_actinic_spectral_lut(frame_mx, tables)
    mx.eval(warm_lin, warm_lut)
    del warm_lin, warm_lut

    lin_ms_list: list[float] = []
    lut_ms_list: list[float] = []
    for _ in range(3):
        t0 = time.perf_counter()
        out_lin = mx.maximum(frame_mx @ mat_mx, 0.0)
        mx.eval(out_lin)
        lin_ms_list.append((time.perf_counter() - t0) * 1000.0)
        del out_lin

        t1 = time.perf_counter()
        out_lut = apply_actinic_spectral_lut(frame_mx, tables)
        mx.eval(out_lut)
        lut_ms_list.append((time.perf_counter() - t1) * 1000.0)
        del out_lut

    del frame_mx, mat_mx
    mx.clear_cache()

    median_lin_ms = float(np.median(lin_ms_list))
    median_lut_ms = float(np.median(lut_ms_list))
    added_ms = median_lut_ms - median_lin_ms
    assert added_ms < 3.0, (
        f"Expected 64^3 LUT to add < 3.0 ms over 3x3 matrix on 26.1 MP frame "
        f"(lut={median_lut_ms:.2f} ms, lin={median_lin_ms:.2f} ms, added={added_ms:.2f} ms)"
    )
    assert median_lut_ms < 4.5


def test_tabulated_36band_datasheet_curves_load_and_validate() -> None:
    """Verify Provia 100F and Velvia 50 load 36-band datasheet tables and validate schema bounds."""
    for stock_key in ("provia_100f", "velvia_50"):
        stock = load_stock(stock_key)
        assert stock.d_min_spectrum is not None
        assert len(stock.d_min_spectrum) == 36
        assert stock.d_min_wavelengths_nm == DEFAULT_SPECTRAL_WAVELENGTHS_NM

        d_min = build_d_min_spectrum(stock, WAVELENGTHS_NM)
        assert d_min.shape == (36,)
        assert float(np.min(d_min)) >= 0.08
        # UV-cut protective overcoat rises smoothly toward 380 nm relative to visible base
        assert float(d_min[0]) > float(d_min[16])

        for band in stock.sensitivity_rgb:
            assert band.log10_sensitivity is not None
            assert len(band.log10_sensitivity) == 36
            curve = build_sensitivity_curve(band, WAVELENGTHS_NM)
            assert curve.shape == (36,)
            assert np.all(np.isfinite(curve))
            assert float(np.min(curve)) >= 0.0
            assert abs(float(np.max(curve)) - 1.0) < 1e-12

        for dye in stock.dyes_cmy:
            assert dye.optical_density is not None
            assert len(dye.optical_density) == 36
            curve = build_dye_curve(dye, WAVELENGTHS_NM)
            assert curve.shape == (36,)
            assert np.all(np.isfinite(curve))
            assert float(np.min(curve)) >= 0.0
            assert abs(float(np.max(curve)) - 1.0) < 1e-12

    # Validation guards for malformed tabulated YAML curves
    with pytest.raises(ValueError, match="length mismatch"):
        _parse_tabulated_curve([0.1, 0.2, 0.3], [400.0, 500.0], label="mismatch")
    with pytest.raises(ValueError, match="strictly increasing"):
        _parse_tabulated_curve([0.1, 0.2], [500.0, 500.0], label="non_mono")
    with pytest.raises(ValueError, match="non-negative"):
        _parse_tabulated_curve([0.1, -0.05], [400.0, 500.0], label="neg_od", non_negative=True)
    with pytest.raises(ValueError, match="strictly positive peak"):
        _parse_tabulated_curve(
            [0.0, 0.0],
            [400.0, 500.0],
            label="zero_peak",
            non_negative=True,
            require_positive_peak=True,
        )


def test_gaussian_fallback_remains_backwards_compatible() -> None:
    """Verify stocks lacking tabulated arrays fall back cleanly to Gaussian parameterization."""
    provia_tab = load_stock("provia_100f")
    provia_gauss = replace(
        provia_tab,
        sensitivity_rgb=tuple(
            SensitivityBand(
                peak_nm=b.peak_nm,
                sigma_short_nm=b.sigma_short_nm,
                sigma_long_nm=b.sigma_long_nm,
                secondary_peak_nm=b.secondary_peak_nm,
                secondary_sigma_nm=b.secondary_sigma_nm,
                secondary_weight=b.secondary_weight,
            )
            for b in provia_tab.sensitivity_rgb
        ),
        dyes_cmy=tuple(
            DyeProfile(
                peak_nm=d.peak_nm,
                sigma_short_nm=d.sigma_short_nm,
                sigma_long_nm=d.sigma_long_nm,
                side_absorptions=d.side_absorptions,
            )
            for d in provia_tab.dyes_cmy
        ),
        d_min_wavelengths_nm=None,
        d_min_spectrum=None,
    )

    tab_tables = build_spectral_tables(provia_tab, lut_size=17)
    gauss_tables = build_spectral_tables(provia_gauss, lut_size=17)
    tab_lightbox = build_lightbox_tables(provia_tab, lut_size=17)
    gauss_lightbox = build_lightbox_tables(provia_gauss, lut_size=17)

    assert tab_tables.sensitivity_curves_rgb.shape == (3, 36)
    assert gauss_tables.sensitivity_curves_rgb.shape == (3, 36)
    assert gauss_lightbox.dye_extinction_cmy.shape == (3, 36)
    assert gauss_lightbox.d_min_spectrum.shape == (36,)

    # Confirm tabulated datasheet curves are active and flatten the visible neutral dye sum
    assert (
        float(np.max(np.abs(tab_lightbox.dye_extinction_cmy - gauss_lightbox.dye_extinction_cmy)))
        > 0.2
    )
    vis_band = (WAVELENGTHS_NM >= 420.0) & (WAVELENGTHS_NM <= 660.0)
    tab_net_dmax = provia_tab.d_max_target - float(np.mean(provia_tab.d_min_rgb))
    tab_unit_sum = np.sum(tab_lightbox.dye_extinction_cmy, axis=0) / tab_net_dmax
    gauss_unit_sum = np.sum(gauss_lightbox.dye_extinction_cmy, axis=0) / tab_net_dmax
    assert float(np.std(tab_unit_sum[vis_band])) < 0.12
    assert float(np.std(tab_unit_sum[vis_band])) < 0.35 * float(np.std(gauss_unit_sum[vis_band]))


def test_tabulated_neutral_coupler_balancing_and_provia_vs_velvia_separation() -> None:
    """Verify D=1.0 neutral coupler achromaticity (<1e-4) and Provia vs Velvia spectral traits."""
    provia = load_stock("provia_100f")
    velvia = load_stock("velvia_50")
    p_tables = build_spectral_tables(provia, lut_size=33)
    v_tables = build_spectral_tables(velvia, lut_size=33)
    p_lightbox = build_lightbox_tables(provia, lut_size=33)
    v_lightbox = build_lightbox_tables(velvia, lut_size=33)

    cmfs, d55_spd, _ = _cie_cmfs_and_illuminant("D55")
    white_xyz = np.sum(d55_spd[:, None] * cmfs, axis=0)

    for stock, lightbox in ((provia, p_lightbox), (velvia, v_lightbox)):
        dens = build_spectral_densitometer(stock, lightbox)
        unit_dye_od = np.sum(lightbox.dye_extinction_cmy.astype(np.float64), axis=0) / dens.net_dmax
        trans_d1 = np.power(10.0, -unit_dye_od)
        gray_xyz = np.sum((d55_spd * trans_d1)[:, None] * cmfs, axis=0)
        rel_xyz_err = float(np.max(np.abs(gray_xyz / white_xyz - 0.1)))
        assert rel_xyz_err < 1e-4

        # With real broad overlapping Fujichrome dyes, visual D_max closely matches d_max_target
        vis_dmax = float(dens.visual_density(np.array([[dens.net_dmax] * 3], dtype=np.float32))[0])
        assert abs(vis_dmax - stock.d_max_target) < 0.12

    # Measured Fujifilm AF3-0221E2 vs AF3-036E physical spectral separation:
    # 1. Velvia 50 has lower R*G cross-overlap and a deeper 580-610 nm green-red spectral notch
    p_sens = p_tables.sensitivity_curves_rgb.astype(np.float64)
    v_sens = v_tables.sensitivity_curves_rgb.astype(np.float64)
    p_gr_overlap = float(np.sum(p_sens[0] * p_sens[1]))
    v_gr_overlap = float(np.sum(v_sens[0] * v_sens[1]))
    assert v_gr_overlap < 0.70 * p_gr_overlap

    notch = (WAVELENGTHS_NM >= 580.0) & (WAVELENGTHS_NM <= 610.0)
    p_gr_notch_sum = float(np.sum(p_sens[0, notch] + p_sens[1, notch]))
    v_gr_notch_sum = float(np.sum(v_sens[0, notch] + v_sens[1, notch]))
    assert v_gr_notch_sum < 0.75 * p_gr_notch_sum

    # 2. Velvia 50 cyan dye has cleaner blue-green side-absorption (460-500 nm) than Provia 100F
    p_cyan = build_dye_curve(provia.dyes_cmy[0], WAVELENGTHS_NM)
    v_cyan = build_dye_curve(velvia.dyes_cmy[0], WAVELENGTHS_NM)
    bg_band = (WAVELENGTHS_NM >= 460.0) & (WAVELENGTHS_NM <= 500.0)
    assert float(np.mean(v_cyan[bg_band])) < 0.55 * float(np.mean(p_cyan[bg_band]))

    # 3. Actinic selectivity: Velvia 50 separates emerald green and cobalt blue more cleanly
    probes = np.array(
        [
            [[0.03, 0.65, 0.06]],  # Emerald green
            [[0.03, 0.06, 0.72]],  # Cobalt blue
        ],
        dtype=np.float32,
    )
    p_act = evaluate_actinic_lut_cpu(probes, p_tables.rgb_to_actinic_lut)[:, 0, :]
    v_act = evaluate_actinic_lut_cpu(probes, v_tables.rgb_to_actinic_lut)[:, 0, :]
    p_green_sep = float(p_act[0, 1] / (p_act[0, 0] + p_act[0, 2] + 1e-6))
    v_green_sep = float(v_act[0, 1] / (v_act[0, 0] + v_act[0, 2] + 1e-6))
    p_blue_sep = float(p_act[1, 2] / (p_act[1, 0] + p_act[1, 1] + 1e-6))
    v_blue_sep = float(v_act[1, 2] / (v_act[1, 0] + v_act[1, 1] + 1e-6))
    assert v_green_sep > p_green_sep
    assert v_blue_sep > p_blue_sep


def test_rec2020_wide_gamut_lut_preserves_purity_without_uv_leak() -> None:
    """Verify wide-gamut Rec.2020 LUT matches CIE XYZ, stays UV-leak-free, and beats sRGB clip."""
    cmfs, _, d65_spd = _cie_cmfs_and_illuminant("D55")
    coeffs_2020, scale_2020 = _get_jakob2019_rec2020_coefficients(64, d65_spd, cmfs)
    assert coeffs_2020.shape == (64, 64, 64, 3)
    assert scale_2020.shape == (64, 64, 64)
    assert float(np.min(scale_2020)) >= 0.0
    assert float(np.max(scale_2020)) <= 4.05

    # Check exact XYZ matching on interior Rec.2020 chromatic nodes (including outside sRGB)
    y_norm = float(np.sum(d65_spd * cmfs[:, 1]))
    observer_w = (d65_spd[:, None] * cmfs) / y_norm
    grid = np.linspace(0.0, 1.0, 64, dtype=np.float64)
    for ir, ig, ib in ((36, 4, 4), (4, 34, 6), (4, 6, 40), (4, 38, 38)):
        rgb_2020 = np.array([grid[ir], grid[ig], grid[ib]], dtype=np.float64)
        target_xyz = rgb_2020 @ REC2020_TO_XYZ_D65.T
        refl = jakob_hanika_sigmoid_reflectance(coeffs_2020[ir, ig, ib], WAVELENGTHS_NM)
        recovered_xyz = (refl * scale_2020[ir, ig, ib]) @ observer_w
        np.testing.assert_allclose(recovered_xyz, target_xyz, atol=2e-3)

    # Monotonicity and zero UV-leak on pure Rec.2020 Red, Green, and Blue primaries
    stock = load_stock("velvia_50")
    tables = build_spectral_tables(stock, lut_size=64)
    lut = tables.rgb_to_actinic_lut
    red_r = lut[:, 0, 0, 0]
    green_g = lut[0, :, 0, 1]
    blue_b = lut[0, 0, :, 2]
    assert np.all(np.diff(red_r) >= -1e-5)
    assert np.all(np.diff(green_g) >= -1e-5)
    assert np.all(np.diff(blue_b) >= -1e-5)
    # Full-intensity Rec.2020 Red (1, 0, 0) must stay clean red with zero spurious blue/green leak
    assert float(lut[63, 0, 0, 0] / (lut[63, 0, 0, 1] + lut[63, 0, 0, 2] + 1e-6)) > 100.0
    assert float(lut[0, 63, 0, 1] / (lut[0, 63, 0, 0] + lut[0, 63, 0, 2] + 1e-6)) > 50.0

    # Wide-gamut Rec.2020 emerald outside sRGB must retain strictly higher green selectivity
    # than clipping it to sRGB first!
    wide_emerald = np.array([[[0.01, 0.72, 0.03]]], dtype=np.float32)
    srgb_clipped = np.clip(wide_emerald @ REC2020_TO_SRGB.astype(np.float32).T, 0.0, 1.0)
    act_wide = np.asarray(apply_actinic_spectral_lut(wide_emerald, tables))[0, 0]
    act_clipped = np.asarray(
        apply_actinic_spectral_lut(srgb_clipped, tables, input_color_space="srgb")
    )[0, 0]
    purity_wide = float(act_wide[1] / (act_wide[0] + act_wide[2] + 1e-6))
    purity_clipped = float(act_clipped[1] / (act_clipped[0] + act_clipped[2] + 1e-6))
    assert purity_wide > 1.5 * purity_clipped


def test_hue_preserving_gamut_mapping_eliminates_clipping_hue_twist() -> None:
    """Verify CIE Lab constant-(L*, h) gamut compression eliminates clipping hue twists."""
    d65_xy = colour.XYZ_to_xy(D65_WHITE_XYZ)

    def _lab_hue(xyz: np.ndarray) -> float:
        lab = colour.XYZ_to_Lab(np.maximum(xyz, 0.0), d65_xy)
        return math.degrees(math.atan2(float(lab[2]), float(lab[1])))

    def _hue_diff(h1: float, h2: float) -> float:
        return abs(((h2 - h1 + 180.0) % 360.0) - 180.0)

    # Unclipped Velvia 50 Beer-Lambert slide outputs (negative channels outside sRGB!)
    probes = np.array(
        [
            [
                [-0.082, 0.390, 0.630],  # Velvia Electric Cyan (hard clip twists >7 deg!)
                [-0.014, 0.180, 0.012],  # Velvia Emerald Green
                [-0.012, 0.022, 0.320],  # Velvia Cobalt Blue
                [0.900, 0.480, -0.032],  # Velvia Canary Yellow
                [0.650, -0.045, -0.015],  # Deep P3 Crimson
                [0.180, 0.180, 0.180],  # Neutral 18% gray (must be exact identity)
                [0.350, 0.250, 0.180],  # In-gamut skin tone (must be exact identity)
            ]
        ],
        dtype=np.float32,
    )

    for space, mat_to_xyz in (("srgb", SRGB_TO_XYZ_D65), ("p3", DISPLAY_P3_TO_XYZ_D65)):
        gpu_out = np.asarray(gamut_map_linear_rgb(probes, color_space=space))
        cpu_out = gamut_map_linear_rgb_cpu(probes, color_space=space)
        np.testing.assert_allclose(gpu_out, cpu_out, atol=1e-3)
        assert float(np.min(gpu_out)) >= 0.0
        assert float(np.max(gpu_out)) <= 1.0

        # Neutral gray stays strictly achromatic & exact
        np.testing.assert_allclose(gpu_out[0, 5], [0.18, 0.18, 0.18], atol=1e-5)

        for idx in range(5):
            xyz_ref = probes[0, idx].astype(np.float64) @ SRGB_TO_XYZ_D65.T
            xyz_out = gpu_out[0, idx].astype(np.float64) @ mat_to_xyz.T
            # Exact photopic luminance Y preservation and near-zero CIE Lab hue twist
            assert abs(float(xyz_out[1]) - float(xyz_ref[1])) < 2e-3
            assert _hue_diff(_lab_hue(xyz_ref), _lab_hue(xyz_out)) < 0.5

    # In-gamut skin tone stays untouched in sRGB
    srgb_out = np.asarray(gamut_map_linear_rgb(probes, color_space="srgb"))
    np.testing.assert_allclose(srgb_out[0, 6], probes[0, 6], atol=1e-5)

    # Display P3 preserves strictly higher chroma than sRGB on Velvia Electric Cyan & Emerald
    p3_out = np.asarray(gamut_map_linear_rgb(probes, color_space="p3"))
    for idx in (0, 1):
        lab_srgb = colour.XYZ_to_Lab(
            srgb_out[0, idx].astype(np.float64) @ SRGB_TO_XYZ_D65.T, d65_xy
        )
        lab_p3 = colour.XYZ_to_Lab(
            p3_out[0, idx].astype(np.float64) @ DISPLAY_P3_TO_XYZ_D65.T, d65_xy
        )
        c_srgb = math.hypot(float(lab_srgb[1]), float(lab_srgb[2]))
        c_p3 = math.hypot(float(lab_p3[1]), float(lab_p3[2]))
        assert c_p3 > c_srgb + 2.0


def test_display_p3_icc_profile_and_wide_gamut_export(tmp_path: Path) -> None:
    """Verify Display-P3 ICC profile transforms accurately via LittleCMS and embeds in TIFF/JPG."""
    # Verify matrix constants stay strictly synchronized across spectral, raw_loader, and export
    np.testing.assert_allclose(_SRGB_TO_REC2020, SRGB_TO_REC2020, atol=1e-6)
    np.testing.assert_allclose(_DISPLAY_P3_TO_XYZ_D65, DISPLAY_P3_TO_XYZ_D65, atol=1e-6)

    p3_icc = get_icc_profile_bytes("p3")
    srgb_icc = get_icc_profile_bytes("srgb")
    prof_p3 = ImageCms.ImageCmsProfile(io.BytesIO(p3_icc))
    prof_srgb = ImageCms.ImageCmsProfile(io.BytesIO(srgb_icc))
    xform = ImageCms.buildTransform(
        prof_p3,
        prof_srgb,
        "RGB",
        "RGB",
        renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
    )

    # Round-trip an in-sRGB Display-P3 triplet through LittleCMS and verify analytical match
    lin_p3 = np.array([[0.30, 0.45, 0.25], [0.18, 0.18, 0.18]], dtype=np.float32)
    u8_p3 = np.round(linear_to_srgb(lin_p3) * 255.0).astype(np.uint8)[None, :, :]
    u8_srgb = np.asarray(ImageCms.applyTransform(Image.fromarray(u8_p3, mode="RGB"), xform))[0]
    norm = u8_srgb.astype(np.float64) / 255.0
    cms_lin_srgb = np.where(norm <= 0.04045, norm / 12.92, np.power((norm + 0.055) / 1.055, 2.4))
    exact_lin_srgb = lin_p3.astype(np.float64) @ DISPLAY_P3_TO_SRGB.T
    np.testing.assert_allclose(cms_lin_srgb, exact_lin_srgb, atol=6e-3)

    # End-to-end wide-gamut Display-P3 development and ICC embedding check
    patch = np.zeros((32, 64, 3), dtype=np.float32)
    patch[:, :32, :] = np.array([0.01, 0.65, 0.72], dtype=np.float32)  # Electric Cyan (Rec.2020)
    patch[:, 32:, :] = 0.18  # Neutral mid-gray
    velvia_pipeline = E6Pipeline.from_stock("velvia_50")
    res_p3 = velvia_pipeline.develop(
        patch,
        DevelopConfig(stock_name="velvia_50", samples_per_pixel=4, color_space="p3"),
        input_color_space="rec2020",
    )
    assert res_p3.color_space == "p3"
    gray_p3 = np.mean(res_p3.srgb_encoded[8:24, 40:56, :], axis=(0, 1))
    assert float(np.max(gray_p3) - np.min(gray_p3)) < 0.03

    in_tif = tmp_path / "cyan_patch.tif"
    tifffile.imwrite(in_tif, patch, photometric="rgb")
    scene = load_linear_scene(in_tif)
    p3_res = velvia_pipeline.develop(
        scene.linear_rec2020,
        config=DevelopConfig(stock_name="velvia_50", samples_per_pixel=4, color_space="p3"),
        input_color_space="rec2020",
    )
    written = save_developed_outputs(p3_res, output_dir=tmp_path / "out", stem=in_tif.stem)
    tif_out = next(p for p in written if p.suffix == ".tif")
    jpg_out = next(p for p in written if p.suffix == ".jpg")

    with tifffile.TiffFile(tif_out) as tif:
        assert tif.pages[0].tags["InterColorProfile"].value == p3_icc
    with Image.open(jpg_out) as img:
        assert img.info.get("icc_profile") == p3_icc
