"""Physics and GPU performance tests for the 64^3 Jakob & Hanika (2019) spectral upsampling LUT."""

from __future__ import annotations

import time

import mlx.core as mx
import numpy as np

from filmsim.pipeline import apply_actinic_spectral_lut
from filmsim.spectral import (
    SRGB_TO_XYZ_D65,
    WAVELENGTHS_NM,
    _cie_cmfs_and_illuminant,
    _get_jakob2019_srgb_coefficients,
    _smooth_srgb_basis_spectra,
    build_spectral_tables,
    evaluate_actinic_lut_cpu,
    jakob_hanika_sigmoid_reflectance,
)
from filmsim.stocks import load_stock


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

    # Non-linear spectral metamerism on Velvia 50:
    # 1. Narrowband emerald green has cleaner green-layer selectivity than the 3x3 linear matrix.
    # 2. Saturated neon red and deep violet-blue achieve stronger primary-layer quantum efficiency.
    # 3. Yellow `[0.9, 0.9, 0.02]` forms a sharp long-pass reflectance step rather than linear sum.
    stock = load_stock("velvia_50")
    tables = build_spectral_tables(stock, lut_size=64)
    test_colors = np.array(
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
    jh_exp = np.asarray(apply_actinic_spectral_lut(test_colors, tables))[:, 0, :]
    lin_exp = np.maximum(test_colors[:, 0, :] @ tables.rgb_to_actinic_matrix.T, 0.0)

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
