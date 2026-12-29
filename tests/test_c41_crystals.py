"""Deterministic unit tests for Stage 4 C-41 forward negative crystal synthesis & calibration."""

from __future__ import annotations

from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from src.physics.crystals import (
    _plan_dispatch,
    calibrate_stock_crystals,
    simulate_crystals_and_dye_clouds,
    validate_grain_engine,
)
from src.utils.stocks import CrystalSublayer, FilmStock, LayerCrystalSpec, load_stock


def _make_c41_crystal_stock(
    *,
    per_channel_sublayers: bool = False,
    net_dmax_rgb: tuple[float, float, float] = (1.85, 1.90, 1.95),
    midgray_rgb: tuple[float, float, float] = (0.65, 0.65, 0.65),
) -> FilmStock:
    """Create a synthetic C-41 FilmStock for Stage 4 crystal engine verification."""
    base = load_stock("provia_100f")
    d_min = tuple(
        0.85 if wl <= 480 else (0.55 if wl <= 580 else 0.20) for wl in range(380, 740, 10)
    )
    d_max_rgb = (0.20 + net_dmax_rgb[0], 0.55 + net_dmax_rgb[1], 0.85 + net_dmax_rgb[2])

    sub_std = (
        CrystalSublayer("slow", 0.35, 0.72, 0.18),
        CrystalSublayer("medium", 0.40, 1.00, 1.00),
        CrystalSublayer("fast", 0.25, 1.35, 5.50),
    )
    if per_channel_sublayers:
        sub_r = (
            CrystalSublayer("slow", 0.50, 0.72, 0.12),
            CrystalSublayer("medium", 0.35, 1.00, 1.00),
            CrystalSublayer("fast", 0.15, 1.35, 4.00),
        )
        sub_b = (
            CrystalSublayer("slow", 0.20, 0.72, 0.28),
            CrystalSublayer("medium", 0.35, 1.00, 1.00),
            CrystalSublayer("fast", 0.45, 1.35, 8.00),
        )
        sublayers_rgb = (sub_r, sub_std, sub_b)
    else:
        sublayers_rgb = (sub_std, sub_std, sub_std)

    cryst = replace(
        base.crystals,
        midgray_density_target_rgb=midgray_rgb,
        sublayers_rgb=sublayers_rgb,
    )
    return replace(
        base,
        key="syn_c41_cryst",
        name="Synthetic C-41 Crystal Test",
        process="C-41",
        d_min_spectrum=d_min,
        d_max_rgb=d_max_rgb,
        crystals=cryst,
    )


def _eval_uniform_cmy(
    stock: FilmStock,
    exposure_val: float,
    *,
    pixel_pitch_um: float = 5.76,
    samples_per_pixel: int = 12,
    size_px: int = 48,
) -> np.ndarray:
    """Develop a uniform neutral patch through Stage 4 and return mean CMY net density."""
    cal = calibrate_stock_crystals(stock)
    exp_arr = mx.full((size_px, size_px, 3), exposure_val, dtype=mx.float32)
    dev_arr = mx.ones((size_px, size_px), dtype=mx.float32)
    inh_arr = mx.zeros((size_px, size_px, 3), dtype=mx.float32)
    cmy = simulate_crystals_and_dye_clouds(
        actinic_exposure=exp_arr,
        dev_activity=dev_arr,
        iodide_inhibition=inh_arr,
        stock=stock,
        calibrated=cal,
        origin_x_um=1000.0,
        origin_y_um=1000.0,
        pixel_pitch_um=pixel_pitch_um,
        samples_per_pixel=samples_per_pixel,
        seed=20261215,
    )
    arr = np.asarray(cmy, dtype=np.float64)
    assert np.all(np.isfinite(arr))
    return np.mean(arr, axis=(0, 1))


def test_c41_forward_negative_monotonicity_and_calibration() -> None:
    """C-41 optical density is 0 at E=0, increases monotonically, and hits mid-gray & D_max."""
    stock = _make_c41_crystal_stock(
        net_dmax_rgb=(1.80, 1.90, 2.00),
        midgray_rgb=(0.62, 0.65, 0.68),
    )
    d_zero = _eval_uniform_cmy(stock, 0.0)
    assert np.allclose(d_zero, 0.0, atol=1e-6)

    exposures = [0.005, 0.03, 0.18, 1.0, 10.0, 150.0]
    curves = np.stack([_eval_uniform_cmy(stock, e) for e in exposures], axis=0)

    # Strictly increasing across exposure steps in every channel
    assert np.all(np.diff(curves, axis=0) > 0.0)

    # Mid-gray (index 2 -> E=0.18) matches midgray_density_target_rgb within MC noise
    assert np.allclose(curves[2], np.array([0.62, 0.65, 0.68]), atol=0.03)

    # High exposure (E=150) approaches net_dmax_rgb cleanly
    assert np.allclose(curves[-1], np.array([1.80, 1.90, 2.00]), atol=0.08)


def test_c41_splat_and_gather_kernels_agree() -> None:
    """Splat (12 spp, tg_z=1 & tg_z=8) and gather (7 prime spp) produce matching mean densities."""
    stock = _make_c41_crystal_stock()
    for exp_val in (0.03, 0.18, 2.5):
        d_splat = _eval_uniform_cmy(stock, exp_val, pixel_pitch_um=5.76, samples_per_pixel=12)
        d_gather = _eval_uniform_cmy(stock, exp_val, pixel_pitch_um=5.76, samples_per_pixel=7)
        assert float(np.max(np.abs(d_splat - d_gather))) < 0.03

    # Verify 3D cooperative splat (tg_z == 8 at 18.0 um/px preview) agrees with full-res splat
    d_full = _eval_uniform_cmy(stock, 0.18, pixel_pitch_um=5.76, samples_per_pixel=12, size_px=32)
    d_preview = _eval_uniform_cmy(
        stock, 0.18, pixel_pitch_um=18.0, samples_per_pixel=12, size_px=32
    )
    assert float(np.max(np.abs(d_preview - d_full))) < 0.03


def test_c41_per_channel_sublayers_diverge_in_shadows_and_converge_at_midgray() -> None:
    """Per-channel sublayers produce distinct R/B shadow densities while anchored at E=0.18."""
    stock = _make_c41_crystal_stock(
        per_channel_sublayers=True,
        net_dmax_rgb=(1.90, 1.90, 1.90),
        midgray_rgb=(0.65, 0.65, 0.65),
    )
    d_mid = _eval_uniform_cmy(stock, 0.18)
    d_shadow = _eval_uniform_cmy(stock, 0.02)

    assert float(np.max(np.abs(d_mid - 0.65))) < 0.03
    # Distinct slow/fast sublayer weights produce clear R vs B divergence in shadows
    assert abs(float(d_shadow[0] - d_shadow[2])) > 0.005


def test_plan_dispatch_scales_tiles_for_high_density_fine_grain_stocks() -> None:
    """High-density crystal packing shrinks splat/gather tiles to stay Metal watchdog-safe."""
    provia = load_stock("provia_100f")
    provia_cal = calibrate_stock_crystals(provia)

    dense_layers = tuple(
        LayerCrystalSpec(
            crystals_per_cell=layer.crystals_per_cell * 4.0,
            mean_radius_um=layer.mean_radius_um,
            lognormal_sigma=layer.lognormal_sigma,
        )
        for layer in provia.crystals.layers_rgb
    )
    dense_stock = replace(
        provia,
        crystals=replace(provia.crystals, layers_rgb=dense_layers),  # type: ignore[arg-type]
    )
    dense_cal = calibrate_stock_crystals(dense_stock)

    # Splat mode (full-res 35mm pitch): dense stock gets smaller tile_px and tighter flush
    p_splat = _plan_dispatch(
        provia, provia_cal, pixel_pitch_um=5.76, samples_per_pixel=12, tile_size=1280
    )
    d_splat = _plan_dispatch(
        dense_stock, dense_cal, pixel_pitch_um=5.76, samples_per_pixel=12, tile_size=1280
    )
    assert p_splat.use_splat and d_splat.use_splat
    assert p_splat.tg_z == 1
    assert d_splat.tile_px < p_splat.tile_px
    assert p_splat.max_tiles_per_flush == 4
    assert d_splat.max_tiles_per_flush == 2

    # --max-dim 2000 preview (18.0 um/px, 12 spp) stays in fast 128-thread splat (tg_z == 8)
    pro400 = load_stock("pro_400h")
    pro400_cal = calibrate_stock_crystals(pro400)
    p_preview = _plan_dispatch(
        provia, provia_cal, pixel_pitch_um=18.0, samples_per_pixel=12, tile_size=1280
    )
    c41_preview = _plan_dispatch(
        pro400, pro400_cal, pixel_pitch_um=18.0, samples_per_pixel=12, tile_size=1280
    )
    assert p_preview.use_splat and c41_preview.use_splat
    assert p_preview.tg_x * p_preview.tg_y * p_preview.tg_z == 128
    assert c41_preview.tg_z == 8
    assert c41_preview.max_tiles_per_flush == 2

    # Explicit draft --samples 4 at coarse pitch does not inflate all the way to 64
    draft_coarse = _plan_dispatch(
        pro400, pro400_cal, pixel_pitch_um=112.5, samples_per_pixel=4, tile_size=1280
    )
    assert draft_coarse.effective_samples <= 24

    # Gather mode (prime 7 spp): dense stock shrinks gather tile_px
    p_gather = _plan_dispatch(
        provia, provia_cal, pixel_pitch_um=5.76, samples_per_pixel=7, tile_size=1280
    )
    d_gather = _plan_dispatch(
        dense_stock, dense_cal, pixel_pitch_um=5.76, samples_per_pixel=7, tile_size=1280
    )
    assert not p_gather.use_splat and not d_gather.use_splat
    assert d_gather.tile_px < p_gather.tile_px


def test_campbell_macro_field_matches_exact_crystals_and_validates_engine() -> None:
    """Explicit grain_engine='campbell' matches exact crystal mean/variance and rejects invalid."""
    pro400 = load_stock("pro_400h")
    pro400_cal = calibrate_stock_crystals(pro400)

    assert validate_grain_engine("exact") == "exact"
    assert validate_grain_engine("Campbell") == "campbell"
    with pytest.raises(ValueError, match="Unknown grain engine"):
        validate_grain_engine("auto")

    size_px = 96
    dev_arr = mx.ones((size_px, size_px), dtype=mx.float32)
    inh_arr = mx.zeros((size_px, size_px, 3), dtype=mx.float32)
    for exp_val in (0.04, 0.18, 1.44):
        exp_arr = mx.full((size_px, size_px, 3), exp_val, dtype=mx.float32)
        cmy_camp = np.asarray(
            simulate_crystals_and_dye_clouds(
                actinic_exposure=exp_arr,
                dev_activity=dev_arr,
                iodide_inhibition=inh_arr,
                stock=pro400,
                calibrated=pro400_cal,
                origin_x_um=1000.0,
                origin_y_um=1000.0,
                pixel_pitch_um=5.76,
                samples_per_pixel=12,
                seed=20261215,
                grain_engine="campbell",
            ),
            dtype=np.float64,
        )
        cmy_exact = np.asarray(
            simulate_crystals_and_dye_clouds(
                actinic_exposure=exp_arr,
                dev_activity=dev_arr,
                iodide_inhibition=inh_arr,
                stock=pro400,
                calibrated=pro400_cal,
                origin_x_um=1000.0,
                origin_y_um=1000.0,
                pixel_pitch_um=5.76,
                samples_per_pixel=12,
                seed=20261215,
                grain_engine="exact",
            ),
            dtype=np.float64,
        )
        assert np.all(np.isfinite(cmy_camp))
        assert np.all(cmy_camp >= 0.0)
        # Beer-Lambert transmittance-averaged mean OD matches exact crystals
        t_mean_camp = -np.log10(np.mean(np.power(10.0, -cmy_camp), axis=(0, 1)))
        t_mean_exact = -np.log10(np.mean(np.power(10.0, -cmy_exact), axis=(0, 1)))
        assert float(np.max(np.abs(t_mean_camp - t_mean_exact))) < 0.015
        std_ratio = np.std(cmy_camp, axis=(0, 1)) / np.maximum(np.std(cmy_exact, axis=(0, 1)), 1e-6)
        assert np.all((std_ratio > 0.85) & (std_ratio < 1.15))
