"""Physics invariant and integration tests for the Fujichrome E-6 simulation pipeline."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import yaml

from src.benchmark.synthetic_target import write_synthetic_target_tiff
from src.cli import build_parser
from src.cli import main as cli_main
from src.physics.chemistry import (
    VALID_AGITATION_MODES,
    solve_e6_first_developer_chemistry,
)
from src.physics.crystals import calibrate_stock_crystals, simulate_crystals_and_dye_clouds
from src.physics.lightbox import build_lightbox_tables
from src.physics.optics import apply_emulsion_optics
from src.physics.spectral import apply_actinic_spectral_lut, build_spectral_tables
from src.pipeline import DevelopConfig, E6Pipeline
from src.utils.export import save_developed_outputs
from src.utils.raw_loader import load_linear_scene
from src.utils.stocks import default_stocks_dir, list_stock_names, load_stock


def test_stock_datasheets_load() -> None:
    """Ensure Provia 100F and Velvia 50 stock definitions load with expected E-6 metadata."""
    stocks_dir = default_stocks_dir()
    assert stocks_dir.is_dir()
    assert (stocks_dir / "provia_100f.yaml").is_file()

    names = list_stock_names()
    assert "provia_100f" in names
    assert "velvia_50" in names

    provia = load_stock("provia_100f")
    velvia = load_stock("velvia_50")
    assert provia.process == "E-6"
    assert velvia.process == "E-6"
    assert velvia.d_max_target > provia.d_max_target


def test_spectral_tables_preserve_achromatic_neutrality() -> None:
    """Verify neutral gray scene input receives balanced actinic exposure and neutral LUT gray."""
    for stock_key in ("provia_100f", "velvia_50"):
        stock = load_stock(stock_key)
        tables = build_spectral_tables(stock)
        lightbox = build_lightbox_tables(stock)

        white_actinic = np.asarray(
            apply_actinic_spectral_lut(np.ones((1, 1, 3), dtype=np.float32), tables)
        )[0, 0]
        np.testing.assert_allclose(white_actinic, np.ones(3, dtype=np.float32), atol=1e-4)

        # Mid-table diagonal (u_C == u_M == u_Y) must remain close to neutral D65 gray
        mid_rgb = lightbox.cmy_density_lut[20, 20, 20]
        channel_spread = float(np.max(mid_rgb) - np.min(mid_rgb))
        assert channel_spread < 0.025


def test_e6_reversal_monotonicity_and_neutral_midgray() -> None:
    """Verify increasing exposure decreases CMY dye density and increases slide luminance."""
    exposures = [0.004, 0.045, 0.18, 0.90, 4.0]
    strip = np.zeros((64, 64 * len(exposures), 3), dtype=np.float32)
    for idx, val in enumerate(exposures):
        strip[:, idx * 64 : (idx + 1) * 64, :] = val

    res = E6Pipeline.from_stock("provia_100f").develop(
        strip,
        DevelopConfig(stock_name="provia_100f", samples_per_pixel=16),
    )

    zone_densities = []
    zone_srgb_means = []
    for idx in range(len(exposures)):
        x0, x1 = idx * 64 + 16, (idx + 1) * 64 - 16
        d_patch = res.cmy_optical_density[16:48, x0:x1, :]
        s_patch = res.srgb_encoded[16:48, x0:x1, :]
        zone_densities.append(float(np.mean(d_patch)))
        zone_srgb_means.append(np.mean(s_patch, axis=(0, 1)))

    # E-6 direct-positive: higher scene exposure -> lower surviving CMY dye density -> brighter sRGB
    for i in range(len(exposures) - 1):
        assert zone_densities[i] > zone_densities[i + 1]
        assert float(np.mean(zone_srgb_means[i])) < float(np.mean(zone_srgb_means[i + 1]))

    # 18% middle gray (zone 2) should land near perceptual middle gray and stay neutral
    mid_rgb = zone_srgb_means[2]
    assert 0.38 <= float(np.mean(mid_rgb)) <= 0.54
    assert float(np.max(mid_rgb) - np.min(mid_rgb)) < 0.04


def test_velvia_50_exhibits_steeper_contrast_and_higher_saturation_than_provia() -> None:
    """Verify Velvia 50 produces steeper H&D contrast and stronger green-channel separation."""
    scene = np.zeros((64, 192, 3), dtype=np.float32)
    scene[:, 0:64, :] = 0.035
    scene[:, 64:128, :] = 0.72
    scene[:, 128:192, :] = np.array([0.08, 0.32, 0.07], dtype=np.float32)

    provia = E6Pipeline.from_stock("provia_100f").develop(
        scene,
        DevelopConfig(stock_name="provia_100f", samples_per_pixel=16),
    )
    velvia = E6Pipeline.from_stock("velvia_50").develop(
        scene,
        DevelopConfig(stock_name="velvia_50", samples_per_pixel=16),
    )

    p_contrast = float(
        np.mean(provia.cmy_optical_density[16:48, 16:48])
        - np.mean(provia.cmy_optical_density[16:48, 80:112])
    )
    v_contrast = float(
        np.mean(velvia.cmy_optical_density[16:48, 16:48])
        - np.mean(velvia.cmy_optical_density[16:48, 80:112])
    )
    assert v_contrast > p_contrast

    # Foliage green relative chroma (G / (R + B)) should be stronger on Velvia 50
    p_foliage = np.mean(provia.linear_display_rgb[16:48, 144:176], axis=(0, 1))
    v_foliage = np.mean(velvia.linear_display_rgb[16:48, 144:176], axis=(0, 1))
    p_purity = float(p_foliage[1] / (p_foliage[0] + p_foliage[2] + 1e-6))
    v_purity = float(v_foliage[1] / (v_foliage[0] + v_foliage[2] + 1e-6))
    assert v_purity > p_purity


def test_chemistry_uniform_midgray_equilibrium_is_unity() -> None:
    """Verify uniform 18% neutral gray hits exact dev_activity=1.0 and zero net IIE cast."""
    for stock_key in ("provia_100f", "velvia_50"):
        pipeline = E6Pipeline.from_stock(stock_key)
        stock = pipeline.stock
        calibrated = pipeline.calibrated_crystals

        mid_exp = mx.full((32, 32, 3), 0.18, dtype=mx.float32)
        dev_mid, inh_mid = solve_e6_first_developer_chemistry(
            mid_exp, stock, calibrated.base_sensitivities_rgb, pixel_pitch_um=6.0
        )
        np.testing.assert_allclose(np.asarray(dev_mid), 1.0, atol=1e-3)
        assert float(np.max(np.abs(np.asarray(inh_mid)))) < 1e-4

        # Deep shadows must stay below the 1.25 upper clamp so Mackie-line headroom is preserved.
        shadow_exp = mx.full((32, 32, 3), 0.0225, dtype=mx.float32)
        dev_shadow, _ = solve_e6_first_developer_chemistry(
            shadow_exp, stock, calibrated.base_sensitivities_rgb, pixel_pitch_um=6.0
        )
        assert 1.02 < float(np.mean(np.asarray(dev_shadow))) < 1.22


def test_provia_100f_slide_contrast_and_clean_highlights() -> None:
    """Verify Provia 100F has genuine E-6 slide contrast, clean highlights, and true midgray."""
    stops_ev = (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
    wedge = np.zeros((64, 64 * len(stops_ev), 3), dtype=np.float32)
    for idx, ev in enumerate(stops_ev):
        wedge[:, idx * 64 : (idx + 1) * 64, :] = 0.18 * (2.0**ev)

    provia = E6Pipeline.from_stock("provia_100f").develop(
        wedge, DevelopConfig(stock_name="provia_100f", samples_per_pixel=16)
    )
    velvia = E6Pipeline.from_stock("velvia_50").develop(
        wedge, DevelopConfig(stock_name="velvia_50", samples_per_pixel=16)
    )

    def _patch_metrics(res) -> tuple[list[float], list[float], list[np.ndarray]]:
        densities: list[float] = []
        lumas: list[float] = []
        srgb_means: list[np.ndarray] = []
        for idx in range(len(stops_ev)):
            x0, x1 = idx * 64 + 16, (idx + 1) * 64 - 16
            densities.append(float(np.mean(res.cmy_optical_density[16:48, x0:x1, :])))
            lin = np.mean(res.linear_display_rgb[16:48, x0:x1, :], axis=(0, 1))
            lumas.append(float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]))
            srgb_means.append(np.mean(res.srgb_encoded[16:48, x0:x1, :], axis=(0, 1)))
        return densities, lumas, srgb_means

    p_d, p_y, p_srgb = _patch_metrics(provia)
    v_d, _, _ = _patch_metrics(velvia)

    log10_2ev = 2.0 * np.log10(2.0)
    p_gamma_mid = (p_d[1] - p_d[3]) / log10_2ev
    v_gamma_mid = (v_d[1] - v_d[3]) / log10_2ev
    p_eff_contrast = (np.log10(p_y[3]) - np.log10(p_y[1])) / log10_2ev

    # Provia 100F must have real slide gamma (~1.6-1.8), strictly below Velvia 50 and >1.0 linear
    assert 1.50 <= p_gamma_mid < v_gamma_mid
    assert p_eff_contrast > 1.25

    # Calibrated 18% middle gray (index 2) and clean bright highlights (indices 4 & 5)
    assert abs(p_d[2] - 0.72) < 0.05
    assert float(np.max(p_srgb[2]) - np.min(p_srgb[2])) < 0.025
    assert float(np.mean(p_srgb[4])) > 0.82
    assert p_d[5] < 0.04


def test_end_to_end_synthetic_target_and_cli(tmp_path: Path) -> None:
    """Verify full file pipeline and CLI write 16-bit TIFF, JPEG, and Grain Microscope PNG."""
    target = write_synthetic_target_tiff(tmp_path / "target.tif", width=360, height=240)
    scene = load_linear_scene(target)
    result = E6Pipeline.from_stock("provia_100f").develop(
        scene.linear_rec2020,
        config=DevelopConfig(
            stock_name="provia_100f",
            samples_per_pixel=4,
            render_microscope=True,
            microscope_size_px=128,
        ),
        input_color_space="rec2020",
    )
    written = save_developed_outputs(result, output_dir=tmp_path / "out", stem=target.stem)
    assert len(written) == 3
    assert all(p.is_file() for p in written)
    assert result.microscope_srgb is not None
    assert result.microscope_srgb.shape == (128, 128, 3)
    assert float(np.std(result.microscope_srgb)) > 0.015

    assert cli_main(["stocks"]) == 0


def test_tiled_optics_avoids_bluestein_oom_and_seams_above_4096px() -> None:
    """Ensure >4096-px frames stay in Stockham FFT tiles with seamless energy conservation."""
    stock = load_stock("provia_100f")
    # Width 4400 exceeds MLX's 4096-point Stockham FFT limit and spans multiple overlap-save tiles.
    uniform = mx.ones((256, 4400, 3), dtype=mx.float32) * 0.42
    mx.eval(uniform)
    mx.clear_cache()
    mx.reset_peak_memory()

    filtered_uniform = apply_emulsion_optics(uniform, stock.optics, pixel_pitch_um=5.76)
    peak_bytes = mx.get_peak_memory()
    out_np = np.asarray(filtered_uniform)

    # Bluestein chirp-Z on >4096 px would use several GiB; tiled Stockham stays <256 MiB.
    assert peak_bytes < 256 * 1024 * 1024
    np.testing.assert_allclose(out_np, 0.42, atol=1e-5)

    # Smooth horizontal gradient across tile boundaries must have no step discontinuity at seams.
    ramp_x = np.linspace(0.05, 0.95, 4400, dtype=np.float32)[None, :, None]
    ramp = mx.array(np.broadcast_to(ramp_x, (128, 4400, 3)).copy())
    mx.eval(ramp)
    filtered_ramp = np.asarray(apply_emulsion_optics(ramp, stock.optics, pixel_pitch_um=5.76))
    dx = np.abs(np.diff(filtered_ramp[64, :, 0]))
    assert float(np.max(dx)) < 0.002


def test_sequential_multi_stock_microscope_releases_metal_cache(tmp_path: Path) -> None:
    """Verify batch CLI `--stock all --microscope` develops all combinations and frees GPU cache."""
    in_dir = tmp_path / "samples"
    out_dir = tmp_path / "output"
    write_synthetic_target_tiff(in_dir / "frame_a.tif", width=320, height=240)
    write_synthetic_target_tiff(in_dir / "frame_b.tif", width=320, height=240)

    rc = cli_main(
        [
            "develop",
            str(in_dir),
            "--out",
            str(out_dir),
            "--stock",
            "all",
            "--microscope",
            "--samples",
            "4",
        ]
    )
    assert rc == 0
    # 2 input frames x 2 stocks x 3 artifacts (.tif, .jpg, _microscope.png) = 12 files
    assert len(list(out_dir.iterdir())) == 12
    assert mx.get_cache_memory() == 0


def test_photon_threshold_wires_through_crystals_and_chemistry() -> None:
    """Verify stock.crystals.photon_threshold controls both Metal crystals and chemistry."""
    base = load_stock("provia_100f")
    low_t = replace(base, crystals=replace(base.crystals, photon_threshold=2))
    high_t = replace(base, crystals=replace(base.crystals, photon_threshold=7))

    cal_low = calibrate_stock_crystals(low_t)
    cal_high = calibrate_stock_crystals(high_t)

    # Both thresholds must keep Stage 3 uniform 18% mid-gray chemistry at exact unity
    mid_exp = mx.full((24, 24, 3), 0.18, dtype=mx.float32)
    for stock_var, cal_var in ((low_t, cal_low), (high_t, cal_high)):
        dev_mid, inh_mid = solve_e6_first_developer_chemistry(
            mid_exp, stock_var, cal_var.base_sensitivities_rgb, pixel_pitch_um=6.0
        )
        np.testing.assert_allclose(np.asarray(dev_mid), 1.0, atol=1e-3)
        assert float(np.max(np.abs(np.asarray(inh_mid)))) < 1e-4

    # Higher photon threshold produces a steeper Poisson latent-image transition (-1 EV to +1 EV)
    def _midscale_density_drop(stock_var, cal_var) -> float:
        strip = np.empty((48, 96, 3), dtype=np.float32)
        strip[:, :48, :] = 0.09  # -1 EV
        strip[:, 48:, :] = 0.36  # +1 EV
        cmy = simulate_crystals_and_dye_clouds(
            actinic_exposure=mx.array(strip),
            dev_activity=mx.ones((48, 96), dtype=mx.float32),
            iodide_inhibition=mx.zeros((48, 96, 3), dtype=mx.float32),
            stock=stock_var,
            calibrated=cal_var,
            origin_x_um=3000.0,
            origin_y_um=3000.0,
            pixel_pitch_um=5.76,
            samples_per_pixel=8,
            seed=999,
        )
        cmy_np = np.asarray(cmy)
        return float(np.mean(cmy_np[8:40, 8:40]) - np.mean(cmy_np[8:40, 56:88]))

    drop_low = _midscale_density_drop(low_t, cal_low)
    drop_high = _midscale_density_drop(high_t, cal_high)
    assert drop_high > drop_low + 0.08


def test_poisson_cell_counts_preserve_shadow_grain_variance() -> None:
    """Verify true spatial Poisson counts retain authentic macro-scale grain variance at E=0."""
    pipeline = E6Pipeline.from_stock("provia_100f")
    stock = pipeline.stock
    calibrated = pipeline.calibrated_crystals
    # At E=0 (100% crystal survival), fixed-count cells would eliminate cell-to-cell count noise,
    # whereas Poisson(lambda) counts produce measurable block-averaged density variance.
    zeros = mx.zeros((192, 192, 3), dtype=mx.float32)
    cmy = np.asarray(
        simulate_crystals_and_dye_clouds(
            actinic_exposure=zeros,
            dev_activity=mx.ones((192, 192), dtype=mx.float32),
            iodide_inhibition=mx.zeros((192, 192, 3), dtype=mx.float32),
            stock=stock,
            calibrated=calibrated,
            origin_x_um=2000.0,
            origin_y_um=2000.0,
            pixel_pitch_um=1.0,
            samples_per_pixel=4,
            seed=2026,
        )
    )
    # Average over 16x16 um blocks (~140 cells each) to isolate Poisson count variance
    blocks = cmy.reshape(12, 16, 12, 16, 3).mean(axis=(1, 3))
    block_std = float(np.mean(np.std(blocks, axis=(0, 1))))
    assert 0.025 < block_std < 0.25


def test_e6_darkroom_controls_cli_validation_and_yaml_cleanup() -> None:
    """Verify --push/--agitation validation, mid-gray invariance, and dead YAML key removal."""
    parser = build_parser()
    parsed = parser.parse_args(
        ["develop", "samples/", "--push", "+1.0", "--agitation", "stand", "--stock", "provia_100f"]
    )
    assert parsed.push == 1.0
    assert parsed.agitation == "stand"

    with pytest.raises(SystemExit):
        parser.parse_args(["develop", "samples/", "--push", "3.0"])
    with pytest.raises(SystemExit):
        parser.parse_args(["develop", "samples/", "--push", "-1.5"])

    # Every agitation mode must keep uniform 18% neutral gray anchored at dev_activity == 1.0
    pipeline = E6Pipeline.from_stock("provia_100f")
    stock = pipeline.stock
    calibrated = pipeline.calibrated_crystals
    mid_exp = mx.full((24, 24, 3), 0.18, dtype=mx.float32)
    for mode in VALID_AGITATION_MODES:
        dev_mid, inh_mid = solve_e6_first_developer_chemistry(
            mid_exp,
            stock,
            calibrated.base_sensitivities_rgb,
            pixel_pitch_um=6.0,
            agitation=mode,
        )
        np.testing.assert_allclose(np.asarray(dev_mid), 1.0, atol=1e-3)
        assert float(np.max(np.abs(np.asarray(inh_mid)))) < 1e-4

    # +1 stop push must restore a -1 EV (0.09) neutral gray patch back to nominal mid-gray density
    underexposed = np.full((48, 48, 3), 0.09, dtype=np.float32)
    pushed = E6Pipeline.from_stock("provia_100f").develop(
        underexposed,
        DevelopConfig(stock_name="provia_100f", push_stops=1.0, samples_per_pixel=8),
    )
    mid_cmy = np.mean(pushed.cmy_optical_density[12:36, 12:36, :], axis=(0, 1))
    assert abs(float(np.mean(mid_cmy)) - 0.72) < 0.05
    mid_srgb = np.mean(pushed.srgb_encoded[12:36, 12:36, :], axis=(0, 1))
    assert float(np.max(mid_srgb) - np.min(mid_srgb)) < 0.025

    # Dead display_gamma_adaptation key must no longer exist in stock YAML files
    stocks_dir = default_stocks_dir()
    for stock_key in ("provia_100f", "velvia_50"):
        raw = yaml.safe_load((stocks_dir / f"{stock_key}.yaml").read_text(encoding="utf-8"))
        assert "display_gamma_adaptation" not in raw.get("lightbox", {})
