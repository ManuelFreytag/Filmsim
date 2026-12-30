"""Physics invariant and integration tests for the Fujichrome E-6 simulation pipeline."""

from __future__ import annotations

import math
import os
from dataclasses import replace
from importlib.metadata import version as dist_version
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import yaml

from src import __version__
from src.benchmark.specs import default_benchmarks_dir
from src.benchmark.synthetic_target import write_synthetic_target_tiff
from src.cli import build_parser
from src.cli import main as cli_main
from src.physics.chemistry import (
    VALID_AGITATION_MODES,
    _diffuse_field_2d,
    _discrete_gaussian_kernel_1d,
    solve_developer_chemistry,
)
from src.physics.crystals import (
    _LN10,
    _U_MIN,
    _build_poisson_cdf_tables,
    _ein_cut,
    calibrate_stock_crystals,
    simulate_crystals_and_dye_clouds,
)
from src.physics.optics import apply_emulsion_optics
from src.physics.readout import (
    apply_cmy_spectral_lut,
    build_readout_tables,
    validate_readout_mode,
)
from src.physics.spectral import (
    apply_actinic_spectral_lut,
    build_spectral_tables,
)
from src.pipeline import DevelopConfig, FilmPipeline, _upsampler_cache_token
from src.utils.colorimetry import (
    DISPLAY_P3_TO_XYZ_D65,
    SRGB_TO_XYZ_D65,
    XYZ_D65_TO_DISPLAY_P3,
)
from src.utils.export import linear_to_srgb, save_developed_outputs
from src.utils.raw_loader import load_linear_scene
from src.utils.stocks import default_stocks_dir, list_stock_names, load_stock


def test_spectral_tables_preserve_achromatic_neutrality() -> None:
    """Verify neutral gray scene input receives balanced actinic exposure and neutral LUT gray."""
    for stock_key in ("provia_100f", "velvia_100", "velvia_50"):
        stock = load_stock(stock_key)
        tables = build_spectral_tables(stock)
        lightbox = build_readout_tables(stock)

        white_actinic = np.asarray(
            apply_actinic_spectral_lut(np.ones((1, 1, 3), dtype=np.float32), tables)
        )[0, 0]
        np.testing.assert_allclose(white_actinic, np.ones(3, dtype=np.float32), atol=1e-4)

        # Mid-table diagonal (u_C == u_M == u_Y) must remain close to neutral D65 gray
        mid_idx = lightbox.cmy_density_lut.shape[0] // 3
        mid_rgb = lightbox.cmy_density_lut[mid_idx, mid_idx, mid_idx]
        channel_spread = float(np.max(mid_rgb) - np.min(mid_rgb))
        assert channel_spread < 0.025


def test_e6_reversal_monotonicity_and_neutral_midgray() -> None:
    """Verify increasing exposure decreases CMY dye density and increases slide luminance."""
    exposures = [0.004, 0.045, 0.18, 0.90, 4.0]
    strip = np.zeros((64, 64 * len(exposures), 3), dtype=np.float32)
    for idx, val in enumerate(exposures):
        strip[:, idx * 64 : (idx + 1) * 64, :] = val

    res = FilmPipeline.from_stock("provia_100f").develop(
        strip,
        DevelopConfig(samples_per_pixel=16),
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
    """Verify Velvia 50 produces steeper H&D contrast and stronger red-channel separation."""
    scene = np.zeros((64, 192, 3), dtype=np.float32)
    scene[:, 0:64, :] = 0.035
    scene[:, 64:128, :] = 0.72
    scene[:, 128:192, :] = np.array([0.32, 0.08, 0.07], dtype=np.float32)

    provia = FilmPipeline.from_stock("provia_100f").develop(
        scene,
        DevelopConfig(samples_per_pixel=16),
    )
    velvia = FilmPipeline.from_stock("velvia_50").develop(
        scene,
        DevelopConfig(samples_per_pixel=16),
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

    # Vivid crimson/red relative purity (R / (G + B)) should be stronger on Velvia 50
    p_crimson = np.mean(provia.linear_display_rgb[16:48, 144:176], axis=(0, 1))
    v_crimson = np.mean(velvia.linear_display_rgb[16:48, 144:176], axis=(0, 1))
    p_purity = float(p_crimson[0] / (p_crimson[1] + p_crimson[2] + 1e-6))
    v_purity = float(v_crimson[0] / (v_crimson[1] + v_crimson[2] + 1e-6))
    assert v_purity > p_purity


def test_chemistry_uniform_midgray_equilibrium_is_unity() -> None:
    """Verify uniform 18% neutral gray hits exact dev_activity=1.0 and zero net IIE cast."""
    for stock_key in ("provia_100f", "velvia_100", "velvia_50"):
        pipeline = FilmPipeline.from_stock(stock_key)
        stock = pipeline.stock
        calibrated = pipeline.calibrated_crystals

        mid_exp = mx.full((32, 32, 3), 0.18, dtype=mx.float32)
        dev_mid, inh_mid = solve_developer_chemistry(
            mid_exp,
            stock=stock,
            base_sensitivities_rgb=calibrated.base_sensitivities_rgb,
            pixel_pitch_um=6.0,
        )
        np.testing.assert_allclose(np.asarray(dev_mid), 1.0, atol=1e-3)
        assert float(np.max(np.abs(np.asarray(inh_mid)))) < 1e-4

        # Deep shadows must stay below the 1.25 upper clamp so Mackie-line headroom is preserved.
        shadow_exp = mx.full((32, 32, 3), 0.0225, dtype=mx.float32)
        dev_shadow, _ = solve_developer_chemistry(
            shadow_exp,
            stock=stock,
            base_sensitivities_rgb=calibrated.base_sensitivities_rgb,
            pixel_pitch_um=6.0,
        )
        assert 1.02 < float(np.mean(np.asarray(dev_shadow))) < 1.25


def test_provia_100f_slide_contrast_and_clean_highlights() -> None:
    """Verify Provia 100F has genuine E-6 slide contrast, clean highlights, and true midgray."""
    stops_ev = (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
    wedge = np.zeros((64, 64 * len(stops_ev), 3), dtype=np.float32)
    for idx, ev in enumerate(stops_ev):
        wedge[:, idx * 64 : (idx + 1) * 64, :] = 0.18 * (2.0**ev)

    provia = FilmPipeline.from_stock("provia_100f").develop(
        wedge, DevelopConfig(samples_per_pixel=16)
    )
    velvia = FilmPipeline.from_stock("velvia_50").develop(
        wedge, DevelopConfig(samples_per_pixel=16)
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
    p_eff_contrast = (np.log10(p_y[3]) - np.log10(p_y[1])) / log10_2ev

    # Provia 100F must have real slide gamma (>1.0 linear), while Velvia 50 is steeper into shadows
    assert p_gamma_mid >= 1.30
    assert p_eff_contrast > 1.20
    assert (v_d[0] - v_d[2]) > (p_d[0] - p_d[2])
    assert (v_d[0] - v_d[4]) > (p_d[0] - p_d[4])

    # Calibrated 18% middle gray (index 2) and clean bright highlights (indices 4 & 5)
    assert abs(p_d[2] - 0.72) < 0.05
    assert float(np.max(p_srgb[2]) - np.min(p_srgb[2])) < 0.025
    assert float(np.mean(p_srgb[4])) > 0.82
    assert p_d[5] < 0.04


def test_end_to_end_synthetic_target_and_cli(tmp_path: Path) -> None:
    """Verify full file pipeline writes JPEG by default and optional 16-bit TIFF when requested."""
    target = write_synthetic_target_tiff(tmp_path / "target.tif", width=360, height=240)
    scene = load_linear_scene(target)
    result = FilmPipeline.from_stock("provia_100f").develop(
        scene.linear_rec2020,
        config=DevelopConfig(
            samples_per_pixel=4,
            render_microscope=True,
            microscope_size_px=128,
        ),
        input_color_space="rec2020",
    )
    for fmt, expected_suffixes in (
        ("jpg", {".jpg", ".png"}),
        ("tiff", {".tif", ".png"}),
        ("both", {".tif", ".jpg", ".png"}),
    ):
        written = save_developed_outputs(
            result, output_dir=tmp_path / f"out_{fmt}", stem=target.stem, export_format=fmt
        )
        assert {p.suffix for p in written} == expected_suffixes
        assert all(p.is_file() for p in written)
    with pytest.raises(ValueError, match="Unknown export format"):
        save_developed_outputs(result, output_dir=tmp_path / "bad", stem="x", export_format="png")  # type: ignore[arg-type]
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
    # 2 input frames x all bundled stocks x 2 default artifacts (.jpg, _microscope.png)
    written_files = list(out_dir.iterdir())
    assert len(written_files) == 2 * len(list_stock_names()) * 2
    assert not any(p.suffix == ".tif" for p in written_files)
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
        dev_mid, inh_mid = solve_developer_chemistry(
            mid_exp,
            stock=stock_var,
            base_sensitivities_rgb=cal_var.base_sensitivities_rgb,
            pixel_pitch_um=6.0,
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
    assert drop_high > drop_low + 0.04


def test_poisson_cell_counts_preserve_shadow_grain_variance() -> None:
    """Verify true spatial Poisson counts retain authentic macro-scale grain variance at E=0."""
    pipeline = FilmPipeline.from_stock("provia_100f")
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
    pipeline = FilmPipeline.from_stock("provia_100f")
    stock = pipeline.stock
    calibrated = pipeline.calibrated_crystals
    mid_exp = mx.full((24, 24, 3), 0.18, dtype=mx.float32)
    for mode in VALID_AGITATION_MODES:
        dev_mid, inh_mid = solve_developer_chemistry(
            mid_exp,
            stock=stock,
            base_sensitivities_rgb=calibrated.base_sensitivities_rgb,
            pixel_pitch_um=6.0,
            agitation=mode,
        )
        np.testing.assert_allclose(np.asarray(dev_mid), 1.0, atol=1e-3)
        assert float(np.max(np.abs(np.asarray(inh_mid)))) < 1e-4

    # +1 stop push must restore a -1 EV (0.09) neutral gray patch back to nominal mid-gray density
    underexposed = np.full((48, 48, 3), 0.09, dtype=np.float32)
    pushed = FilmPipeline.from_stock("provia_100f").develop(
        underexposed,
        DevelopConfig(push_stops=1.0, samples_per_pixel=8),
    )
    mid_cmy = np.mean(pushed.cmy_optical_density[12:36, 12:36, :], axis=(0, 1))
    assert abs(float(np.mean(mid_cmy)) - 0.72) < 0.05
    mid_srgb = np.mean(pushed.srgb_encoded[12:36, 12:36, :], axis=(0, 1))
    assert float(np.max(mid_srgb) - np.min(mid_srgb)) < 0.025

    # Dead display_gamma_adaptation key must no longer exist in stock YAML files
    stocks_dir = default_stocks_dir()
    for stock_key in ("provia_100f", "velvia_100", "velvia_50"):
        raw = yaml.safe_load((stocks_dir / f"{stock_key}.yaml").read_text(encoding="utf-8"))
        assert "display_gamma_adaptation" not in raw.get("viewing", {})


# Exact 10%-to-90% transition width of a unit-sigma Gaussian CDF: 2 * Phi^-1(0.90)
_GAUSSIAN_10_TO_90_SIGMA_RATIO = 2.56310313


def _measure_step_transition_width_um(profile_1d: np.ndarray, pixel_pitch_um: float) -> float:
    """Measure interpolated 10%-90% transition width (um) across a 1D step profile."""
    sample_count = profile_1d.size
    edge_band = max(4, sample_count // 8)
    left_value = float(np.mean(profile_1d[:edge_band]))
    right_value = float(np.mean(profile_1d[-edge_band:]))
    normalized = (profile_1d.astype(np.float64) - left_value) / (right_value - left_value)

    def _crossing(level: float) -> float:
        crossing_idx = int(np.argmax(normalized >= level))
        if crossing_idx == 0:
            return 0.0
        prev_value = float(normalized[crossing_idx - 1])
        next_value = float(normalized[crossing_idx])
        fraction = (
            (level - prev_value) / (next_value - prev_value)
            if abs(next_value - prev_value) > 1e-12
            else 0.0
        )
        return (crossing_idx - 1) + fraction

    return (_crossing(0.90) - _crossing(0.10)) * pixel_pitch_um


def test_chemistry_discrete_gaussian_variance_and_pure_diffusion_accuracy() -> None:
    """Verify Lindeberg discrete-Gaussian variance and pure diffusion match target sigma."""
    for sigma_px in (0.15, 0.5, 1.0, 2.5):
        kernel = _discrete_gaussian_kernel_1d(sigma_px)
        radius = (kernel.size - 1) // 2
        offsets = np.arange(-radius, radius + 1, dtype=np.float64)
        assert abs(float(np.sum(kernel)) - 1.0) < 1e-6
        assert float(np.min(kernel)) >= 0.0
        np.testing.assert_allclose(kernel, kernel[::-1], atol=1e-7)
        variance = float(np.sum((offsets**2) * kernel.astype(np.float64)))
        assert abs(variance - sigma_px**2) / (sigma_px**2) < 0.01

    target_sigma_um = 85.0
    steps = 36
    physical_width_um = 1536.0
    for pitch_um in (3.0, 5.77, 18.0):
        width_px = int(round(physical_width_um / pitch_um))
        width_px += width_px % 2
        height_px = 16
        step_image = np.zeros((height_px, width_px), dtype=np.float32)
        step_image[:, width_px // 2 :] = 1.0

        sigma_step_px = (target_sigma_um / math.sqrt(float(steps))) / pitch_um
        kernel_weights = mx.array(_discrete_gaussian_kernel_1d(sigma_step_px))

        field = mx.array(step_image)
        for _ in range(steps):
            field = _diffuse_field_2d(field, kernel_weights)
        mx.eval(field)
        profile = np.asarray(field)[height_px // 2]
        measured_sigma_um = (
            _measure_step_transition_width_um(profile, pitch_um) / _GAUSSIAN_10_TO_90_SIGMA_RATIO
        )
        assert abs(measured_sigma_um - target_sigma_um) / target_sigma_um < 0.025


def test_chemistry_diffusion_resolution_invariance() -> None:
    """Verify Stage 3 developer diffusion length is resolution-invariant in micrometers."""
    pipeline = FilmPipeline.from_stock("provia_100f")
    stock = pipeline.stock
    base_sensitivities = pipeline.calibrated_crystals.base_sensitivities_rgb

    physical_width_um = 1536.0
    widths_um: list[float] = []
    for pitch_um in (3.0, 5.77, 9.0, 18.0):
        width_px = int(round(physical_width_um / pitch_um))
        width_px += width_px % 2
        height_px = max(64, int(round(192.0 / pitch_um)))
        scene = np.full((height_px, width_px, 3), 0.04, dtype=np.float32)
        scene[:, width_px // 2 :, :] = 0.72

        developer_activity, _ = solve_developer_chemistry(
            mx.array(scene),
            stock=stock,
            base_sensitivities_rgb=base_sensitivities,
            pixel_pitch_um=pitch_um,
            agitation="rotary",
        )
        profile = np.asarray(developer_activity)[height_px // 2]
        transition_width_um = _measure_step_transition_width_um(profile, pitch_um)
        widths_um.append(transition_width_um)
        implied_sigma_um = transition_width_um / _GAUSSIAN_10_TO_90_SIGMA_RATIO
        assert 48.0 < implied_sigma_um < 66.0

    relative_spread = (max(widths_um) - min(widths_um)) / float(np.mean(widths_um))
    assert relative_spread < 0.03

    # Odd dimensions preserve exact output shape and uniform 18% mid-gray unity
    odd_midgray = mx.full((65, 257, 3), 0.18, dtype=mx.float32)
    dev_odd, inh_odd = solve_developer_chemistry(
        odd_midgray,
        stock=stock,
        base_sensitivities_rgb=base_sensitivities,
        pixel_pitch_um=5.77,
    )
    assert dev_odd.shape == (65, 257)
    assert inh_odd.shape == (65, 257, 3)
    np.testing.assert_allclose(np.asarray(dev_odd), 1.0, atol=1e-3)
    assert float(np.max(np.abs(np.asarray(inh_odd)))) < 1e-4


def test_chemistry_diffusion_radius_responds_to_stock_agitation_and_push() -> None:
    """Verify stock diffusion radius, agitation, and push modulate physical diffusion length."""
    pipeline = FilmPipeline.from_stock("provia_100f")
    stock = pipeline.stock
    base_sensitivities = pipeline.calibrated_crystals.base_sensitivities_rgb
    pitch_um = 5.77
    height_px, width_px = 64, 266

    luminance_step = np.full((height_px, width_px, 3), 0.04, dtype=np.float32)
    luminance_step[:, width_px // 2 :, :] = 0.72
    luminance_step_mx = mx.array(luminance_step)

    # 1. Scaling stock.chemistry.developer_diffusion_um scales measured transition width
    stock_short = replace(stock, chemistry=replace(stock.chemistry, developer_diffusion_um=45.0))
    stock_long = replace(stock, chemistry=replace(stock.chemistry, developer_diffusion_um=90.0))
    dev_short, _ = solve_developer_chemistry(
        luminance_step_mx,
        stock=stock_short,
        base_sensitivities_rgb=base_sensitivities,
        pixel_pitch_um=pitch_um,
    )
    dev_long, _ = solve_developer_chemistry(
        luminance_step_mx,
        stock=stock_long,
        base_sensitivities_rgb=base_sensitivities,
        pixel_pitch_um=pitch_um,
    )
    short_width_um = _measure_step_transition_width_um(
        np.asarray(dev_short)[height_px // 2], pitch_um
    )
    long_width_um = _measure_step_transition_width_um(
        np.asarray(dev_long)[height_px // 2], pitch_um
    )
    assert 1.70 <= (long_width_um / short_width_um) <= 2.30

    # 2. Agitation regimes strictly widen lateral diffusion: stand > intermittent > rotary
    agitation_widths_um: dict[str, float] = {}
    for mode in VALID_AGITATION_MODES:
        dev_agitation, _ = solve_developer_chemistry(
            luminance_step_mx,
            stock=stock,
            base_sensitivities_rgb=base_sensitivities,
            pixel_pitch_um=pitch_um,
            agitation=mode,
        )
        agitation_widths_um[mode] = _measure_step_transition_width_um(
            np.asarray(dev_agitation)[height_px // 2], pitch_um
        )
    assert agitation_widths_um["stand"] > agitation_widths_um["intermittent"] + 10.0
    assert agitation_widths_um["intermittent"] > agitation_widths_um["rotary"] + 10.0

    # 3. Push processing widens iodide-inhibition diffusion horizon with sqrt(dev_time_factor)
    red_green_step = np.empty((height_px, width_px, 3), dtype=np.float32)
    red_green_step[:, : width_px // 2, :] = np.array([0.75, 0.04, 0.04], dtype=np.float32)
    red_green_step[:, width_px // 2 :, :] = np.array([0.04, 0.75, 0.04], dtype=np.float32)
    red_green_step_mx = mx.array(red_green_step)

    push_widths_um: list[float] = []
    for push in (-1.0, 0.0, 1.0, 2.0):
        _, inh_push = solve_developer_chemistry(
            red_green_step_mx,
            stock=stock,
            base_sensitivities_rgb=base_sensitivities,
            pixel_pitch_um=pitch_um,
            push_stops=push,
        )
        inh_profile = np.asarray(inh_push)[height_px // 2, :, 1]
        push_widths_um.append(_measure_step_transition_width_um(inh_profile, pitch_um))
    assert push_widths_um[0] < push_widths_um[1] < push_widths_um[2] < push_widths_um[3]


def test_chemistry_zero_diffusion_and_tiny_patch_safety() -> None:
    """Verify zero diffusion and sub-kernel tiny patches remain stable and mid-gray invariant."""
    pipeline = FilmPipeline.from_stock("provia_100f")
    stock = pipeline.stock
    base_sensitivities = pipeline.calibrated_crystals.base_sensitivities_rgb

    stock_no_diffusion = replace(
        stock, chemistry=replace(stock.chemistry, developer_diffusion_um=0.0)
    )
    midgray_exposure = mx.full((32, 32, 3), 0.18, dtype=mx.float32)
    dev_midgray, inh_midgray = solve_developer_chemistry(
        midgray_exposure,
        stock=stock_no_diffusion,
        base_sensitivities_rgb=base_sensitivities,
        pixel_pitch_um=5.77,
    )
    np.testing.assert_allclose(np.asarray(dev_midgray), 1.0, atol=1e-3)
    assert float(np.max(np.abs(np.asarray(inh_midgray)))) < 1e-4

    step_exposure = np.full((32, 64, 3), 0.04, dtype=np.float32)
    step_exposure[:, 32:, :] = 0.72
    dev_step, _ = solve_developer_chemistry(
        mx.array(step_exposure),
        stock=stock_no_diffusion,
        base_sensitivities_rgb=base_sensitivities,
        pixel_pitch_um=5.77,
    )
    row = np.asarray(dev_step)[16]
    assert np.all(np.isfinite(row))
    # Zero lateral diffusion preserves an exact piecewise-constant step across the seam
    np.testing.assert_allclose(row[:32], row[0], atol=1e-5)
    np.testing.assert_allclose(row[32:], row[-1], atol=1e-5)
    assert row[0] > row[-1] + 0.05

    # Tiny patches where kernel radius exceeds grid size or triggers equilibrium mean collapse
    tiny_midgray = mx.full((8, 8, 3), 0.18, dtype=mx.float32)
    for pitch_um in (1.0, 0.14):
        dev_tiny, inh_tiny = solve_developer_chemistry(
            tiny_midgray,
            stock=stock,
            base_sensitivities_rgb=base_sensitivities,
            pixel_pitch_um=pitch_um,
        )
        np.testing.assert_allclose(np.asarray(dev_tiny), 1.0, atol=1e-3)
        assert float(np.max(np.abs(np.asarray(inh_tiny)))) < 1e-4


def test_crystals_ein_cut_and_analytical_calibration() -> None:
    """Verify Ein_cut quadrature, LUT round-trip accuracy, and deterministic calibration."""
    u_nodes = np.linspace(_U_MIN, 1.0, 4096, dtype=np.float64)
    prev_val = 0.0
    for x in (1e-4, 0.05, 0.5, 1.0, 2.5, 5.0):
        val = _ein_cut(x)
        assert val > prev_val
        prev_val = val
        integrand = (1.0 - np.exp(-x * u_nodes)) / u_nodes
        ref_quad = float(np.trapezoid(integrand, u_nodes))
        assert abs(val - ref_quad) < 1e-7

    # Small-x asymptotics: Ein_cut(x) -> (1 - U_MIN) * x
    assert abs(_ein_cut(1e-5) / ((1.0 - _U_MIN) * 1e-5) - 1.0) < 1e-4

    for stock_key in ("provia_100f", "velvia_50"):
        stock = load_stock(stock_key)
        cal_a = calibrate_stock_crystals(stock)
        cal_b = calibrate_stock_crystals(stock)
        assert cal_a.dye_weights_rgb == cal_b.dye_weights_rgb
        assert cal_a.base_sensitivities_rgb == cal_b.base_sensitivities_rgb
        assert all(math.isfinite(w) and w > 0.0 for w in cal_a.dye_weights_rgb)
        assert all(math.isfinite(s) and s > 0.0 for s in cal_a.base_sensitivities_rgb)

        # Verify 128-bin Ein_cut^-1 LUT round-trips to < 1e-4 OD across [0, y_max]
        lut = np.asarray(cal_a.ein_inv_lut_mx, dtype=np.float64)
        inv_step = (lut.size - 1) / cal_a.ein_inv_y_max
        for frac in np.linspace(0.05, 0.99, 25):
            y_val = float(frac * cal_a.ein_inv_y_max)
            t = y_val * inv_step
            idx = min(int(t), lut.size - 2)
            amp = lut[idx] + (t - idx) * (lut[idx + 1] - lut[idx])
            y_recovered = _ein_cut(_LN10 * amp)
            assert abs(y_recovered - y_val) / _LN10 < 1e-4


def test_crystals_density_and_neutral_invariance_across_scales_and_samples() -> None:
    """Verify Stage 4 transmittance density and neutral balance stay invariant across scales."""
    macro_configs = (
        ("apsc_12spp", 3.77, 12, 64),
        ("35mm_4spp", 5.77, 4, 64),
        ("35mm_12spp", 5.77, 12, 64),
        ("35mm_32spp", 5.77, 32, 64),
        ("645_12spp", 8.97, 12, 64),
        ("preview_18um", 18.0, 12, 64),
        ("sparse_750um_gather", 750.0, 8, 48),
        ("prime_7spp_gather", 5.77, 7, 48),
    )

    for stock_key in ("provia_100f", "velvia_100", "velvia_50"):
        pipeline = FilmPipeline.from_stock(stock_key)
        stock = pipeline.stock
        cal = pipeline.calibrated_crystals
        target_dmax = stock.net_dmax
        target_mid = stock.crystals.midgray_density_target

        for label, pitch_um, spp, sz in macro_configs:
            for exp_val, target_d, tol_d, tol_spread in (
                (0.0, target_dmax, 0.025, 0.026),
                (0.18, target_mid, 0.012, 0.010),
            ):
                cmy = np.asarray(
                    simulate_crystals_and_dye_clouds(
                        actinic_exposure=mx.full((sz, sz, 3), exp_val, dtype=mx.float32),
                        dev_activity=mx.ones((sz, sz), dtype=mx.float32),
                        iodide_inhibition=mx.zeros((sz, sz, 3), dtype=mx.float32),
                        stock=stock,
                        calibrated=cal,
                        origin_x_um=5000.0,
                        origin_y_um=5000.0,
                        pixel_pitch_um=pitch_um,
                        samples_per_pixel=spp,
                        seed=20261215,
                    ),
                    dtype=np.float64,
                )
                t_cmy = -np.log10(np.maximum(np.mean(np.power(10.0, -cmy), axis=(0, 1)), 1e-9))
                max_err = float(np.max(np.abs(t_cmy - target_d)))
                spread = float(np.max(t_cmy) - np.min(t_cmy))
                assert max_err < tol_d, f"{stock_key} {label} E={exp_val}: T={t_cmy} vs {target_d}"
                assert spread < tol_spread, f"{stock_key} {label} E={exp_val}: spread={spread}"

        # Microscope pitch (0.14 um/px, 512x512 = 71.7 um patch): bounded by finite-area grain noise
        micro_sz = 512
        for exp_val, target_d, tol_mean, tol_spread in (
            (0.0, target_dmax, 0.10, 0.16),
            (0.18, target_mid, 0.035, 0.045),
        ):
            cmy = np.asarray(
                simulate_crystals_and_dye_clouds(
                    actinic_exposure=mx.full((micro_sz, micro_sz, 3), exp_val, dtype=mx.float32),
                    dev_activity=mx.ones((micro_sz, micro_sz), dtype=mx.float32),
                    iodide_inhibition=mx.zeros((micro_sz, micro_sz, 3), dtype=mx.float32),
                    stock=stock,
                    calibrated=cal,
                    origin_x_um=5000.0,
                    origin_y_um=5000.0,
                    pixel_pitch_um=0.14,
                    samples_per_pixel=4,
                    seed=20261215,
                ),
                dtype=np.float64,
            )
            t_cmy = -np.log10(np.maximum(np.mean(np.power(10.0, -cmy), axis=(0, 1)), 1e-9))
            assert abs(float(np.mean(t_cmy)) - target_d) < tol_mean
            assert float(np.max(t_cmy) - np.min(t_cmy)) < tol_spread


def test_crystals_splat_determinism_seamless_tiling_and_odd_dimensions() -> None:
    """Verify bit-exact determinism, seamless halo dispatch tiling, and odd-dimension safety."""
    pipeline = FilmPipeline.from_stock("provia_100f")
    stock = pipeline.stock
    cal = pipeline.calibrated_crystals

    xs = np.linspace(0.02, 1.5, 128, dtype=np.float32)
    ys = np.linspace(0.05, 0.95, 128, dtype=np.float32)
    grad = np.stack(
        [
            np.broadcast_to(xs[None, :], (128, 128)),
            np.broadcast_to(ys[:, None], (128, 128)),
            0.5 * (xs[None, :] + ys[:, None]),
        ],
        axis=-1,
    ).astype(np.float32)
    grad_mx = mx.array(grad)
    dev_mx = mx.ones((128, 128), dtype=mx.float32)
    inh_mx = mx.zeros((128, 128, 3), dtype=mx.float32)

    run_a = np.asarray(
        simulate_crystals_and_dye_clouds(
            grad_mx,
            dev_mx,
            inh_mx,
            stock=stock,
            calibrated=cal,
            origin_x_um=2000.0,
            origin_y_um=2000.0,
            pixel_pitch_um=5.77,
            samples_per_pixel=12,
            seed=777,
            tile_size=128,
        )
    )
    run_b = np.asarray(
        simulate_crystals_and_dye_clouds(
            grad_mx,
            dev_mx,
            inh_mx,
            stock=stock,
            calibrated=cal,
            origin_x_um=2000.0,
            origin_y_um=2000.0,
            pixel_pitch_um=5.77,
            samples_per_pixel=12,
            seed=777,
            tile_size=128,
        )
    )
    run_tiled = np.asarray(
        simulate_crystals_and_dye_clouds(
            grad_mx,
            dev_mx,
            inh_mx,
            stock=stock,
            calibrated=cal,
            origin_x_um=2000.0,
            origin_y_um=2000.0,
            pixel_pitch_um=5.77,
            samples_per_pixel=12,
            seed=777,
            tile_size=64,
        )
    )

    assert np.array_equal(run_a, run_b)
    assert float(np.max(np.abs(run_a - run_tiled))) < 1e-6

    # Odd dimensions at both macro (SRAM exposure cache) and microscope (global exposure) pitches
    for h, w, pitch_um, spp, tol in ((65, 257, 5.77, 12, 0.02), (65, 65, 0.14, 4, 0.15)):
        odd_cmy = np.asarray(
            simulate_crystals_and_dye_clouds(
                actinic_exposure=mx.full((h, w, 3), 0.18, dtype=mx.float32),
                dev_activity=mx.ones((h, w), dtype=mx.float32),
                iodide_inhibition=mx.zeros((h, w, 3), dtype=mx.float32),
                stock=stock,
                calibrated=cal,
                origin_x_um=3000.0,
                origin_y_um=3000.0,
                pixel_pitch_um=pitch_um,
                samples_per_pixel=spp,
                seed=888,
            ),
            dtype=np.float64,
        )
        assert odd_cmy.shape == (h, w, 3)
        assert np.all(np.isfinite(odd_cmy))
        t_cmy = -np.log10(np.maximum(np.mean(np.power(10.0, -odd_cmy), axis=(0, 1)), 1e-9))
        assert abs(float(np.mean(t_cmy)) - stock.crystals.midgray_density_target) < tol


def test_crystals_gather_determinism_seamless_tiling_and_coarse_preview() -> None:
    """Verify bit-exact determinism, seamless tiling, and accuracy on batched & coarse gather."""
    pipeline = FilmPipeline.from_stock("provia_100f")
    stock = pipeline.stock
    cal = pipeline.calibrated_crystals

    xs = np.linspace(0.05, 0.90, 128, dtype=np.float32)
    ys = np.linspace(0.08, 0.85, 128, dtype=np.float32)
    grad = np.stack(
        [
            np.broadcast_to(xs[None, :], (128, 128)),
            np.broadcast_to(ys[:, None], (128, 128)),
            0.5 * (xs[None, :] + ys[:, None]),
        ],
        axis=-1,
    ).astype(np.float32)
    grad_mx = mx.array(grad)
    dev_mx = mx.ones((128, 128), dtype=mx.float32)
    inh_mx = mx.zeros((128, 128, 3), dtype=mx.float32)

    for pitch_um, spp in ((0.14, 4), (50.0, 4)):
        run_a = np.asarray(
            simulate_crystals_and_dye_clouds(
                grad_mx,
                dev_mx,
                inh_mx,
                stock=stock,
                calibrated=cal,
                origin_x_um=2000.0,
                origin_y_um=2000.0,
                pixel_pitch_um=pitch_um,
                samples_per_pixel=spp,
                seed=909,
                tile_size=128,
            )
        )
        run_b = np.asarray(
            simulate_crystals_and_dye_clouds(
                grad_mx,
                dev_mx,
                inh_mx,
                stock=stock,
                calibrated=cal,
                origin_x_um=2000.0,
                origin_y_um=2000.0,
                pixel_pitch_um=pitch_um,
                samples_per_pixel=spp,
                seed=909,
                tile_size=128,
            )
        )
        run_tiled = np.asarray(
            simulate_crystals_and_dye_clouds(
                grad_mx,
                dev_mx,
                inh_mx,
                stock=stock,
                calibrated=cal,
                origin_x_um=2000.0,
                origin_y_um=2000.0,
                pixel_pitch_um=pitch_um,
                samples_per_pixel=spp,
                seed=909,
                tile_size=64,
            )
        )
        assert np.array_equal(run_a, run_b)
        assert float(np.max(np.abs(run_a - run_tiled))) < 1e-6

    coarse_mid = np.asarray(
        simulate_crystals_and_dye_clouds(
            actinic_exposure=mx.full((64, 64, 3), 0.18, dtype=mx.float32),
            dev_activity=mx.ones((64, 64), dtype=mx.float32),
            iodide_inhibition=mx.zeros((64, 64, 3), dtype=mx.float32),
            stock=stock,
            calibrated=cal,
            origin_x_um=5000.0,
            origin_y_um=5000.0,
            pixel_pitch_um=50.0,
            samples_per_pixel=4,
            seed=20261215,
        ),
        dtype=np.float64,
    )
    t_cmy = -np.log10(np.maximum(np.mean(np.power(10.0, -coarse_mid), axis=(0, 1)), 1e-9))
    assert float(np.max(np.abs(t_cmy - stock.crystals.midgray_density_target))) < 0.015
    assert float(np.max(t_cmy) - np.min(t_cmy)) < 0.012


def test_poisson_cdf_table_guards_overflow_lambdas() -> None:
    """Verify `_build_poisson_cdf_tables` accepts normal densities and rejects overflowing ones."""
    offsets, cdfs = _build_poisson_cdf_tables((15.0, 16.0, 14.0))
    assert len(offsets) == 3
    assert cdfs.shape == (3 * 128,)

    with pytest.raises(ValueError, match="Poisson CDF"):
        _build_poisson_cdf_tables((150.0, 15.0, 15.0))


def test_pipeline_cache_invalidates_on_local_yaml_and_toml_edits(tmp_path: Path) -> None:
    """Verify `_PIPELINE_CACHE` invalidates when local YAML or TOML files change on disk."""
    yaml_path = tmp_path / "custom_provia.yaml"
    raw_yaml = (default_stocks_dir() / "provia_100f.yaml").read_text(encoding="utf-8")
    yaml_path.write_text(raw_yaml, encoding="utf-8")

    pipe_a = FilmPipeline.from_stock(yaml_path)
    pipe_b = FilmPipeline.from_stock(yaml_path)
    assert pipe_a is pipe_b

    edited = yaml.safe_load(raw_yaml)
    edited["name"] = "Custom Provia Edited Name"
    yaml_path.write_text(yaml.safe_dump(edited, sort_keys=False), encoding="utf-8")
    stat_after = yaml_path.stat()
    os.utime(yaml_path, ns=(stat_after.st_atime_ns, stat_after.st_mtime_ns + 2_000_000_000))

    pipe_c = FilmPipeline.from_stock(yaml_path)
    assert pipe_c is not pipe_a
    assert pipe_c.stock.name == "Custom Provia Edited Name"

    lut_dir = tmp_path / "local_lut"
    lut_dir.mkdir()
    toml_path = lut_dir / "custom.toml"
    toml_path.write_text('identifier = "custom_v1"\n', encoding="utf-8")
    tok_file_a = _upsampler_cache_token(toml_path)
    tok_dir_a = _upsampler_cache_token(lut_dir)
    assert isinstance(tok_file_a, tuple)
    assert tok_file_a == tok_dir_a

    toml_path.write_text('identifier = "custom_v2_edited"\n', encoding="utf-8")
    toml_stat = toml_path.stat()
    os.utime(toml_path, ns=(toml_stat.st_atime_ns, toml_stat.st_mtime_ns + 2_000_000_000))
    assert _upsampler_cache_token(toml_path) != tok_file_a
    assert _upsampler_cache_token(lut_dir) != tok_dir_a
    assert _upsampler_cache_token("arctic2026") == "arctic2026"


def test_readout_mode_cli_and_pipeline_caching() -> None:
    """Verify `--readout` CLI parsing, validation, and shared core caching across readout modes."""
    parser = build_parser()
    for subcmd_argv in (
        ["develop", "samples/"],
        ["test-target"],
        ["benchmark"],
    ):
        assert parser.parse_args(subcmd_argv).readout == "scanner"
        assert parser.parse_args([*subcmd_argv, "--readout", "lightbox"]).readout == "lightbox"
        assert parser.parse_args([*subcmd_argv, "--readout", "scanner"]).readout == "scanner"
        with pytest.raises(SystemExit):
            parser.parse_args([*subcmd_argv, "--readout", "invalid_mode"])

    assert validate_readout_mode(" SCANNER ") == "scanner"
    assert validate_readout_mode("Lightbox") == "lightbox"
    with pytest.raises(ValueError, match="Unknown readout mode"):
        validate_readout_mode("projector")

    pipe_scan = FilmPipeline.from_stock("provia_100f", readout_mode="scanner")
    pipe_lb = FilmPipeline.from_stock("provia_100f", readout_mode="lightbox")
    assert pipe_scan is FilmPipeline.from_stock("provia_100f")
    assert pipe_scan.spectral_tables is pipe_lb.spectral_tables
    assert pipe_scan.calibrated_crystals is pipe_lb.calibrated_crystals
    assert pipe_scan.readout_tables.readout_mode == "scanner"
    assert pipe_lb.readout_tables.readout_mode == "lightbox"
    assert pipe_scan.get_readout_tables("lightbox") is pipe_lb.readout_tables

    patch = np.full((32, 32, 3), 0.18, dtype=np.float32)
    res_via_pipe = pipe_lb.develop(patch, DevelopConfig(samples_per_pixel=4, seed=123))
    res_via_cfg = pipe_scan.develop(
        patch, DevelopConfig(samples_per_pixel=4, seed=123, readout_mode="lightbox")
    )
    assert res_via_pipe.readout_mode == "lightbox"
    assert res_via_cfg.readout_mode == "lightbox"
    assert np.array_equal(res_via_pipe.srgb_encoded, res_via_cfg.srgb_encoded)


def test_scanner_readout_clear_base_black_floor_neutrality_and_p3_gamut() -> None:
    """Verify scanner clear base, black floor, neutrality, P3 headroom, and S1-4 invariance."""
    srgb_to_p3 = XYZ_D65_TO_DISPLAY_P3 @ SRGB_TO_XYZ_D65

    for stock_key in ("provia_100f", "velvia_100", "velvia_50"):
        stock = load_stock(stock_key)
        scan_tbl = build_readout_tables(stock, readout_mode="scanner")
        lb_tbl = build_readout_tables(stock, readout_mode="lightbox")
        assert scan_tbl.cmy_density_lut.shape == (64, 64, 64, 3)
        assert lb_tbl.cmy_density_lut.shape == (64, 64, 64, 3)

        # 1. Clear film base (u = 0) calibrates to exact (1, 1, 1) in scanner mode
        np.testing.assert_allclose(scan_tbl.cmy_density_lut[0, 0, 0], [1.0, 1.0, 1.0], atol=1e-5)
        assert float(np.mean(scan_tbl.cmy_density_lut[0, 0, 0])) > float(
            np.mean(lb_tbl.cmy_density_lut[0, 0, 0])
        )

        # 2. D_max black floor (u = 1.0 -> net_dmax) is deep (< 0.03 sRGB) and darker than lightbox
        dmax_cmy = mx.full((1, 1, 3), stock.net_dmax, dtype=mx.float32)
        dmax_scan_lin = np.asarray(apply_cmy_spectral_lut(dmax_cmy, scan_tbl))[0, 0]
        dmax_lb_lin = np.asarray(apply_cmy_spectral_lut(dmax_cmy, lb_tbl))[0, 0]
        dmax_scan_srgb = linear_to_srgb(np.clip(dmax_scan_lin, 0.0, 1.0))
        dmax_lb_srgb = linear_to_srgb(np.clip(dmax_lb_lin, 0.0, 1.0))
        assert float(np.mean(dmax_scan_srgb)) < 0.03
        assert float(np.mean(dmax_scan_srgb)) < float(np.mean(dmax_lb_srgb))

        # 3. Neutral ramp stays tightly neutral and Stages 1-4 CMY densities are bit-identical
        stops_ev = (-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
        ramp = np.zeros((32, 32 * len(stops_ev), 3), dtype=np.float32)
        for idx, ev in enumerate(stops_ev):
            ramp[:, idx * 32 : (idx + 1) * 32, :] = 0.18 * (2.0**ev)

        pipe = FilmPipeline.from_stock(stock_key)
        res_scan = pipe.develop(
            ramp, DevelopConfig(samples_per_pixel=8, seed=42, readout_mode="scanner")
        )
        res_lb = pipe.develop(
            ramp, DevelopConfig(samples_per_pixel=8, seed=42, readout_mode="lightbox")
        )
        assert np.array_equal(res_scan.cmy_optical_density, res_lb.cmy_optical_density)

        for idx in range(len(stops_ev)):
            patch_srgb = np.mean(
                res_scan.srgb_encoded[6:26, idx * 32 + 6 : (idx + 1) * 32 - 6, :], axis=(0, 1)
            )
            assert float(np.max(patch_srgb) - np.min(patch_srgb)) < 0.015

        # 4. Display-P3 retains wide-gamut scanner colors with zero clipping inside P3
        probes = np.zeros((32, 96, 3), dtype=np.float32)
        probes[:, 0:32, :] = np.array([0.01, 0.72, 0.03], dtype=np.float32)  # Emerald
        probes[:, 32:64, :] = np.array([0.02, 0.05, 0.75], dtype=np.float32)  # Cobalt
        probes[:, 64:96, :] = np.array([0.75, 0.02, 0.02], dtype=np.float32)  # Crimson
        res_p3 = pipe.develop(
            probes,
            DevelopConfig(samples_per_pixel=8, seed=42, color_space="p3", readout_mode="scanner"),
            input_color_space="rec2020",
        )
        res_srgb = pipe.develop(
            probes,
            DevelopConfig(samples_per_pixel=8, seed=42, color_space="srgb", readout_mode="scanner"),
            input_color_space="rec2020",
        )
        unclipped_srgb = np.asarray(
            apply_cmy_spectral_lut(mx.array(res_p3.cmy_optical_density), scan_tbl),
            dtype=np.float64,
        )
        unclipped_p3 = unclipped_srgb @ srgb_to_p3.T
        assert float(np.min(unclipped_p3)) >= -1e-5
        assert float(np.max(unclipped_p3)) <= 1.0 + 1e-5

        # Display-P3 preserves strictly higher XYZ chromatic distance from gray on saturated emerald
        p3_xyz = (
            np.mean(res_p3.linear_display_rgb[6:26, 6:26], axis=(0, 1)) @ DISPLAY_P3_TO_XYZ_D65.T
        )
        sr_xyz = np.mean(res_srgb.linear_display_rgb[6:26, 6:26], axis=(0, 1)) @ SRGB_TO_XYZ_D65.T
        p3_purity = float(p3_xyz[1] / (p3_xyz[0] + p3_xyz[2] + 1e-6))
        sr_purity = float(sr_xyz[1] / (sr_xyz[0] + sr_xyz[2] + 1e-6))
        assert p3_purity > sr_purity


def test_cli_version_matches_installed_metadata(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify `filmsim --version` reports the installed package metadata version."""
    installed = dist_version("filmsim")
    assert __version__ == installed
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["--version"])
    assert exc_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"filmsim {installed}"


def test_bundled_resources_resolve_outside_repo_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ensure stock and benchmark YAML directories resolve from package data regardless of cwd."""
    monkeypatch.chdir(tmp_path)
    stocks_dir = default_stocks_dir()
    bench_dir = default_benchmarks_dir()
    assert (stocks_dir / "provia_100f.yaml").is_file()
    assert (stocks_dir / "velvia_100.yaml").is_file()
    assert (stocks_dir / "velvia_50.yaml").is_file()
    assert (stocks_dir / "pro_400h.yaml").is_file()
    assert (stocks_dir / "eterna_500t.yaml").is_file()
    assert (stocks_dir / "superia_400.yaml").is_file()
    assert (bench_dir / "reference_specs.yaml").is_file()
    assert stocks_dir != tmp_path / "stocks"
    assert bench_dir != tmp_path / "benchmark"


def test_cli_export_microscope_xy_and_test_target_out_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `--export`, `--microscope-xy` auto-enable, and `test-target` writing into `--out`."""
    parser = build_parser()
    for subcmd in (["develop", "samples/"], ["test-target"]):
        assert parser.parse_args(subcmd).export == "jpg"
        assert parser.parse_args([*subcmd, "--export", "tiff"]).export == "tiff"
        assert parser.parse_args([*subcmd, "--export", "both"]).export == "both"
        with pytest.raises(SystemExit):
            parser.parse_args([*subcmd, "--export", "png"])
    for removed in ("--no-tiff", "--no-jpg"):
        with pytest.raises(SystemExit):
            parser.parse_args(["develop", "samples/", removed])

    in_tif = write_synthetic_target_tiff(tmp_path / "frame.tif", width=160, height=120)
    out_dev = tmp_path / "out_dev"
    rc = cli_main(
        [
            "develop",
            str(in_tif),
            "--out",
            str(out_dev),
            "--stock",
            "provia_100f",
            "--samples",
            "2",
            "--export",
            "tiff",
            "--microscope-xy",
            "0.3,0.4",
        ]
    )
    assert rc == 0
    assert sorted(p.name for p in out_dev.iterdir()) == [
        "frame_provia_100f.tif",
        "frame_provia_100f_microscope.png",
    ]

    monkeypatch.chdir(tmp_path)
    out_tt = tmp_path / "out_tt"
    rc = cli_main(
        [
            "test-target",
            "--out",
            str(out_tt),
            "--stock",
            "provia_100f",
            "--width",
            "160",
            "--height",
            "120",
            "--samples",
            "2",
        ]
    )
    assert rc == 0
    assert not (tmp_path / "samples").exists()
    assert sorted(p.name for p in out_tt.iterdir()) == [
        "synthetic_test_target.tif",
        "synthetic_test_target_provia_100f.jpg",
        "synthetic_test_target_provia_100f_microscope_triptych.png",
    ]


def test_red_specular_halation_recovery_invariants() -> None:
    """Verify HDR specular recovery boosts only red halation and scales radiometrically with EV."""
    from src.physics.optics import resolve_specular_halation_boost
    from src.utils.raw_loader import DEFAULT_RAW_HEADROOM_GAIN, load_linear_scene

    eterna = load_stock("eterna_500t")
    pro = load_stock("pro_400h")
    assert eterna.optics.specular_halation_boost == pytest.approx(12.0)
    assert pro.optics.specular_halation_boost == pytest.approx(1.0)

    # Radiometric EV_clip scaling law: clamp(2^(11.5 - EV_clip), 1.0, max_boost)
    assert resolve_specular_halation_boost(
        eterna.optics, sensor_clip_ceiling=3.0, scene_clip_ev100=5.0
    ) == pytest.approx(12.0)
    assert resolve_specular_halation_boost(
        eterna.optics, sensor_clip_ceiling=3.0, scene_clip_ev100=10.4
    ) == pytest.approx(2.0 ** (11.5 - 10.4))
    assert resolve_specular_halation_boost(
        eterna.optics, sensor_clip_ceiling=1.5, scene_clip_ev100=11.1
    ) == pytest.approx(2.0 ** (11.5 - 11.1))
    assert resolve_specular_halation_boost(
        eterna.optics, sensor_clip_ceiling=3.0, scene_clip_ev100=15.0
    ) == pytest.approx(1.0)
    # Explicit CLI override bypasses bright-daylight attenuation, while None ceiling disables
    assert resolve_specular_halation_boost(
        eterna.optics,
        sensor_clip_ceiling=3.0,
        scene_clip_ev100=15.0,
        specular_halation_boost=6.0,
    ) == pytest.approx(6.0)
    assert resolve_specular_halation_boost(
        eterna.optics,
        sensor_clip_ceiling=None,
        scene_clip_ev100=5.0,
        specular_halation_boost=8.0,
    ) == pytest.approx(1.0)

    # Unclipped bright wall (peak=1.1 < 0.85 * 3.0) stays bit-identical
    wall = mx.full((64, 64, 3), 1.1, dtype=mx.float32)
    base_wall = np.asarray(
        apply_emulsion_optics(wall, eterna.optics, pixel_pitch_um=6.0, sensor_clip_ceiling=None)
    )
    boosted_wall = np.asarray(
        apply_emulsion_optics(wall, eterna.optics, pixel_pitch_um=6.0, sensor_clip_ceiling=3.0)
    )
    np.testing.assert_array_equal(boosted_wall, base_wall)

    # Clipped bulb (peak=3.0 == ceiling) boosts ONLY red halo ring; green & blue stay identical
    scene = np.full((128, 128, 3), 0.01, dtype=np.float32)
    scene[62:66, 62:66, :] = 3.0
    scene_mx = mx.array(scene)
    out_off = np.asarray(
        apply_emulsion_optics(
            scene_mx,
            eterna.optics,
            pixel_pitch_um=6.0,
            sensor_clip_ceiling=3.0,
            specular_halation_boost=1.0,
        )
    )
    out_on = np.asarray(
        apply_emulsion_optics(
            scene_mx,
            eterna.optics,
            pixel_pitch_um=6.0,
            sensor_clip_ceiling=3.0,
            scene_clip_ev100=5.0,
        )
    )
    out_day = np.asarray(
        apply_emulsion_optics(
            scene_mx,
            eterna.optics,
            pixel_pitch_um=6.0,
            sensor_clip_ceiling=3.0,
            scene_clip_ev100=15.0,
        )
    )
    np.testing.assert_array_equal(out_on[:, :, 1:], out_off[:, :, 1:])
    np.testing.assert_array_equal(out_day, out_off)
    # Ring at r=6 px (x=70, y=64) shows strong red-only halation jump (above 0.01 background floor)
    assert float(out_on[64, 70, 0]) > float(out_off[64, 70, 0]) * 3.0

    # Invalid boost < 1.0 raises ValueError
    with pytest.raises(ValueError, match="specular_halation_boost"):
        apply_emulsion_optics(
            scene_mx, eterna.optics, pixel_pitch_um=6.0, specular_halation_boost=0.5
        )

    # Real camera RAWs expose capture-time scene_clip_ev100 invariant to post-capture `--ev`
    night_raf = Path("samples/DSCF6709.RAF")
    if night_raf.is_file():
        loaded = load_linear_scene(night_raf, max_dimension=512)
        loaded_plus1 = load_linear_scene(night_raf, ev_compensation=1.0, max_dimension=512)
        assert loaded.sensor_clip_ceiling == pytest.approx(
            DEFAULT_RAW_HEADROOM_GAIN * loaded.applied_gain
        )
        assert loaded.scene_ev100 is not None and loaded.scene_ev100 < 2.0
        assert loaded.scene_clip_ev100 is not None and loaded.scene_clip_ev100 < 6.0
        assert loaded_plus1.scene_clip_ev100 == pytest.approx(loaded.scene_clip_ev100)
        assert resolve_specular_halation_boost(
            eterna.optics,
            sensor_clip_ceiling=loaded.sensor_clip_ceiling,
            scene_clip_ev100=loaded.scene_clip_ev100,
        ) == pytest.approx(12.0)

    forest_raf = Path("samples/DSCF4105.RAF")
    if forest_raf.is_file():
        loaded_forest = load_linear_scene(forest_raf, max_dimension=512)
        assert loaded_forest.scene_clip_ev100 is not None
        boost_forest = resolve_specular_halation_boost(
            eterna.optics,
            sensor_clip_ceiling=loaded_forest.sensor_clip_ceiling,
            scene_clip_ev100=loaded_forest.scene_clip_ev100,
        )
        assert 1.0 <= boost_forest <= 2.0
