"""Regression and physics-invariant tests for the measurement-first sensitometry harness."""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from PIL import Image

from src.benchmark import (
    BenchmarkSuiteReport,
    ColorimetryAuditResult,
    ColorPatchAudit,
    CrossStockSeparationAudit,
    GranularityResult,
    HalationProfileResult,
    HDChannelFitAudit,
    HDCharacteristicResult,
    HDDatasheetFitResult,
    HDRegionError,
    PlanckianSweepAuditResult,
    SlantedEdgeMTFResult,
    StockBenchmarkReport,
    circular_aperture_kernel,
    default_benchmarks_dir,
    evaluate_benchmark_gates,
    format_markdown_report,
    load_reference_specs,
    measure_colorimetry_audit,
    measure_darkroom_matrix,
    measure_dye_space_it8_check,
    measure_halation_profile,
    measure_hd_curve,
    measure_iso10508_granularity,
    measure_planckian_sweep,
    measure_slanted_edge_mtf,
    measure_spatial_chemistry_boundary,
    measure_spectral_upsampling_ground_truth,
    render_hd_curves_svg,
)
from src.benchmark.sensitometry import fit_stock_sublayers_to_datasheet
from src.cli import main as cli_main
from src.physics.chemistry import AgitationMode, solve_developer_chemistry
from src.physics.readout import (
    build_readout_tables,
    build_spectral_densitometer,
    get_status_filter_weights,
)
from src.physics.spectral import WAVELENGTHS_NM
from src.pipeline import FilmPipeline
from src.utils.export import get_icc_profile_bytes
from src.utils.stocks import DyeSpaceReferenceSpec, get_process_profile, load_stock


def test_reference_specs_yaml_and_circular_aperture_invariants() -> None:
    """Verify declarative benchmark YAML loads cleanly and circular aperture is symmetric."""
    bench_dir = default_benchmarks_dir()
    assert bench_dir.is_dir()
    assert (bench_dir / "reference_specs.yaml").is_file()

    specs = load_reference_specs()
    assert "provia_100f" in specs.datasheets
    assert "velvia_100" in specs.datasheets
    assert "velvia_50" in specs.datasheets
    assert "pro_400h" in specs.datasheets
    assert "eterna_500t" in specs.datasheets
    assert "superia_400" in specs.datasheets
    assert len(specs.cross_stock_gates) >= 12
    assert len(specs.colorchecker_24_names) == 24
    assert len(specs.saturated_primary_probes) == 6
    assert {"full", "fast"} <= set(specs.presets.keys())

    kernel = circular_aperture_kernel(diameter_um=48.0, pixel_pitch_um=0.5)
    assert abs(float(np.sum(kernel)) - 1.0) < 1e-12
    np.testing.assert_allclose(kernel, kernel.T, atol=1e-12)
    np.testing.assert_allclose(kernel, np.flipud(kernel), atol=1e-12)


def test_iso53_spectral_densitometry_modes_and_invariants() -> None:
    """Verify ISO 5-3 Status A/M weights, process routing, and spectral density invariants."""
    status_a = get_status_filter_weights("status_a")
    status_m = get_status_filter_weights("status_m")
    for weights, expected_peaks_nm in (
        (status_a, (620.0, 530.0, 440.0)),
        (status_m, (640.0, 540.0, 450.0)),
    ):
        assert weights.shape == (3, 36)
        assert float(np.min(weights)) >= 0.0
        np.testing.assert_allclose(np.sum(weights, axis=1), np.ones(3), atol=1e-12)
        measured_peaks = tuple(
            float(WAVELENGTHS_NM[int(np.argmax(weights[ch]))]) for ch in range(3)
        )
        assert measured_peaks == expected_peaks_nm

    assert get_process_profile("E-6").default_densitometry == "status_a"
    assert get_process_profile("C-41").default_densitometry == "status_m"

    stock = load_stock("provia_100f")
    lb = build_readout_tables(stock, lut_size=8)
    densitometer = build_spectral_densitometer(stock, lb)

    # Zero net dye must match direct Status A projection of d_min_spectrum
    d_zero = densitometer.status_density(np.zeros((1, 3), dtype=np.float32), status="status_a")[0]
    t_dmin_expected = np.power(10.0, -densitometer.d_min_spectrum) @ status_a.T
    np.testing.assert_allclose(d_zero, -np.log10(t_dmin_expected), atol=1e-5)

    # Monotonic increase with dye density and narrowband Status A D_max > broadband visual D_max
    levels = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [3.0, 3.0, 3.0]], dtype=np.float32)
    d_status = densitometer.status_density(levels, status="status_a")
    assert np.all(d_status[1] > d_status[0])
    assert np.all(d_status[2] > d_status[1])

    net_dmax = stock.net_dmax
    cmy_dmax = np.full((1, 3), net_dmax, dtype=np.float32)
    dmax_status_a = float(np.mean(densitometer.status_density(cmy_dmax, status="status_a")[0]))
    dmax_visual = float(densitometer.visual_density(cmy_dmax)[0])
    assert dmax_status_a > dmax_visual


def test_hd_characteristic_curves_and_determinism() -> None:
    """Verify 41-step H&D curves capture Status A datasheet tracking, contrast, and determinism."""
    p_pipe = FilmPipeline.from_stock("provia_100f")
    v_pipe = FilmPipeline.from_stock("velvia_50")

    p_hd = measure_hd_curve(
        p_pipe.stock,
        p_pipe.spectral_tables,
        p_pipe.readout_tables,
        p_pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=777,
    )
    p_hd_repeat = measure_hd_curve(
        p_pipe.stock,
        p_pipe.spectral_tables,
        p_pipe.readout_tables,
        p_pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=777,
    )
    v_hd = measure_hd_curve(
        v_pipe.stock,
        v_pipe.spectral_tables,
        v_pipe.readout_tables,
        v_pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=777,
    )

    # Exact bit-level determinism for identical seed
    assert p_hd.density_visual == p_hd_repeat.density_visual
    assert len(p_hd.log10_h) == 41
    assert p_hd.log10_h[0] == -3.0
    assert p_hd.log10_h[-1] == 1.5
    assert p_hd.densitometry_mode == "status_a"
    assert v_hd.densitometry_mode == "status_a"

    # Reversal physics: Status A and visual D_max track digitized AF3-036E / AF3-0221E2 curves
    assert float(np.mean(p_hd.d_max_cmy)) > 3.25
    assert float(np.mean(v_hd.d_max_cmy)) > 3.55
    assert float(np.mean(v_hd.d_max_cmy)) > float(np.mean(p_hd.d_max_cmy)) + 0.15
    assert p_hd.density_visual[0] > 3.10
    assert v_hd.density_visual[0] > 3.35
    assert v_hd.density_visual[0] > p_hd.density_visual[0] + 0.15
    assert p_hd.density_visual[-1] < 0.20

    # Mid-scale visual gamma and Velvia 50 steeper peak shadow contrast
    assert 1.45 < p_hd.gamma_midscale < 1.80
    assert 1.45 < v_hd.gamma_midscale < 1.85
    assert v_hd.gamma_max > p_hd.gamma_max + 0.25
    assert 2.5 < v_hd.exposure_latitude_stops < 6.5
    assert 2.5 < p_hd.exposure_latitude_stops < 6.5
    assert p_hd.max_channel_mismatch_od < 0.30

    # Lock full-curve Status A datasheet tracking across toe, midscale, and shoulder
    assert p_hd.datasheet_fit is not None
    assert v_hd.datasheet_fit is not None
    p_fit = p_hd.datasheet_fit
    v_fit = v_hd.datasheet_fit

    assert p_fit.overall_rms_od < 0.09
    assert p_fit.overall_max_abs_od < 0.20
    assert p_fit.channels[1].overall.rms_od < 0.06
    for ch in p_fit.channels:
        assert ch.toe.rms_od < 0.08
        assert ch.midscale.rms_od < 0.10
        assert ch.shoulder.rms_od < 0.16

    assert v_fit.overall_rms_od < 0.11
    assert v_fit.overall_max_abs_od < 0.22
    assert v_fit.channels[1].overall.rms_od < 0.05
    for ch in v_fit.channels:
        assert ch.toe.rms_od < 0.08
        assert ch.midscale.rms_od < 0.12
        assert ch.shoulder.rms_od < 0.18

    # Physical speed offset: ISO 50 Velvia 50 is ~1 EV (+0.301 log10 H) slower than ISO 100 Provia
    assert p_hd.midgray_log10_h is not None
    assert v_hd.midgray_log10_h is not None
    speed_offset_ev = (v_hd.midgray_log10_h - p_hd.midgray_log10_h) / math.log10(2.0)
    assert 0.90 <= speed_offset_ev <= 1.10


def test_full_curve_sublayer_fitter_recovers_low_error() -> None:
    """Verify offline Nelder-Mead crystal sub-layer fitter tracks Provia 100F Status A curves."""
    stock = load_stock("provia_100f")
    lb = build_readout_tables(stock, lut_size=8)
    fit = fit_stock_sublayers_to_datasheet(stock, lb, maxiter=400)

    assert len(fit.sublayers) == 3
    weight_sum = sum(sub.weight for sub in fit.sublayers)
    assert abs(weight_sum - 1.0) < 1e-9
    assert (
        fit.sublayers[0].sensitivity_factor
        < fit.sublayers[1].sensitivity_factor
        < fit.sublayers[2].sensitivity_factor
    )
    overall_rms = math.sqrt(sum(r * r for r in fit.rms_od_rgb) / 3.0)
    assert overall_rms < 0.08
    assert fit.rms_od_rgb[1] < 0.05
    assert max(fit.rms_od_rgb) < 0.10


def test_iso10508_rms_granularity_and_selwyn_scaling() -> None:
    """Verify 48 um micro-densitometer lands at net D=1.00 and obeys Selwyn format scaling."""
    pipe = FilmPipeline.from_stock("provia_100f")
    hd = measure_hd_curve(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=101,
    )
    gran = measure_iso10508_granularity(
        pipe.stock,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        exposure_at_net_d1=hd.exposure_at_net_d1,
        patch_size_px=1536,
        selwyn_patch_px=128,
        selwyn_samples=8,
        seed=101,
    )

    assert abs(gran.measured_net_density_visual - 1.00) < 0.03
    assert 1.0 < gran.rms_visual < 30.0
    assert all(rms > 0.5 for rms in gran.rms_cmy)

    # Smaller film format (apsc) has coarser per-pixel grain than 35mm, which is coarser than 645
    assert gran.selwyn_ratio_apsc_to_35mm > 1.15
    assert 0.45 < gran.selwyn_ratio_645_to_35mm < 0.90
    assert len(gran.selwyn_formats) == 3
    assert all(sf.selwyn_g_od_um > 0.0 for sf in gran.selwyn_formats)

    # Velvia 50 (RMS 9) must be strictly grainier than Provia 100F (RMS 8) and close to datasheet
    v_pipe = FilmPipeline.from_stock("velvia_50")
    v_hd = measure_hd_curve(
        v_pipe.stock,
        v_pipe.spectral_tables,
        v_pipe.readout_tables,
        v_pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=101,
    )
    v_gran = measure_iso10508_granularity(
        v_pipe.stock,
        v_pipe.readout_tables,
        v_pipe.calibrated_crystals,
        exposure_at_net_d1=v_hd.exposure_at_net_d1,
        patch_size_px=1536,
        selwyn_patch_px=128,
        selwyn_samples=8,
        seed=101,
    )
    assert 7.0 <= gran.rms_visual <= 9.0
    assert 8.0 <= v_gran.rms_visual <= 10.0
    for p_sf, v_sf in zip(gran.selwyn_formats, v_gran.selwyn_formats, strict=True):
        assert v_sf.selwyn_g_od_um > p_sf.selwyn_g_od_um


def test_slanted_edge_mtf_mackie_boost_and_layer_hierarchy() -> None:
    """Verify slanted-edge MTF detects Mackie-line adjacency overshoot and optical roll-off."""
    pipe = FilmPipeline.from_stock("provia_100f")
    hd = measure_hd_curve(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=202,
    )
    mtf = measure_slanted_edge_mtf(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        hd=hd,
        height_px=256,
        samples_per_pixel=8,
        crystal_realizations=2,
        seed=202,
    )

    assert mtf.optics_energy_conservation_err < 1e-5
    assert len(mtf.frequencies_cymm) == 120
    assert mtf.frequencies_cymm[0] == 1.0
    assert mtf.frequencies_cymm[-1] == 120.0

    # First-Developer lateral diffusion creates positive Mackie-line MTF lift in 5-15 cy/mm
    assert mtf.mackie_boost_over_optics_5_15 > 0.015
    assert mtf.mackie_peak_5_15_cymm > 0.97
    assert 5.0 <= mtf.mackie_peak_freq_cymm <= 15.0

    # High-frequency optical turbidity roll-off and top-to-bottom (B sharper than R) layer depth
    assert 40.0 <= mtf.mtf_50_freq_cymm <= 58.0
    assert mtf.mtf_visual[-1] < 0.40
    mtf50_r, _, mtf50_b = mtf.mtf_50_freq_rgb_cymm
    assert mtf50_b > mtf50_r

    # Velvia 50 resolves finer detail (~60 cy/mm) with stronger Mackie-line adjacency overshoot
    v_pipe = FilmPipeline.from_stock("velvia_50")
    v_hd = measure_hd_curve(
        v_pipe.stock,
        v_pipe.spectral_tables,
        v_pipe.readout_tables,
        v_pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=202,
    )
    v_mtf = measure_slanted_edge_mtf(
        v_pipe.stock,
        v_pipe.spectral_tables,
        v_pipe.readout_tables,
        v_pipe.calibrated_crystals,
        hd=v_hd,
        height_px=256,
        samples_per_pixel=8,
        crystal_realizations=2,
        seed=202,
    )
    assert v_mtf.optics_energy_conservation_err < 1e-5
    assert 50.0 <= v_mtf.mtf_50_freq_cymm <= 66.0
    assert v_mtf.mtf_50_freq_cymm > mtf.mtf_50_freq_cymm
    assert v_mtf.mackie_peak_5_15_cymm > 1.055
    assert v_mtf.mackie_peak_5_15_cymm > mtf.mackie_peak_5_15_cymm


def test_colorimetry_audit_neutral_axis_and_velvia_chroma() -> None:
    """Verify neutral-axis achromaticity and Velvia 50 stronger ColorChecker chroma ratio."""
    p_pipe = FilmPipeline.from_stock("provia_100f")
    v_pipe = FilmPipeline.from_stock("velvia_50")

    p_col = measure_colorimetry_audit(
        p_pipe.stock,
        p_pipe.spectral_tables,
        p_pipe.readout_tables,
        p_pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=8,
        seed=303,
    )
    v_col = measure_colorimetry_audit(
        v_pipe.stock,
        v_pipe.spectral_tables,
        v_pipe.readout_tables,
        v_pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=8,
        seed=303,
    )

    assert len(p_col.patches) == 30  # 24 ColorChecker + 6 saturated primary probes
    assert p_col.neutral_actinic_max_rel_spread < 1e-4
    assert p_col.neutral_srgb_max_spread < 0.04
    assert 0.38 <= float(np.mean(p_col.midgray_srgb)) <= 0.56
    assert 0.0 <= p_col.colorchecker_gamut_clip_rate <= 1.0
    assert p_col.primary_gamut_clip_rate > 0.0
    assert v_col.primary_gamut_clip_rate > 0.0
    # Smooth CIE Lab hue-preserving gamut compression eliminates sRGB clipping hue twists
    assert p_col.primary_max_clipping_hue_twist_deg < 0.5
    assert v_col.primary_max_clipping_hue_twist_deg < 0.5

    # Velvia 50 must produce stronger ColorChecker chroma and deeper Cobalt Blue / Vivid Red
    assert 0.94 <= p_col.colorchecker_mean_chroma_ratio <= 1.06
    assert v_col.colorchecker_mean_chroma_ratio >= 1.12
    assert v_col.colorchecker_mean_chroma_ratio > p_col.colorchecker_mean_chroma_ratio + 0.10
    assert p_col.colorchecker_tonal_l_star_span > 50.0
    assert v_col.colorchecker_tonal_l_star_span > 50.0

    p_sectors = {s.sector: s for s in p_col.sector_audits}
    v_sectors = {s.sector: s for s in v_col.sector_audits}
    expected_sectors = {"skin_tones", "foliage", "blue_sky", "warm_reds_oranges", "purples"}
    assert set(p_sectors.keys()) == expected_sectors
    assert set(v_sectors.keys()) == expected_sectors
    assert v_sectors["skin_tones"].mean_chroma_ratio < 1.58
    assert v_sectors["foliage"].mean_chroma_ratio > p_sectors["foliage"].mean_chroma_ratio + 0.04
    assert v_sectors["blue_sky"].mean_chroma_ratio > p_sectors["blue_sky"].mean_chroma_ratio + 0.08
    # Guard against B->G over-inhibition shifting bright blue skies violet (+15.3 deg before tuning)
    assert v_sectors["blue_sky"].mean_hue_shift_deg <= 14.5
    assert (
        v_sectors["warm_reds_oranges"].mean_chroma_ratio
        > p_sectors["warm_reds_oranges"].mean_chroma_ratio + 0.08
    )

    p_by_name = {patch.name: patch for patch in p_col.patches}
    v_by_name = {patch.name: patch for patch in v_col.patches}
    # In-gamut midgray patch must match unclipped vs display RGB without Jensen density bias
    np.testing.assert_allclose(
        p_by_name["Neutral 5 (18%)"].unclipped_linear_srgb,
        p_by_name["Neutral 5 (18%)"].output_linear_display_rgb,
        atol=1e-5,
    )
    assert v_by_name["Blue"].chroma_out > p_by_name["Blue"].chroma_out + 8.0
    assert v_by_name["Cobalt Blue"].chroma_out > p_by_name["Cobalt Blue"].chroma_out + 10.0
    assert v_by_name["Vivid Red"].chroma_out > p_by_name["Vivid Red"].chroma_out + 8.0


def test_signed_iie_preserves_neutral_chemistry_invariance() -> None:
    """Verify scaling inter_image_matrix leaves neutral dev_activity and inh==0 invariant."""
    pipe = FilmPipeline.from_stock("velvia_50")
    base_stock = pipe.stock
    scaled_mat = tuple(
        tuple(v * 2.0 for v in row) for row in base_stock.chemistry.inter_image_matrix
    )
    scaled_stock = replace(
        base_stock, chemistry=replace(base_stock.chemistry, inter_image_matrix=scaled_mat)
    )
    sens = pipe.calibrated_crystals.base_sensitivities_rgb

    for level in (0.0225, 0.18, 0.72):
        patch = mx.full((16, 16, 3), level, dtype=mx.float32)
        dev_a, inh_a = solve_developer_chemistry(
            patch, stock=base_stock, base_sensitivities_rgb=sens, pixel_pitch_um=6.0
        )
        dev_b, inh_b = solve_developer_chemistry(
            patch, stock=scaled_stock, base_sensitivities_rgb=sens, pixel_pitch_um=6.0
        )
        np.testing.assert_allclose(np.asarray(dev_a), np.asarray(dev_b), atol=1e-5)
        tol = 1e-4 if abs(level - 0.18) < 1e-6 else 0.025
        assert float(np.max(np.abs(np.asarray(inh_a)))) < tol
        assert float(np.max(np.abs(np.asarray(inh_b)))) < tol


def test_planckian_illuminant_sweep_smoothness_and_daylight_neutrality() -> None:
    """Verify 2700-12000 K sweep stays monotonic warm-to-cool with neutral 5500 K daylight."""
    for stock_key in ("provia_100f", "velvia_100", "velvia_50"):
        pipe = FilmPipeline.from_stock(stock_key)
        sweep = measure_planckian_sweep(
            pipe.stock,
            pipe.spectral_tables,
            pipe.readout_tables,
            pipe.calibrated_crystals,
            patch_px=32,
            samples_per_pixel=8,
            seed=304,
        )
        assert len(sweep.temperatures_k) == 11
        assert sweep.temperatures_k[0] == 2700.0
        assert sweep.temperatures_k[-1] == 12000.0
        assert sweep.is_b_star_monotonic_direct is True
        assert sweep.is_b_star_monotonic_lut is True
        assert sweep.neutral_5500k_direct_chroma_ab < 2.5
        assert sweep.neutral_5500k_lut_chroma_ab < 2.5
        assert sweep.neutral_5500k_lut_srgb_spread < 0.03
        assert sweep.direct_max_bend_deg < 20.0
        assert math.isfinite(sweep.lut_vs_direct_mean_delta_e2000)
        assert sweep.lut_vs_direct_mean_delta_e2000 < 8.0


def test_spectral_upsampling_non_d65_and_sector_breakdown() -> None:
    """Verify Stage 1 upsampling audit tracks Illum A, FL11, and memory-color sectors."""
    pipe = FilmPipeline.from_stock("provia_100f")
    audit = measure_spectral_upsampling_ground_truth(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        patch_px=24,
        samples_per_pixel=4,
        seed=305,
    )
    assert len(audit.non_d65_illuminants) == 2
    illum_labels = [ds.illuminant for ds in audit.non_d65_illuminants]
    assert any("Illum A" in lbl for lbl in illum_labels)
    assert any("FL11" in lbl for lbl in illum_labels)
    for ds in (audit.colorchecker_24, *audit.non_d65_illuminants):
        sector_names = {s.sector for s in ds.sector_breakdown}
        assert {"skin_tones", "foliage", "blue_sky", "warm_reds_oranges", "purples"} <= sector_names
        assert ds.rms_stop_err > 0.0
        assert math.isfinite(ds.pipeline_mean_delta_e2000)


def test_optional_it8_dye_space_check_parser_hash_and_skip(tmp_path: Path) -> None:
    """Verify IT8 CGATS.5 parser, SHA-256 enforcement, dye reconstruction, and clean skip."""
    pipe = FilmPipeline.from_stock("provia_100f")
    # Stocks without dye_space_reference skip cleanly
    no_ref_stock = replace(pipe.stock, dye_space_reference=None)
    assert measure_dye_space_it8_check(no_ref_stock, pipe.readout_tables) is None

    # Generate a synthetic D65 CGATS.5 IT8.7/1 target directly from Provia's Beer-Lambert dyes
    densitometer = build_spectral_densitometer(pipe.stock, pipe.readout_tables)
    d_min = densitometer.d_min_spectrum.astype(np.float64)
    dyes = densitometer.weighted_dyes.astype(np.float64)
    flare = float(densitometer.viewing_flare)
    illum_cmfs_d65 = (densitometer.illum_cmfs @ densitometer.cat_to_d65.T).astype(np.float64)

    cgats_rows: list[str] = []
    for i, u in enumerate(np.linspace(0.05, 0.95, 10)):
        xyz = (np.power(10.0, -(d_min + np.full(3, u) @ dyes)) + flare) @ illum_cmfs_d65
        cgats_rows.append(f"GS{i:02d} {xyz[0] * 100:.4f} {xyz[1] * 100:.4f} {xyz[2] * 100:.4f}")
    grid_samples = [
        (0.1, 0.7, 0.8),
        (0.8, 0.1, 0.7),
        (0.7, 0.8, 0.1),
        (0.2, 0.2, 0.8),
        (0.8, 0.2, 0.2),
        (0.2, 0.8, 0.2),
        (0.4, 0.6, 0.2),
        (0.2, 0.5, 0.7),
    ]
    for idx, u_vec in enumerate(grid_samples):
        xyz = (np.power(10.0, -(d_min + np.array(u_vec) @ dyes)) + flare) @ illum_cmfs_d65
        cgats_rows.append(f"A{idx + 1} {xyz[0] * 100:.4f} {xyz[1] * 100:.4f} {xyz[2] * 100:.4f}")

    cgats_text = "\n".join(
        [
            "IT8.7/1",
            'ILLUMINATION_NAME "D65"',
            "BEGIN_DATA_FORMAT",
            "SAMPLE_ID XYZ_X XYZ_Y XYZ_Z",
            "END_DATA_FORMAT",
            "BEGIN_DATA",
            *cgats_rows,
            "END_DATA",
            "",
        ]
    )
    it8_file = tmp_path / "SYNTH_IT8.txt"
    it8_file.write_text(cgats_text, encoding="utf-8")
    good_sha = hashlib.sha256(cgats_text.encode("utf-8")).hexdigest()

    good_stock = replace(
        pipe.stock,
        dye_space_reference=DyeSpaceReferenceSpec(
            target_id="SYNTH_IT8", standard="IT8.7/1", sha256=good_sha, illuminant="D65"
        ),
    )
    res = measure_dye_space_it8_check(good_stock, pipe.readout_tables, target_path=it8_file)
    assert res is not None
    assert res.n_patches == 18
    assert res.n_neutral_patches == 10
    assert res.sha256 == good_sha
    assert res.dye_reconstruction_mean_delta_e2000 < 1.0
    assert res.neutral_mean_delta_e2000 < 1.0
    assert res.within_3de_fraction == 1.0
    assert res.gamut_area_ratio > 1.0

    # IT8 dye-space audit must be bit-identical across scanner and lightbox readout tables
    res_lb = measure_dye_space_it8_check(
        good_stock, pipe.get_readout_tables("lightbox"), target_path=it8_file
    )
    assert res_lb is not None
    assert res_lb.gamut_area_ratio == res.gamut_area_ratio
    assert res_lb.dye_reconstruction_mean_delta_e2000 == res.dye_reconstruction_mean_delta_e2000

    bad_stock = replace(
        pipe.stock,
        dye_space_reference=DyeSpaceReferenceSpec(
            target_id="SYNTH_IT8", standard="IT8.7/1", sha256="0" * 64, illuminant="D65"
        ),
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        measure_dye_space_it8_check(bad_stock, pipe.readout_tables, target_path=it8_file)


def test_benchmark_cli_writes_json_markdown_and_svg_plots(tmp_path: Path) -> None:
    """Verify `filmsim benchmark --stock all --fast` generates valid JSON, Markdown, and SVGs."""
    rc = cli_main(
        [
            "benchmark",
            "--stock",
            "all",
            "--out",
            str(tmp_path),
            "--seed",
            "12345",
            "--fast",
        ]
    )
    assert rc == 0

    json_path = tmp_path / "sensitometry_report.json"
    md_path = tmp_path / "sensitometry_report.md"
    hd_svg_path = tmp_path / "sensitometry_hd_curves.svg"
    mtf_svg_path = tmp_path / "sensitometry_mtf_curves.svg"

    for artifact in (json_path, md_path, hd_svg_path, mtf_svg_path):
        assert artifact.is_file()
        assert artifact.stat().st_size > 200

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["seed"] == 12345
    assert payload["fast_mode"] is True
    assert payload["push_stops"] == 0.0
    assert payload["agitation"] == "rotary"
    assert payload["readout_mode"] == "scanner"
    stock_keys = [s["stock_key"] for s in payload["stocks"]]
    assert stock_keys == [
        "eterna_500t",
        "pro_400h",
        "provia_100f",
        "superia_400",
        "velvia_100",
        "velvia_50",
    ]

    md_text = md_path.read_text(encoding="utf-8")
    assert "Fujicolor ETERNA 500T" in md_text
    assert "Fujicolor Pro 400H" in md_text
    assert "Fujicolor Superia X-TRA 400" in md_text
    assert "Fujichrome Provia 100F" in md_text
    assert "Fujichrome Velvia 100" in md_text
    assert "Fujichrome Velvia 50" in md_text
    assert "4th Cyan-Sensitive DIR Layer Audit" in md_text
    assert "ISO 10508" in md_text
    assert "+0.0 EV" in md_text
    assert "`rotary`" in md_text
    assert "**Readout:** `scanner`" in md_text
    assert "Cross-Stock Character Separation" in md_text
    assert "Memory-Color Sector Character" in md_text
    assert "Planckian Illuminant Sweep" in md_text

    # Confirm both generated SVG plots are valid XML with plotted polyline series
    for svg_path in (hd_svg_path, mtf_svg_path):
        root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
        assert root.tag.endswith("svg")
        polylines = [el for el in root.iter() if el.tag.endswith("polyline")]
        assert len(polylines) >= 12  # 4 series x 3 stocks


def test_benchmark_cli_with_target_writes_visual_artifacts_in_out_dir(tmp_path: Path) -> None:
    """Verify `filmsim benchmark --fast --with-target` writes target and triptych into `--out`."""
    rc = cli_main(
        [
            "benchmark",
            "--stock",
            "provia_100f",
            "--out",
            str(tmp_path),
            "--seed",
            "12345",
            "--fast",
            "--with-target",
        ]
    )
    assert rc == 0

    expected = (
        "sensitometry_report.json",
        "sensitometry_report.md",
        "sensitometry_hd_curves.svg",
        "sensitometry_mtf_curves.svg",
        "synthetic_test_target.tif",
        "synthetic_test_target_provia_100f.jpg",
        "synthetic_test_target_provia_100f_microscope_triptych.png",
    )
    for name in expected:
        artifact = tmp_path / name
        assert artifact.is_file(), f"Missing benchmark artifact: {name}"
        assert artifact.stat().st_size > 200
    assert not (tmp_path / "synthetic_test_target_provia_100f.tif").exists()

    triptych_path = tmp_path / "synthetic_test_target_provia_100f_microscope_triptych.png"
    with Image.open(triptych_path) as img:
        assert img.info.get("icc_profile") == get_icc_profile_bytes("srgb")


def test_push_processing_increases_speed_and_contrast_in_sensitometry() -> None:
    """Verify --push +1 increases effective speed (~+1 EV) and contrast while -1 softens both."""
    pipe = FilmPipeline.from_stock("provia_100f")
    hd_pull = measure_hd_curve(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=404,
        push_stops=-1.0,
    )
    hd_nom = measure_hd_curve(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=404,
        push_stops=0.0,
    )
    hd_push = measure_hd_curve(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=404,
        push_stops=1.0,
    )

    # Effective speed (lower exposure required for net D=1.00) shifts by ~1 stop per push stop
    assert hd_push.exposure_at_net_d1 < hd_nom.exposure_at_net_d1 < hd_pull.exposure_at_net_d1
    speed_gain_ev = math.log2(hd_nom.exposure_at_net_d1 / hd_push.exposure_at_net_d1)
    assert 0.75 <= speed_gain_ev <= 1.25

    # Push +1 steepens mid-scale gamma; pull -1 softens it
    assert hd_pull.gamma_midscale < hd_nom.gamma_midscale < hd_push.gamma_midscale
    assert hd_push.gamma_midscale > hd_nom.gamma_midscale + 0.08
    assert hd_push.max_channel_mismatch_od < 0.30
    assert hd_push.datasheet_fit is None


def test_stand_agitation_boosts_mackie_mtf_without_shifting_midgray() -> None:
    """Verify stand agitation increases 5-15 cy/mm Mackie MTF overshoot with invariant mid-gray."""
    pipe = FilmPipeline.from_stock("provia_100f")
    hd_rot = measure_hd_curve(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=505,
        agitation="rotary",
    )
    hd_inter = measure_hd_curve(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=505,
        agitation="intermittent",
    )
    hd_stand = measure_hd_curve(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=505,
        agitation="stand",
    )

    # Uniform 18% mid-gray density stays invariant across all agitation regimes
    assert abs(hd_stand.midgray_density_visual - hd_rot.midgray_density_visual) < 0.015
    assert abs(hd_inter.midgray_density_visual - hd_rot.midgray_density_visual) < 0.015

    mtf_rot = measure_slanted_edge_mtf(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        hd=hd_rot,
        height_px=256,
        samples_per_pixel=8,
        crystal_realizations=2,
        seed=505,
        agitation="rotary",
    )
    mtf_inter = measure_slanted_edge_mtf(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        hd=hd_inter,
        height_px=256,
        samples_per_pixel=8,
        crystal_realizations=2,
        seed=505,
        agitation="intermittent",
    )
    mtf_stand = measure_slanted_edge_mtf(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        hd=hd_stand,
        height_px=256,
        samples_per_pixel=8,
        crystal_realizations=2,
        seed=505,
        agitation="stand",
    )

    # Lower agitation strengthens boundary-layer lateral diffusion and 5-15 cy/mm Mackie overshoot
    assert mtf_stand.mackie_peak_5_15_cymm > 1.02
    assert mtf_stand.mackie_peak_5_15_cymm > mtf_rot.mackie_peak_5_15_cymm + 0.025
    assert (
        mtf_stand.mackie_boost_over_optics_5_15
        > mtf_inter.mackie_boost_over_optics_5_15
        > mtf_rot.mackie_boost_over_optics_5_15
    )


def test_nps_texture_and_multi_density_granularity() -> None:
    """Verify radial NPS bands capture dye-cloud roll-off and multi-density RMS spans tones."""
    pipe = FilmPipeline.from_stock("provia_100f")
    hd = measure_hd_curve(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=606,
    )
    gran = measure_iso10508_granularity(
        pipe.stock,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        exposure_at_net_d1=hd.exposure_at_net_d1,
        patch_size_px=768,
        selwyn_patch_px=128,
        selwyn_samples=8,
        seed=606,
        hd=hd,
    )

    assert gran.nps_low_10_40 > 0.0
    assert gran.nps_mid_40_100 > 0.0
    assert gran.nps_high_100_250 > 0.0
    assert gran.nps_low_10_40 > gran.nps_high_100_250
    assert gran.nps_coarse_to_fine_ratio > 1.0

    assert [pt.label for pt in gran.multi_density_rms] == ["highlight", "midtone", "shadow"]
    for pt in gran.multi_density_rms:
        assert abs(pt.measured_net_density_visual - pt.target_net_density) < 0.12
        assert pt.rms_visual > 0.5
    hi_pt, _, sh_pt = gran.multi_density_rms
    assert sh_pt.rms_visual > hi_pt.rms_visual


def test_hdr_halation_profile_and_red_dominance() -> None:
    """Verify HDR specular disc produces clean core shoulder and red-dominant slide halo lift."""
    pipe = FilmPipeline.from_stock("provia_100f")
    hal = measure_halation_profile(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        samples_per_pixel=8,
        seed=707,
    )

    assert hal.core_density_visual < 0.35
    assert hal.bg_density_visual > 2.65
    assert hal.optical_halo_excess_rgb_30_100[0] > 0.0
    assert hal.optical_halo_r_to_b_ratio > 4.0
    assert hal.optical_halo_half_reach_um > 60.0
    assert hal.halo_density_lift_visual_30_100 > 0.04
    c_lift, m_lift, y_lift = hal.halo_density_lift_cmy_30_100
    assert c_lift > m_lift > y_lift
    assert c_lift > 0.08
    assert len(hal.radii_um) == len(hal.optical_excess_rgb_profile) > 8


def test_spatial_chemistry_boundary_mackie_and_iie() -> None:
    """Verify isolated Stage 3 2D chemistry produces border contrast boost and IIE edge shifts."""
    pipe = FilmPipeline.from_stock("provia_100f")
    sc_rot = measure_spatial_chemistry_boundary(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        samples_per_pixel=8,
        seed=808,
        agitation="rotary",
    )
    sc_stand = measure_spatial_chemistry_boundary(
        pipe.stock,
        pipe.spectral_tables,
        pipe.readout_tables,
        pipe.calibrated_crystals,
        samples_per_pixel=8,
        seed=808,
        agitation="stand",
    )

    assert sc_rot.dark_edge_density_shift_od > 0.0
    assert sc_rot.bright_edge_density_shift_od < 0.0
    assert sc_rot.border_contrast_boost_od > 0.0
    assert sc_rot.dev_activity_edge_delta > 0.005
    assert sc_stand.dark_edge_density_shift_od > sc_rot.dark_edge_density_shift_od
    assert sc_stand.dev_activity_edge_delta > sc_rot.dev_activity_edge_delta
    assert sc_stand.border_contrast_boost_od > sc_rot.border_contrast_boost_od
    assert sc_rot.chroma_max_edge_shift_od > 0.0


def test_report_metadata_and_dynamic_hd_svg_bounds() -> None:
    """Verify suite reports record push/agitation and derive H&D SVG x-bounds from `hd.log10_h`."""
    log_h = (-4.0, -2.0, 0.0, 2.0)
    dens = (3.5, 2.2, 0.9, 0.12)
    hd = HDCharacteristicResult(
        log10_h=log_h,
        exposure_linear=(1.8e-5, 1.8e-3, 0.18, 18.0),
        ev_relative=(-13.29, -6.64, 0.0, 6.64),
        density_c=dens,
        density_m=dens,
        density_y=dens,
        density_visual=dens,
        d_min_visual=0.12,
        d_max_visual=3.5,
        d_min_cmy=(0.12, 0.12, 0.12),
        d_max_cmy=(3.5, 3.5, 3.5),
        midgray_density_visual=0.9,
        midgray_density_cmy=(0.9, 0.9, 0.9),
        gamma_midscale=1.8,
        gamma_midscale_cmy=(1.8, 1.8, 1.8),
        gamma_max=2.1,
        exposure_latitude_stops=5.0,
        log10_h_latitude_low=1.2,
        log10_h_latitude_high=-2.4,
        max_channel_mismatch_od=0.0,
        exposure_at_net_d1=0.15,
    )
    gran = GranularityResult(
        aperture_diameter_um=48.0,
        sample_pitch_um=0.25,
        patch_size_px=256,
        exposure_at_net_d1=0.15,
        measured_net_density_visual=1.0,
        rms_visual=8.0,
        rms_cmy=(8.0, 8.0, 8.0),
        datasheet_rms_target=8,
        selwyn_formats=(),
        selwyn_ratio_apsc_to_35mm=1.5,
        selwyn_ratio_645_to_35mm=0.65,
    )
    mtf = SlantedEdgeMTFResult(
        pixel_pitch_um=3.0,
        edge_angle_deg=5.0,
        frequencies_cymm=(1.0, 10.0, 50.0),
        mtf_visual=(1.0, 1.02, 0.5),
        mtf_red=(1.0, 1.0, 0.4),
        mtf_green=(1.0, 1.02, 0.5),
        mtf_blue=(1.0, 1.05, 0.6),
        mackie_peak_5_15_cymm=1.02,
        mackie_peak_freq_cymm=10.0,
        mackie_boost_over_optics_5_15=0.05,
        mtf_at_10_cymm=1.02,
        mtf_at_30_cymm=0.75,
        mtf_at_50_cymm=0.5,
        mtf_50_freq_cymm=50.0,
        mtf_50_freq_rgb_cymm=(40.0, 50.0, 60.0),
        optics_energy_conservation_err=0.0,
    )
    col = ColorimetryAuditResult(
        neutral_ramp_exposures=(0.18,),
        neutral_actinic_max_rel_spread=0.0,
        neutral_srgb_max_spread=0.0,
        neutral_max_chroma_ab=0.0,
        midgray_srgb=(0.46, 0.46, 0.46),
        colorchecker_mean_delta_e2000=5.0,
        colorchecker_mean_chroma_ratio=1.1,
        colorchecker_mean_abs_hue_shift_deg=2.0,
        colorchecker_max_abs_hue_shift_deg=5.0,
        colorchecker_gamut_clip_rate=0.0,
        primary_max_abs_hue_shift_deg=2.0,
        primary_max_clipping_hue_twist_deg=0.05,
        primary_gamut_clip_rate=0.5,
        patches=(),
    )
    stock_report = StockBenchmarkReport(
        stock_key="provia_100f",
        stock_name="Fujichrome Provia 100F",
        stock_code="RDP III",
        datasheet_ref="AF3-036E",
        iso=100,
        d_max_target=3.55,
        rms_granularity_target=8,
        hd=hd,
        granularity=gran,
        mtf=mtf,
        colorimetry=col,
        elapsed_seconds=1.0,
    )
    suite = BenchmarkSuiteReport(
        generated_utc="2026-12-23T00:00:00Z",
        seed=42,
        fast_mode=True,
        stocks=(stock_report,),
        upsampler="arctic2026",
        push_stops=1.0,
        agitation="stand",
        readout_mode="lightbox",
    )

    payload = suite.to_dict()
    assert payload["push_stops"] == 1.0
    assert payload["agitation"] == "stand"
    assert payload["readout_mode"] == "lightbox"

    md = format_markdown_report(suite)
    assert "+1.0 EV" in md
    assert "`stand`" in md
    assert "**Readout:** `lightbox`" in md
    assert "(4 Steps, -4.0 to +2.0 log10 H)" in md
    assert "### Datasheet & Physics Gate Status" in md
    assert "**PASS**" in md
    assert "SKIP (" in md

    svg_root = ET.fromstring(render_hd_curves_svg(suite))
    tick_texts = {el.text for el in svg_root.iter() if el.tag.endswith("text")}
    assert "-4" in tick_texts
    assert "+2" in tick_texts
    assert "0 (18%)" in tick_texts
    polylines = [el.attrib["points"] for el in svg_root.iter() if el.tag.endswith("polyline")]
    assert len(polylines) == 4
    first_pts = [tuple(float(v) for v in pair.split(",")) for pair in polylines[0].split()]
    # Endpoints of log_h (-4.0 and +2.0) map exactly to the left/right edges of the plot box
    assert abs(first_pts[0][0] - 58.0) < 0.2
    assert abs(first_pts[-1][0] - (58.0 + 378.0)) < 0.2


def test_scanner_vs_lightbox_sensitometry_invariance_and_colorimetry_lift() -> None:
    """Verify ISO 5-3 sensitometry is readout-invariant while scanner lifts CC24 chroma."""
    p_pipe = FilmPipeline.from_stock("provia_100f")
    p_scan = p_pipe.get_readout_tables("scanner")
    p_lb = p_pipe.get_readout_tables("lightbox")

    # H&D, ISO 10508 RMS granularity, and slanted-edge MTF must be bit-identical across modes
    hd_scan = measure_hd_curve(
        p_pipe.stock,
        p_pipe.spectral_tables,
        p_scan,
        p_pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=911,
    )
    hd_lb = measure_hd_curve(
        p_pipe.stock,
        p_pipe.spectral_tables,
        p_lb,
        p_pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=911,
    )
    assert hd_scan == hd_lb

    gran_scan = measure_iso10508_granularity(
        p_pipe.stock,
        p_scan,
        p_pipe.calibrated_crystals,
        exposure_at_net_d1=hd_scan.exposure_at_net_d1,
        patch_size_px=512,
        selwyn_patch_px=96,
        selwyn_samples=4,
        seed=911,
    )
    gran_lb = measure_iso10508_granularity(
        p_pipe.stock,
        p_lb,
        p_pipe.calibrated_crystals,
        exposure_at_net_d1=hd_lb.exposure_at_net_d1,
        patch_size_px=512,
        selwyn_patch_px=96,
        selwyn_samples=4,
        seed=911,
    )
    assert gran_scan == gran_lb

    mtf_scan = measure_slanted_edge_mtf(
        p_pipe.stock,
        p_pipe.spectral_tables,
        p_scan,
        p_pipe.calibrated_crystals,
        hd=hd_scan,
        height_px=256,
        samples_per_pixel=4,
        crystal_realizations=2,
        seed=911,
    )
    mtf_lb = measure_slanted_edge_mtf(
        p_pipe.stock,
        p_pipe.spectral_tables,
        p_lb,
        p_pipe.calibrated_crystals,
        hd=hd_lb,
        height_px=256,
        samples_per_pixel=4,
        crystal_realizations=2,
        seed=911,
    )
    assert mtf_scan == mtf_lb

    # Narrowband LED scanner lifts CC24 chroma ratio over broadband lightbox on all stocks
    for stock_key in ("provia_100f", "velvia_100", "velvia_50"):
        pipe = FilmPipeline.from_stock(stock_key)
        col_scan = measure_colorimetry_audit(
            pipe.stock,
            pipe.spectral_tables,
            pipe.get_readout_tables("scanner"),
            pipe.calibrated_crystals,
            patch_px=32,
            samples_per_pixel=4,
            seed=912,
        )
        col_lb = measure_colorimetry_audit(
            pipe.stock,
            pipe.spectral_tables,
            pipe.get_readout_tables("lightbox"),
            pipe.calibrated_crystals,
            patch_px=32,
            samples_per_pixel=4,
            seed=912,
        )
        assert (
            col_scan.colorchecker_mean_chroma_ratio > col_lb.colorchecker_mean_chroma_ratio + 0.10
        )
        assert col_scan.primary_max_clipping_hue_twist_deg < 0.5
        assert col_scan.neutral_srgb_max_spread < 0.02
        assert col_scan.planckian_sweep is not None
        assert col_scan.planckian_sweep.is_b_star_monotonic_direct is True
        assert col_scan.planckian_sweep.is_b_star_monotonic_lut is True


def test_benchmark_gates_pass_fail_and_non_nominal_skip() -> None:
    """Verify quality gates pass, catch regressions, and skip nominal targets on push."""
    log_h = (-3.0, -1.5, 0.0, 1.5)
    dens = (3.35, 2.1, 0.85, 0.10)
    hd = HDCharacteristicResult(
        log10_h=log_h,
        exposure_linear=(1.8e-4, 5.7e-3, 0.18, 5.7),
        ev_relative=(-9.97, -4.98, 0.0, 4.98),
        density_c=dens,
        density_m=dens,
        density_y=dens,
        density_visual=dens,
        d_min_visual=0.10,
        d_max_visual=3.35,
        d_min_cmy=(0.10, 0.10, 0.10),
        d_max_cmy=(3.35, 3.35, 3.35),
        midgray_density_visual=0.85,
        midgray_density_cmy=(0.85, 0.85, 0.85),
        gamma_midscale=1.60,
        gamma_midscale_cmy=(1.60, 1.60, 1.60),
        gamma_max=2.0,
        exposure_latitude_stops=4.8,
        log10_h_latitude_low=1.0,
        log10_h_latitude_high=-2.0,
        max_channel_mismatch_od=0.10,
        exposure_at_net_d1=0.16,
    )
    gran = GranularityResult(
        aperture_diameter_um=48.0,
        sample_pitch_um=0.25,
        patch_size_px=256,
        exposure_at_net_d1=0.16,
        measured_net_density_visual=1.0,
        rms_visual=8.2,
        rms_cmy=(8.2, 8.2, 8.2),
        datasheet_rms_target=8,
        selwyn_formats=(),
        selwyn_ratio_apsc_to_35mm=1.45,
        selwyn_ratio_645_to_35mm=0.66,
    )
    mtf = SlantedEdgeMTFResult(
        pixel_pitch_um=3.0,
        edge_angle_deg=5.0,
        frequencies_cymm=(1.0, 10.0, 50.0),
        mtf_visual=(1.0, 1.04, 0.5),
        mtf_red=(1.0, 1.0, 0.4),
        mtf_green=(1.0, 1.04, 0.5),
        mtf_blue=(1.0, 1.06, 0.6),
        mackie_peak_5_15_cymm=1.04,
        mackie_peak_freq_cymm=10.0,
        mackie_boost_over_optics_5_15=0.07,
        mtf_at_10_cymm=1.04,
        mtf_at_30_cymm=0.75,
        mtf_at_50_cymm=0.5,
        mtf_50_freq_cymm=51.0,
        mtf_50_freq_rgb_cymm=(40.0, 51.0, 60.0),
        optics_energy_conservation_err=0.0,
    )
    col = ColorimetryAuditResult(
        neutral_ramp_exposures=(0.18,),
        neutral_actinic_max_rel_spread=1e-6,
        neutral_srgb_max_spread=0.005,
        neutral_max_chroma_ab=0.5,
        midgray_srgb=(0.46, 0.46, 0.46),
        colorchecker_mean_delta_e2000=5.0,
        colorchecker_mean_chroma_ratio=1.0,
        colorchecker_mean_abs_hue_shift_deg=2.0,
        colorchecker_max_abs_hue_shift_deg=5.0,
        colorchecker_gamut_clip_rate=0.0,
        primary_max_abs_hue_shift_deg=2.0,
        primary_max_clipping_hue_twist_deg=0.05,
        primary_gamut_clip_rate=0.5,
        patches=(),
    )
    report = StockBenchmarkReport(
        stock_key="provia_100f",
        stock_name="Fujichrome Provia 100F",
        stock_code="RDP III",
        datasheet_ref="AF3-036E",
        iso=100,
        d_max_target=3.35,
        rms_granularity_target=8,
        hd=hd,
        granularity=gran,
        mtf=mtf,
        colorimetry=col,
        elapsed_seconds=1.0,
    )
    suite_ok = BenchmarkSuiteReport(
        generated_utc="2026-12-27T00:00:00Z",
        seed=42,
        fast_mode=True,
        stocks=(report,),
    )
    gates_ok = evaluate_benchmark_gates(suite_ok)
    assert all(g.status != "FAIL" for g in gates_ok)
    assert sum(g.status == "PASS" for g in gates_ok) >= 8

    # Broken quality metric (high neutral spread) triggers FAIL and renders **FAIL** in Markdown
    bad_report = replace(report, colorimetry=replace(col, neutral_srgb_max_spread=0.09))
    suite_bad = replace(suite_ok, stocks=(bad_report,))
    gates_bad = evaluate_benchmark_gates(suite_bad)
    assert any(g.status == "FAIL" for g in gates_bad)
    assert any(g.name == "Neutral Axis Achromaticity" and g.status == "FAIL" for g in gates_bad)
    md_bad = format_markdown_report(replace(suite_bad, gates=gates_bad))
    assert "**FAIL**" in md_bad

    # Non-nominal push=+1 skips datasheet targets while keeping hard safety rails PASS
    suite_push = replace(suite_ok, push_stops=1.0)
    gates_push = evaluate_benchmark_gates(suite_push)
    assert all(g.status != "FAIL" for g in gates_push)
    by_name = {g.name: g for g in gates_push}
    assert by_name["Status A Mean D_max"].status == "SKIP"
    assert by_name["Mid-Scale Gamma"].status == "SKIP"
    assert by_name["ISO 10508 RMS"].status == "SKIP"
    assert by_name["Neutral Axis Achromaticity"].status == "PASS"
    assert by_name["Zero Clipping Hue Twist"].status == "PASS"


def test_darkroom_matrix_push_agitation_and_readout_invariants() -> None:
    """Verify darkroom matrix captures push speed/gamma, agitation invariance, and readout lift."""
    dm = measure_darkroom_matrix("provia_100f", fast=True, seed=12345)
    assert dm.stock_key == "provia_100f"
    assert [pt.push_stops for pt in dm.push_points] == [-1.0, 0.0, 1.0, 2.0]
    for i in range(len(dm.push_points) - 1):
        assert dm.push_points[i].speed_shift_ev < dm.push_points[i + 1].speed_shift_ev
    p_by_stop = {pt.push_stops: pt for pt in dm.push_points}
    assert p_by_stop[-1.0].gamma_midscale < p_by_stop[0.0].gamma_midscale
    assert p_by_stop[0.0].gamma_midscale < p_by_stop[1.0].gamma_midscale

    assert [pt.agitation for pt in dm.agitation_points] == ["rotary", "intermittent", "stand"]
    for pt in dm.agitation_points:
        assert abs(pt.midgray_delta_vs_rotary_od) <= 0.02
    a_by_mode = {pt.agitation: pt for pt in dm.agitation_points}
    assert (
        a_by_mode["stand"].mackie_boost_over_optics_5_15
        > a_by_mode["intermittent"].mackie_boost_over_optics_5_15
        > a_by_mode["rotary"].mackie_boost_over_optics_5_15
    )

    r_by_mode = {pt.readout_mode: pt for pt in dm.readout_points}
    assert (
        r_by_mode["scanner"].colorchecker_mean_chroma_ratio
        > r_by_mode["lightbox"].colorchecker_mean_chroma_ratio + 0.10
    )


def test_benchmark_cli_gates_report(tmp_path: Path) -> None:
    """Verify `filmsim benchmark --fast` writes explicit gate status lines to JSON & Markdown."""
    out_dir = tmp_path / "out"
    rc = cli_main(
        [
            "benchmark",
            "--stock",
            "provia_100f",
            "--out",
            str(out_dir),
            "--seed",
            "12345",
            "--fast",
        ]
    )
    assert rc == 0

    md_text = (out_dir / "sensitometry_report.md").read_text(encoding="utf-8")
    assert "### Datasheet & Physics Gate Status" in md_text
    assert "**PASS**" in md_text

    payload = json.loads((out_dir / "sensitometry_report.json").read_text(encoding="utf-8"))
    assert len(payload["gates"]) > 0
    assert all(g["status"] != "FAIL" for g in payload["gates"])


def test_batched_uniform_chemistry_matches_2d_patches() -> None:
    """Verify batched `spatial_diffusion=False` matches 2D diffused uniform patches."""
    probes = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.18, 0.18, 0.18],
            [2.5, 2.5, 2.5],
            [0.8, 0.04, 0.03],
            [0.03, 0.08, 0.9],
        ],
        dtype=np.float32,
    )
    regimes: tuple[tuple[float, AgitationMode], ...] = (
        (0.0, "rotary"),
        (1.0, "intermittent"),
        (-1.0, "stand"),
    )

    for stock_key in ("provia_100f", "velvia_100", "velvia_50"):
        pipe = FilmPipeline.from_stock(stock_key)
        sens = pipe.calibrated_crystals.base_sensitivities_rgb
        row = mx.array(probes[None, :, :])

        for push_stops, agitation in regimes:
            dev_batch, inh_batch = solve_developer_chemistry(
                row,
                stock=pipe.stock,
                base_sensitivities_rgb=sens,
                pixel_pitch_um=6.0,
                push_stops=push_stops,
                agitation=agitation,
                spatial_diffusion=False,
            )
            for idx, rgb in enumerate(probes):
                patch = mx.array(np.broadcast_to(rgb, (8, 8, 3)).copy())
                dev_2d, inh_2d = solve_developer_chemistry(
                    patch,
                    stock=pipe.stock,
                    base_sensitivities_rgb=sens,
                    pixel_pitch_um=6.0,
                    push_stops=push_stops,
                    agitation=agitation,
                )
                mx.eval(dev_2d, inh_2d)
                np.testing.assert_allclose(
                    dev_batch[0, idx], float(np.mean(np.asarray(dev_2d))), atol=1e-5
                )
                np.testing.assert_allclose(
                    inh_batch[0, idx], np.mean(np.asarray(inh_2d), axis=(0, 1)), atol=1e-5
                )


def test_velvia_100_sensitometry_granularity_mtf_and_character() -> None:
    """Verify Velvia 100 (AF3-202E) tracks Status A H&D, RMS 8, MTF50 ~45, and vivid chroma."""
    p_pipe = FilmPipeline.from_stock("provia_100f")
    v100_pipe = FilmPipeline.from_stock("velvia_100")
    v50_pipe = FilmPipeline.from_stock("velvia_50")

    p_hd = measure_hd_curve(
        p_pipe.stock,
        p_pipe.spectral_tables,
        p_pipe.readout_tables,
        p_pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=101,
    )
    v100_hd = measure_hd_curve(
        v100_pipe.stock,
        v100_pipe.spectral_tables,
        v100_pipe.readout_tables,
        v100_pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=101,
    )
    v50_hd = measure_hd_curve(
        v50_pipe.stock,
        v50_pipe.spectral_tables,
        v50_pipe.readout_tables,
        v50_pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=101,
    )

    assert v100_hd.densitometry_mode == "status_a"
    assert float(np.mean(v100_hd.d_max_cmy)) > 3.50
    assert 1.65 <= v100_hd.gamma_midscale <= 2.05
    assert v100_hd.max_channel_mismatch_od < 0.40
    assert v100_hd.datasheet_fit is not None
    assert v100_hd.datasheet_fit.overall_rms_od < 0.11
    assert v100_hd.datasheet_fit.overall_max_abs_od < 0.22
    assert v100_hd.datasheet_fit.channels[1].overall.rms_od < 0.05

    # ISO 100 speed anchor sits near Provia 100F and ~1 EV faster than ISO 50 Velvia 50
    assert p_hd.midgray_log10_h is not None
    assert v100_hd.midgray_log10_h is not None
    assert v50_hd.midgray_log10_h is not None
    offset_vs_provia_ev = abs(v100_hd.midgray_log10_h - p_hd.midgray_log10_h) / math.log10(2.0)
    offset_vs_v50_ev = (v50_hd.midgray_log10_h - v100_hd.midgray_log10_h) / math.log10(2.0)
    assert offset_vs_provia_ev < 0.25
    assert 0.90 <= offset_vs_v50_ev <= 1.30

    # ISO 10508 RMS granularity: fine (target 8), strictly finer than Velvia 50, Selwyn scaling
    v100_gran = measure_iso10508_granularity(
        v100_pipe.stock,
        v100_pipe.readout_tables,
        v100_pipe.calibrated_crystals,
        exposure_at_net_d1=v100_hd.exposure_at_net_d1,
        patch_size_px=1536,
        selwyn_patch_px=128,
        selwyn_samples=8,
        seed=101,
    )
    v50_gran = measure_iso10508_granularity(
        v50_pipe.stock,
        v50_pipe.readout_tables,
        v50_pipe.calibrated_crystals,
        exposure_at_net_d1=v50_hd.exposure_at_net_d1,
        patch_size_px=1536,
        selwyn_patch_px=128,
        selwyn_samples=8,
        seed=101,
    )
    assert 7.0 <= v100_gran.rms_visual <= 9.0
    assert v100_gran.rms_visual < v50_gran.rms_visual
    assert v100_gran.selwyn_ratio_apsc_to_35mm > 1.15
    assert 0.45 < v100_gran.selwyn_ratio_645_to_35mm < 0.90

    # Slanted-edge MTF: AF3-202E Mackie overshoot, MTF50 ~45 cy/mm, and B > R layer hierarchy
    v100_mtf = measure_slanted_edge_mtf(
        v100_pipe.stock,
        v100_pipe.spectral_tables,
        v100_pipe.readout_tables,
        v100_pipe.calibrated_crystals,
        hd=v100_hd,
        height_px=256,
        samples_per_pixel=8,
        crystal_realizations=2,
        seed=202,
    )
    assert v100_mtf.optics_energy_conservation_err < 1e-5
    assert v100_mtf.mackie_peak_5_15_cymm > 1.04
    assert 36.0 <= v100_mtf.mtf_50_freq_cymm <= 54.0
    mtf50_r, _, mtf50_b = v100_mtf.mtf_50_freq_rgb_cymm
    assert mtf50_b > mtf50_r

    # Colorimetry safety rails and stronger chroma than Provia 100F
    p_col = measure_colorimetry_audit(
        p_pipe.stock,
        p_pipe.spectral_tables,
        p_pipe.readout_tables,
        p_pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=8,
        seed=303,
    )
    v100_col = measure_colorimetry_audit(
        v100_pipe.stock,
        v100_pipe.spectral_tables,
        v100_pipe.readout_tables,
        v100_pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=8,
        seed=303,
    )
    assert v100_col.neutral_actinic_max_rel_spread < 1e-4
    assert v100_col.neutral_srgb_max_spread < 0.04
    assert v100_col.primary_max_clipping_hue_twist_deg < 0.5
    assert v100_col.colorchecker_mean_chroma_ratio > p_col.colorchecker_mean_chroma_ratio + 0.08
    # Asymmetric R->G IIE prevents warm-orange drift on reds and skin while trimming hue error
    assert v100_col.colorchecker_mean_abs_hue_shift_deg < 7.8
    sectors = {s.sector: s for s in v100_col.sector_audits}
    # Guard against R->G over-inhibition pushing skin tones magenta-sunburned (-1.2 deg pre-tuning)
    assert -0.2 <= sectors["skin_tones"].mean_hue_shift_deg <= 1.5
    assert sectors["warm_reds_oranges"].mean_hue_shift_deg < 8.2


def test_pro_400h_sensitometry_granularity_mtf_dir_and_latitude() -> None:
    """Verify Pro 400H (AF3-176E) C-41 Status M H&D, RMS 4, MTF, 4th-layer DIR, and scan-ev."""
    p_pipe = FilmPipeline.from_stock("provia_100f")
    c_pipe = FilmPipeline.from_stock("pro_400h")

    assert c_pipe.stock.is_negative
    assert c_pipe.stock.has_fourth_layer

    p_hd = measure_hd_curve(
        p_pipe.stock,
        p_pipe.spectral_tables,
        p_pipe.readout_tables,
        p_pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=101,
    )
    c_hd = measure_hd_curve(
        c_pipe.stock,
        c_pipe.spectral_tables,
        c_pipe.readout_tables,
        c_pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=4,
        seed=101,
    )

    assert c_hd.densitometry_mode == "status_m"
    assert c_hd.log10_h[0] == -3.0
    assert c_hd.log10_h[-1] == 2.5
    assert c_hd.density_visual[-1] > c_hd.density_visual[0] + 1.0
    assert c_hd.d_min_cmy[2] > c_hd.d_min_cmy[1] > c_hd.d_min_cmy[0]
    assert 0.40 <= c_hd.gamma_midscale <= 0.65
    assert c_hd.exposure_latitude_stops >= 8.0
    assert c_hd.exposure_latitude_stops > p_hd.exposure_latitude_stops + 3.0
    assert c_hd.max_channel_mismatch_od < 0.25

    assert c_hd.datasheet_fit is not None
    assert c_hd.datasheet_fit.overall_rms_od < 0.11
    assert c_hd.datasheet_fit.overall_max_abs_od < 0.22

    # ISO 400 speed anchor sits ~2 stops faster than ISO 100 Provia 100F
    assert p_hd.midgray_log10_h is not None
    assert c_hd.midgray_log10_h is not None
    speed_delta_ev = (p_hd.midgray_log10_h - c_hd.midgray_log10_h) / math.log10(2.0)
    assert 1.75 <= speed_delta_ev <= 2.25

    # Fine-Sigma ISO 10508 RMS granularity (~4, strictly finer than Provia RMS 8)
    c_gran = measure_iso10508_granularity(
        c_pipe.stock,
        c_pipe.readout_tables,
        c_pipe.calibrated_crystals,
        exposure_at_net_d1=c_hd.exposure_at_net_d1,
        patch_size_px=768,
        selwyn_patch_px=128,
        selwyn_samples=8,
        seed=101,
        hd=c_hd,
    )
    assert abs(c_gran.measured_net_density_visual - 1.00) < 0.03
    assert 2.75 <= c_gran.rms_visual <= 5.25
    assert c_gran.selwyn_ratio_apsc_to_35mm > 1.15
    assert 0.45 < c_gran.selwyn_ratio_645_to_35mm < 0.90
    assert [pt.label for pt in c_gran.multi_density_rms] == ["shadow", "midtone", "highlight"]

    # Polarity-aware slanted-edge MTF, halation, and spatial chemistry boundary
    c_mtf = measure_slanted_edge_mtf(
        c_pipe.stock,
        c_pipe.spectral_tables,
        c_pipe.readout_tables,
        c_pipe.calibrated_crystals,
        hd=c_hd,
        height_px=256,
        samples_per_pixel=8,
        crystal_realizations=2,
        seed=202,
    )
    assert c_mtf.optics_energy_conservation_err < 1e-5
    assert c_mtf.mackie_boost_over_optics_5_15 > 0.015
    assert 44.0 <= c_mtf.mtf_50_freq_cymm <= 64.0
    mtf50_r, _, mtf50_b = c_mtf.mtf_50_freq_rgb_cymm
    assert mtf50_b > mtf50_r

    c_hal = measure_halation_profile(
        c_pipe.stock,
        c_pipe.spectral_tables,
        c_pipe.readout_tables,
        c_pipe.calibrated_crystals,
        samples_per_pixel=8,
        seed=707,
    )
    assert c_hal.core_density_visual > c_hal.bg_density_visual + 0.8
    assert c_hal.halo_density_lift_visual_30_100 > 0.0

    c_sc = measure_spatial_chemistry_boundary(
        c_pipe.stock,
        c_pipe.spectral_tables,
        c_pipe.readout_tables,
        c_pipe.calibrated_crystals,
        samples_per_pixel=8,
        seed=808,
    )
    assert c_sc.border_contrast_boost_od > 0.0

    # Colorimetry safety rails + 4th cyan-layer DIR audit + Planckian monotonicity
    c_col = measure_colorimetry_audit(
        c_pipe.stock,
        c_pipe.spectral_tables,
        c_pipe.readout_tables,
        c_pipe.calibrated_crystals,
        patch_px=32,
        samples_per_pixel=8,
        seed=303,
    )
    assert c_col.neutral_actinic_max_rel_spread < 1e-4
    assert c_col.neutral_srgb_max_spread < 0.04
    assert c_col.primary_max_clipping_hue_twist_deg < 0.50
    assert c_col.planckian_sweep is not None
    assert c_col.planckian_sweep.is_b_star_monotonic_direct is True
    assert c_col.planckian_sweep.is_b_star_monotonic_lut is True
    assert c_col.fourth_layer_dir is not None
    assert c_col.fourth_layer_dir.neutral_max_inh_abs < 1e-3
    # Keep 4th cyan DIR coupling potent enough to shift foliage toward cool Fujicolor mint-emerald
    assert c_col.fourth_layer_dir.cyan_red_inh_delta >= 0.15
    c_sectors = {s.sector: s for s in c_col.sector_audits}
    assert c_sectors["skin_tones"].mean_chroma_ratio < 1.25
    assert c_sectors["foliage"].mean_hue_shift_deg > 0.0

    # C-41 Darkroom Matrix: push/pull, agitation, orange lightbox, and --scan-ev
    dm = measure_darkroom_matrix("pro_400h", fast=True, seed=12345)
    assert dm.process == "C-41"
    assert len(dm.scan_ev_points) == 5
    lumas = [pt.midgray_luma_srgb for pt in dm.scan_ev_points]
    assert all(lumas[i] < lumas[i + 1] for i in range(len(lumas) - 1))
    assert dm.scan_ev_cancel_1ev_err_srgb is not None
    assert dm.scan_ev_cancel_1ev_err_srgb < 0.06
    ro_by_mode = {pt.readout_mode: pt for pt in dm.readout_points}
    lb_r, lb_g, lb_b = ro_by_mode["lightbox"].midgray_srgb
    assert lb_r > lb_g > lb_b + 0.08

    # Verify evaluate_benchmark_gates passes with C-41 darkroom_matrix enabled
    dm_suite = BenchmarkSuiteReport(
        generated_utc="2026-01-01T00:00:00Z",
        seed=12345,
        fast_mode=True,
        stocks=(),
        darkroom_matrix=(dm,),
    )
    dm_gates = evaluate_benchmark_gates(dm_suite)
    assert dm_gates
    assert all(g.status == "PASS" for g in dm_gates), [
        (g.name, g.measured, g.target) for g in dm_gates if g.status != "PASS"
    ]


def test_c41_sublayer_fitter_roundtrips_orange_mask_and_dmax() -> None:
    """Fitter recalibrates C-41 dye weights per trial d_max without mis-scaling orange mask."""
    from src.physics.crystals import predict_analytic_hd_cmy
    from src.physics.readout import build_readout_tables

    stock = load_stock("pro_400h")
    assert stock.characteristic_curves is not None
    perturbed = replace(
        stock,
        d_max_rgb=(
            stock.d_max_rgb[0] + 0.30,
            stock.d_max_rgb[1] + 0.30,
            stock.d_max_rgb[2] + 0.30,
        ),
    )
    perturbed_tables = build_readout_tables(perturbed, lut_size=16, readout_mode="scanner")
    fit = fit_stock_sublayers_to_datasheet(perturbed, perturbed_tables, maxiter=250)
    assert fit.d_max_rgb is not None and fit.sublayers_rgb is not None

    reloaded = replace(
        perturbed,
        d_max_rgb=fit.d_max_rgb,
        crystals=replace(perturbed.crystals, sublayers_rgb=fit.sublayers_rgb),
    )
    reloaded_tables = build_readout_tables(reloaded, lut_size=16, readout_mode="scanner")
    reloaded_dens = build_spectral_densitometer(reloaded, reloaded_tables)

    cc = reloaded.characteristic_curves
    assert cc is not None
    log10_h = np.asarray(cc.log10_h, dtype=np.float64)
    density_ds = np.column_stack([np.asarray(v, dtype=np.float64) for v in cc.density_rgb])
    dmax_ref = np.max(density_ds, axis=0)
    dmin_ref = np.min(density_ds, axis=0)
    active = (density_ds >= dmin_ref[None, :] + 0.10) & (density_ds <= dmax_ref[None, :] - 0.10)
    exposures = 0.18 * np.power(10.0, log10_h - float(cc.midgray_log10_h))
    cmy_net = predict_analytic_hd_cmy(
        exposures,
        stock=reloaded,
        sublayers_rgb=reloaded.crystals.sublayers_rgb,
        net_dmax_rgb=reloaded.net_dmax_rgb,
    )
    d_reloaded = reloaded_dens.status_density(cmy_net, status=cc.densitometry)
    rms_reloaded = tuple(
        float(np.sqrt(np.mean((d_reloaded[active[:, c], c] - density_ds[active[:, c], c]) ** 2)))
        for c in range(3)
    )
    for ch in range(3):
        assert abs(rms_reloaded[ch] - fit.rms_od_rgb[ch]) < 0.005


def test_c41_lightbox_gates_planckian_kelvin_4layer_cpu_lut_and_midgray_balance() -> None:
    """Verify AF-03b/c/d/e: C-41 lightbox gate, 3200K ref, 4-layer CPU LUT, and midgray balance."""
    from src.benchmark import benchmark_stocks
    from src.benchmark.colorimetry import _taking_illuminant_kelvin
    from src.physics.spectral import apply_actinic_spectral_lut
    from tests.helpers import evaluate_actinic_lut_cpu

    # AF-03c: taking illuminant Kelvin resolution
    assert _taking_illuminant_kelvin("3200K") == 3200.0
    assert _taking_illuminant_kelvin("D55") == 5500.0
    assert _taking_illuminant_kelvin("D65") == 6500.0

    # AF-03d: 4-layer CPU LUT matches GPU on pro_400h
    pro400_pipe = FilmPipeline.from_stock("pro_400h")
    probes = np.array(
        [[[0.18, 0.18, 0.18], [0.05, 0.35, 0.45], [0.60, 0.12, 0.08]]],
        dtype=np.float32,
    )
    act_cpu = evaluate_actinic_lut_cpu(probes, pro400_pipe.spectral_tables)
    act_gpu = np.asarray(
        apply_actinic_spectral_lut(probes, pro400_pipe.spectral_tables), dtype=np.float32
    )
    assert act_cpu.shape == (1, 3, 4)
    np.testing.assert_allclose(act_cpu, act_gpu, atol=1e-4)

    # AF-03b: C-41 --readout lightbox benchmark passes all gates
    lb_suite = benchmark_stocks(["pro_400h"], fast=True, seed=12345, readout_mode="lightbox")
    assert all(g.status != "FAIL" for g in lb_suite.gates), [
        (g.name, g.measured, g.target) for g in lb_suite.gates if g.status == "FAIL"
    ]

    # AF-03e: Active Channel Balance honors neutral_axis_mode == "midgray_anchored"
    base_report = lb_suite.stocks[0]
    diverging_hd = replace(
        base_report.hd,
        max_channel_mismatch_od=0.65,
        d_min_cmy=(0.20, 0.55, 0.85),
        midgray_density_cmy=(0.71, 1.06, 1.36),
    )
    cross_report = replace(
        base_report,
        hd=diverging_hd,
        neutral_axis_mode="midgray_anchored",
    )
    cross_suite = BenchmarkSuiteReport(
        generated_utc="2026-01-01T00:00:00Z",
        seed=12345,
        fast_mode=True,
        stocks=(cross_report,),
        readout_mode="lightbox",
    )
    cross_gates = evaluate_benchmark_gates(cross_suite)
    balance_gate = next(g for g in cross_gates if g.name == "Active Channel Balance")
    assert balance_gate.status == "PASS"
    assert "mid-gray" in balance_gate.measured


def test_eterna_500t_sensitometry_halation_3200k_and_midgray_gates() -> None:
    """Verify ETERNA 500T (KB-501E) 3200K tungsten balance, remjet-off halation, and C-41 gates."""
    from src.benchmark import benchmark_stocks
    from src.pipeline import DevelopConfig

    eterna_pipe = FilmPipeline.from_stock("eterna_500t")

    assert eterna_pipe.stock.is_negative
    assert not eterna_pipe.stock.has_fourth_layer
    assert eterna_pipe.stock.taking_illuminant == "3200K"
    assert eterna_pipe.stock.neutral_axis_mode == "midgray_anchored"

    # Full benchmark suite across pro_400h + eterna_500t verifies all datasheet & cross-stock gates
    suite = benchmark_stocks(["pro_400h", "eterna_500t"], fast=True, seed=12345)
    failed = [(g.scope, g.name, g.measured, g.target) for g in suite.gates if g.status == "FAIL"]
    assert not failed, f"Unexpected gate failures: {failed}"
    assert any(
        g.name == "ETERNA 500T >> Pro 400H Red Halation" and g.status == "PASS" for g in suite.gates
    )

    by_key = {report.stock_key: report for report in suite.stocks}
    et_rep = by_key["eterna_500t"]
    pro_rep = by_key["pro_400h"]

    assert et_rep.hd.densitometry_mode == "status_m"
    assert et_rep.hd.exposure_latitude_stops >= 8.0
    assert et_rep.hd.datasheet_fit is not None
    assert et_rep.hd.datasheet_fit.overall_rms_od <= 0.11
    assert et_rep.hd.datasheet_fit.overall_max_abs_od <= 0.22
    assert 2.5 <= et_rep.granularity.rms_visual <= 5.5

    # 3200K Planckian sweep anchored to tungsten taking illuminant
    planckian = et_rep.colorimetry.planckian_sweep
    assert planckian is not None
    assert planckian.reference_white_k == 3200.0
    assert planckian.is_b_star_monotonic_direct is True
    assert planckian.is_b_star_monotonic_lut is True
    assert planckian.neutral_5500k_lut_chroma_ab < 2.0

    # Remjet-off red halation >> Pro 400H
    assert et_rep.halation is not None and pro_rep.halation is not None
    halo_ratio = et_rep.halation.optical_halo_excess_rgb_30_100[0] / max(
        pro_rep.halation.optical_halo_excess_rgb_30_100[0], 1e-9
    )
    assert halo_ratio >= 3.0
    assert (
        et_rep.halation.halo_density_lift_cmy_30_100[0]
        - pro_rep.halation.halo_density_lift_cmy_30_100[0]
        >= 0.015
    )
    # Guard unboosted daylight base halation (prevents salmon-pink sunlit stone) & shadow crossover
    radii_et = np.asarray(et_rep.halation.radii_um, dtype=np.float64)
    profile_red_et = np.asarray(et_rep.halation.optical_excess_rgb_profile, dtype=np.float64)[:, 0]
    far_red_et = float(np.mean(profile_red_et[(radii_et >= 150.0) & (radii_et <= 300.0)]))
    assert far_red_et <= 0.008
    assert et_rep.colorimetry.neutral_max_chroma_ab <= 6.5

    # --wb daylight cools 3200K tungsten stock (B > G > R) while --wb as-shot stays neutral
    gray = np.full((16, 16, 3), 0.18, dtype=np.float32)
    res_asshot = eterna_pipe.develop(
        gray, DevelopConfig(samples_per_pixel=8, grain_engine="campbell", wb_mode="as-shot")
    )
    res_day = eterna_pipe.develop(
        gray, DevelopConfig(samples_per_pixel=8, grain_engine="campbell", wb_mode="daylight")
    )
    rgb_asshot = np.mean(res_asshot.srgb_encoded, axis=(0, 1))
    rgb_day = np.mean(res_day.srgb_encoded, axis=(0, 1))
    assert float(np.max(rgb_asshot) - np.min(rgb_asshot)) < 0.04
    assert rgb_day[2] > rgb_day[1] > rgb_day[0]

    # C-41 Darkroom Matrix passes on eterna_500t
    dm = measure_darkroom_matrix("eterna_500t", fast=True, seed=12345)
    dm_suite = BenchmarkSuiteReport(
        generated_utc="2026-01-01T00:00:00Z",
        seed=12345,
        fast_mode=True,
        stocks=(),
        darkroom_matrix=(dm,),
    )
    dm_gates = evaluate_benchmark_gates(dm_suite)
    assert dm_gates
    assert all(g.status == "PASS" for g in dm_gates), [
        (g.name, g.measured, g.target) for g in dm_gates if g.status != "PASS"
    ]


def test_superia_400_sensitometry_4th_layer_and_c41_gates() -> None:
    """Verify Superia X-TRA 400 (AF3-151E) 4th-layer DIR, contrast/chroma, and C-41 gates."""
    from src.benchmark import benchmark_stocks

    superia_pipe = FilmPipeline.from_stock("superia_400")

    assert superia_pipe.stock.is_negative
    assert superia_pipe.stock.has_fourth_layer
    assert superia_pipe.stock.taking_illuminant == "D55"
    assert superia_pipe.stock.neutral_axis_mode == "midgray_anchored"

    suite = benchmark_stocks(["provia_100f", "pro_400h", "superia_400"], fast=True, seed=12345)
    failed = [(g.scope, g.name, g.measured, g.target) for g in suite.gates if g.status == "FAIL"]
    assert not failed, f"Unexpected gate failures: {failed}"
    assert any(
        g.name == "Superia 400 Punchier Chroma > Pro 400H" and g.status == "PASS"
        for g in suite.gates
    )
    assert any(
        g.name == "Superia 400 Firmer Negative Contrast > Pro 400H" and g.status == "PASS"
        for g in suite.gates
    )

    by_key = {report.stock_key: report for report in suite.stocks}
    sup_rep = by_key["superia_400"]
    pro_rep = by_key["pro_400h"]

    assert sup_rep.hd.densitometry_mode == "status_m"
    assert sup_rep.hd.exposure_latitude_stops >= 8.0
    assert sup_rep.hd.datasheet_fit is not None
    assert sup_rep.hd.datasheet_fit.overall_rms_od <= 0.11
    assert sup_rep.hd.datasheet_fit.overall_max_abs_od <= 0.22
    assert 2.5 <= sup_rep.granularity.rms_visual <= 5.5
    assert 48.0 <= sup_rep.mtf.mtf_50_freq_cymm <= 68.0
    assert sup_rep.colorimetry.fourth_layer_dir is not None
    assert sup_rep.colorimetry.fourth_layer_dir.neutral_max_inh_abs < 1e-3
    assert sup_rep.colorimetry.fourth_layer_dir.cyan_red_inh_delta >= 0.015
    assert sup_rep.colorimetry.neutral_max_chroma_ab <= 6.0
    assert (
        sup_rep.colorimetry.colorchecker_mean_chroma_ratio
        > pro_rep.colorimetry.colorchecker_mean_chroma_ratio + 0.08
    )
    assert sup_rep.hd.gamma_max > pro_rep.hd.gamma_max + 0.03

    # C-41 Darkroom Matrix passes on superia_400
    dm = measure_darkroom_matrix("superia_400", fast=True, seed=12345)
    dm_suite = BenchmarkSuiteReport(
        generated_utc="2026-01-01T00:00:00Z",
        seed=12345,
        fast_mode=True,
        stocks=(),
        darkroom_matrix=(dm,),
    )
    dm_gates = evaluate_benchmark_gates(dm_suite)
    assert dm_gates
    assert all(g.status == "PASS" for g in dm_gates), [
        (g.name, g.measured, g.target) for g in dm_gates if g.status != "PASS"
    ]


def _make_dummy_patch(name: str, rgb: tuple[float, float, float]) -> ColorPatchAudit:
    """Build a minimal `ColorPatchAudit` carrying encoded output sRGB for gate unit tests."""
    return ColorPatchAudit(
        name=name,
        category="colorchecker_neutral",
        input_linear_srgb=rgb,
        output_linear_display_rgb=rgb,
        output_srgb_encoded=rgb,
        unclipped_linear_srgb=rgb,
        cmy_net_density=(0.5, 0.5, 0.5),
        delta_e_2000=0.0,
        hue_shift_deg=0.0,
        clipping_hue_twist_deg=0.0,
        chroma_in=0.0,
        chroma_out=0.0,
        is_out_of_srgb_gamut=False,
    )


def test_blindspot_gates_catch_c41_regressions() -> None:
    """Verify newly added gates pass healthy metrics and FAIL on each historical C-41 defect."""
    empty_err = HDRegionError(rms_od=0.02, max_abs_od=0.04, n_points=5)
    ch_audit = HDChannelFitAudit(
        channel="red",
        overall=empty_err,
        toe=empty_err,
        midscale=empty_err,
        shoulder=empty_err,
        d_max_measured=2.0,
        d_max_datasheet=2.0,
    )
    log_h = (-1.0, -0.25, 0.0, 0.25, 1.0)
    ref_curve = (0.50, 0.90, 1.07, 1.24, 1.65)
    fit_ok = HDDatasheetFitResult(
        source="synthetic",
        midgray_log10_h=0.0,
        channels=(ch_audit, replace(ch_audit, channel="green"), replace(ch_audit, channel="blue")),
        overall_rms_od=0.03,
        overall_max_abs_od=0.06,
        datasheet_log10_h=log_h,
        datasheet_density_rgb=(ref_curve, ref_curve, ref_curve),
    )
    hd_ok = HDCharacteristicResult(
        log10_h=log_h,
        exposure_linear=(0.018, 0.10, 0.18, 0.32, 1.8),
        ev_relative=(-3.32, -0.83, 0.0, 0.83, 3.32),
        density_c=ref_curve,
        density_m=ref_curve,
        density_y=ref_curve,
        density_visual=ref_curve,
        d_min_visual=0.50,
        d_max_visual=2.03,
        d_min_cmy=(0.50, 0.50, 0.50),
        d_max_cmy=(2.31, 2.31, 2.31),
        midgray_density_visual=1.07,
        midgray_density_cmy=(1.07, 1.07, 1.07),
        gamma_midscale=0.58,
        gamma_midscale_cmy=(0.58, 0.58, 0.58),
        gamma_max=0.68,
        exposure_latitude_stops=8.5,
        log10_h_latitude_low=-1.0,
        log10_h_latitude_high=1.5,
        max_channel_mismatch_od=0.10,
        exposure_at_net_d1=0.16,
        densitometry_mode="status_m",
        midgray_log10_h=0.0,
        datasheet_fit=fit_ok,
    )
    gran_ok = GranularityResult(
        aperture_diameter_um=48.0,
        sample_pitch_um=0.25,
        patch_size_px=256,
        exposure_at_net_d1=0.16,
        measured_net_density_visual=1.0,
        rms_visual=4.1,
        rms_cmy=(4.1, 4.1, 4.1),
        datasheet_rms_target=4,
        selwyn_formats=(),
        selwyn_ratio_apsc_to_35mm=1.45,
        selwyn_ratio_645_to_35mm=0.67,
    )
    mtf_ok = SlantedEdgeMTFResult(
        pixel_pitch_um=3.0,
        edge_angle_deg=5.0,
        frequencies_cymm=(1.0, 10.0, 40.0),
        mtf_visual=(1.0, 1.02, 0.5),
        mtf_red=(1.0, 1.0, 0.4),
        mtf_green=(1.0, 1.02, 0.5),
        mtf_blue=(1.0, 1.04, 0.6),
        mackie_peak_5_15_cymm=1.02,
        mackie_peak_freq_cymm=10.0,
        mackie_boost_over_optics_5_15=0.05,
        mtf_at_10_cymm=1.02,
        mtf_at_30_cymm=0.70,
        mtf_at_50_cymm=0.40,
        mtf_50_freq_cymm=40.0,
        mtf_50_freq_rgb_cymm=(36.0, 45.0, 62.0),
        optics_energy_conservation_err=0.0,
    )
    hal_ok = HalationProfileResult(
        pixel_pitch_um=3.0,
        point_radius_um=6.0,
        peak_exposure=10.0,
        background_exposure=0.01,
        core_density_visual=2.0,
        bg_density_visual=0.5,
        optical_halo_excess_rgb_30_100=(0.028, 0.014, 0.001),
        optical_halo_r_to_b_ratio=27.0,
        optical_halo_half_reach_um=92.0,
        halo_density_lift_visual_30_100=0.077,
        halo_density_lift_cmy_30_100=(0.144, 0.060, 0.005),
        radii_um=(50.0, 180.0, 240.0),
        optical_excess_rgb_profile=(
            (0.028, 0.014, 0.001),
            (0.009, 0.004, 0.0),
            (0.008, 0.003, 0.0),
        ),
    )
    planckian_ok = PlanckianSweepAuditResult(
        temperatures_k=(3200.0, 5500.0),
        reference_white_k=3200.0,
        points=(),
        neutral_5500k_direct_chroma_ab=0.3,
        neutral_5500k_lut_chroma_ab=0.6,
        neutral_5500k_lut_srgb_spread=0.005,
        direct_max_bend_deg=20.0,
        direct_max_bend_temp_k=5500.0,
        lut_max_bend_deg=35.0,
        lut_max_bend_temp_k=3200.0,
        lut_vs_direct_mean_delta_e2000=3.8,
        lut_vs_direct_max_delta_e2000=5.4,
        is_b_star_monotonic_direct=True,
        is_b_star_monotonic_lut=True,
    )
    col_ok = ColorimetryAuditResult(
        neutral_ramp_exposures=(0.18,),
        neutral_actinic_max_rel_spread=1e-6,
        neutral_srgb_max_spread=0.003,
        neutral_max_chroma_ab=8.5,
        midgray_srgb=(0.465, 0.463, 0.463),
        colorchecker_mean_delta_e2000=4.0,
        colorchecker_mean_chroma_ratio=0.91,
        colorchecker_mean_abs_hue_shift_deg=3.0,
        colorchecker_max_abs_hue_shift_deg=10.0,
        colorchecker_gamut_clip_rate=0.0,
        primary_max_abs_hue_shift_deg=5.0,
        primary_max_clipping_hue_twist_deg=0.03,
        primary_gamut_clip_rate=0.5,
        patches=(
            _make_dummy_patch("White 90%", (0.905, 0.888, 0.877)),
            _make_dummy_patch("Neutral 8", (0.841, 0.829, 0.819)),
            _make_dummy_patch("Neutral 3.5", (0.301, 0.320, 0.328)),
        ),
        colorchecker_tonal_l_star_span=72.8,
        planckian_sweep=planckian_ok,
    )
    report_ok = StockBenchmarkReport(
        stock_key="eterna_500t",
        stock_name="Fujicolor ETERNA 500T",
        stock_code="8573",
        datasheet_ref="KB-501E",
        iso=500,
        d_max_target=2.41,
        rms_granularity_target=4,
        hd=hd_ok,
        granularity=gran_ok,
        mtf=mtf_ok,
        colorimetry=col_ok,
        elapsed_seconds=1.0,
        halation=hal_ok,
        process="C-41",
        neutral_axis_mode="midgray_anchored",
    )

    def _gate_status(
        rep: StockBenchmarkReport,
        gate_name: str,
        cross: tuple[CrossStockSeparationAudit, ...] = (),
    ) -> str:
        suite = BenchmarkSuiteReport(
            generated_utc="2026-12-29T00:00:00Z",
            seed=1,
            fast_mode=False,
            stocks=(rep,),
            cross_stock_separation=cross,
        )
        matches = [g.status for g in evaluate_benchmark_gates(suite) if g.name == gate_name]
        assert matches, f"Gate '{gate_name}' missing"
        return matches[0]

    # Healthy baseline passes every new gate
    assert _gate_status(report_ok, "H&D Mid-Gray Slope") == "PASS"
    assert _gate_status(report_ok, "Halation Spread & Far-Field Cap") == "PASS"
    assert _gate_status(report_ok, "Scanned Tone Span") == "PASS"
    assert _gate_status(report_ok, "Highlight/Shadow Neutral Crossover") == "PASS"
    assert _gate_status(report_ok, "Planckian LUT vs Direct") == "PASS"

    # 1. Mid-gray Blue slope collapse (old ETERNA 500T 0 EV flat spot)
    bad_blue = (0.50, 0.96, 1.07, 1.18, 1.65)
    assert (
        _gate_status(
            replace(report_ok, hd=replace(hd_ok, density_y=bad_blue)), "H&D Mid-Gray Slope"
        )
        == "FAIL"
    )

    # 2. Bloated red halation spread & shadow fog (old ETERNA 500T 290 um / 0.30)
    bad_hal = replace(
        hal_ok,
        optical_halo_half_reach_um=206.0,
        optical_excess_rgb_profile=(
            (0.024, 0.014, 0.001),
            (0.015, 0.006, 0.0),
            (0.014, 0.005, 0.0),
        ),
    )
    assert (
        _gate_status(replace(report_ok, halation=bad_hal), "Halation Spread & Far-Field Cap")
        == "FAIL"
    )

    # 3. Dull, flat scanned whites (old Pro 400H W90=0.809, L*=69.7)
    bad_tone = replace(
        col_ok,
        patches=(_make_dummy_patch("White 90%", (0.809, 0.809, 0.809)),),
        colorchecker_tonal_l_star_span=69.7,
    )
    assert _gate_status(replace(report_ok, colorimetry=bad_tone), "Scanned Tone Span") == "FAIL"

    # 4. Salmon-pink highlight crossover (old ETERNA 500T N8 R-B=+0.073, G-avg=-0.011)
    bad_cross = replace(
        col_ok,
        patches=(
            _make_dummy_patch("White 90%", (0.904, 0.876, 0.858)),
            _make_dummy_patch("Neutral 8", (0.838, 0.791, 0.766)),
            _make_dummy_patch("Neutral 3.5", (0.286, 0.313, 0.332)),
        ),
    )
    assert (
        _gate_status(
            replace(report_ok, colorimetry=bad_cross), "Highlight/Shadow Neutral Crossover"
        )
        == "FAIL"
    )

    # 5. Severe Planckian LUT vs Direct divergence
    bad_ps = replace(planckian_ok, lut_vs_direct_mean_delta_e2000=6.2)
    assert (
        _gate_status(
            replace(report_ok, colorimetry=replace(col_ok, planckian_sweep=bad_ps)),
            "Planckian LUT vs Direct",
        )
        == "FAIL"
    )

    # 6. Cross-stock chroma ceiling catches ETERNA jumping to Provia-like saturation (v2 dCR=-0.014)
    bad_sep = (
        CrossStockSeparationAudit(
            reference_stock="provia_100f",
            comparison_stock="eterna_500t",
            delta_mean_chroma_ratio=-0.014,
            sector_chroma_deltas={},
            delta_peak_gamma=-1.3,
            delta_d_max_visual=-1.2,
            delta_rms_granularity=-3.9,
        ),
    )
    assert _gate_status(report_ok, "ETERNA 500T Muted < Provia Chroma", cross=bad_sep) == "FAIL"
