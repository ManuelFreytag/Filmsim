"""Quantitative verification, synthetic test targets, and benchmarking harness for `filmsim`.

Separates datasheet verification, synthetic probes, visual targets, and report rendering cleanly
from core emulsion simulation modules in `src/physics/`.
"""

from __future__ import annotations

import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from src.benchmark.acutance import (
    measure_halation_profile,
    measure_slanted_edge_mtf,
    measure_spatial_chemistry_boundary,
)
from src.benchmark.colorimetry import (
    measure_colorimetry_audit,
    measure_fourth_layer_dir_audit,
    measure_planckian_sweep,
    measure_spectral_upsampling_ground_truth,
)
from src.benchmark.darkroom import measure_darkroom_matrix
from src.benchmark.gates import evaluate_benchmark_gates
from src.benchmark.it8 import (
    default_it8_cache_dir,
    measure_dye_space_it8_check,
    parse_cgats_it8_file,
)
from src.benchmark.reporting import (
    format_markdown_report,
    render_hd_curves_svg,
    render_mtf_curves_svg,
    write_benchmark_artifacts,
)
from src.benchmark.sensitometry import (
    circular_aperture_kernel,
    measure_hd_curve,
    measure_iso10508_granularity,
)
from src.benchmark.specs import (
    BenchmarkPreset,
    BenchmarkSuiteReport,
    ColorimetryAuditResult,
    ColorPatchAudit,
    ColorProbe,
    CrossStockGateRule,
    CrossStockSeparationAudit,
    DarkroomAgitationPoint,
    DarkroomMatrixConfig,
    DarkroomMatrixStockResult,
    DarkroomPushPoint,
    DarkroomReadoutPoint,
    DarkroomScanEvPoint,
    DatasheetReference,
    DensityGranularityPoint,
    DyeSpaceIT8CheckResult,
    FormatSelwynResult,
    FourthLayerDIRAuditResult,
    GateCheckResult,
    GateStatus,
    GateThresholds,
    GranularityResult,
    HalationProfileResult,
    HDChannelFitAudit,
    HDCharacteristicResult,
    HDDatasheetFitResult,
    HDRegionError,
    MemoryColorSectorAudit,
    PlanckianSweepAuditResult,
    PlanckianTemperaturePoint,
    ReferenceSpecs,
    SlantedEdgeMTFResult,
    SpatialChemistryBoundaryResult,
    SpectralUpsamplingAuditResult,
    SpectralUpsamplingSectorError,
    SpectralUpsamplingSetAudit,
    StockBenchmarkReport,
    default_benchmarks_dir,
    load_reference_specs,
)
from src.benchmark.synthetic_target import (
    SyntheticTargetStockResult,
    SyntheticTargetZoneMeasurement,
    generate_synthetic_test_target,
    run_synthetic_target_benchmark,
    write_synthetic_target_tiff,
)
from src.physics.chemistry import AgitationMode
from src.physics.readout import (
    DEFAULT_READOUT_MODE,
    ReadoutMode,
    validate_readout_mode,
)
from src.physics.spectral_luts import DEFAULT_SPECTRAL_UPSAMPLER
from src.pipeline import FilmPipeline


def benchmark_stock(
    stock_name_or_path: str | Path,
    *,
    seed: int = 20261215,
    fast: bool = False,
    specs: ReferenceSpecs | None = None,
    push_stops: float = 0.0,
    agitation: AgitationMode = "rotary",
    upsampler: str | Path = DEFAULT_SPECTRAL_UPSAMPLER,
    readout_mode: ReadoutMode = DEFAULT_READOUT_MODE,
    scan_ev: float = 0.0,
) -> StockBenchmarkReport:
    """Run the full quantitative datasheet benchmark suite for a single film stock."""
    start_time = time.perf_counter()
    resolved_readout = validate_readout_mode(readout_mode)
    ref_specs = specs if specs is not None else load_reference_specs()
    preset = ref_specs.presets["fast" if fast else "full"]
    pipeline = FilmPipeline.from_stock(stock_name_or_path, upsampler=upsampler)
    stock = pipeline.stock
    tables = pipeline.spectral_tables
    readout_tables = pipeline.get_readout_tables(resolved_readout)
    calibrated = pipeline.calibrated_crystals

    hd = measure_hd_curve(
        stock,
        tables,
        readout_tables,
        calibrated,
        n_steps=preset.hd_n_steps,
        log10_h_min=None,
        log10_h_max=None,
        patch_px=preset.hd_patch_px,
        samples_per_pixel=preset.hd_samples_per_pixel,
        seed=seed,
        push_stops=push_stops,
        agitation=agitation,
    )
    granularity = measure_iso10508_granularity(
        stock,
        readout_tables,
        calibrated,
        exposure_at_net_d1=hd.exposure_at_net_d1,
        sample_pitch_um=preset.rms_sample_pitch_um,
        aperture_diameter_um=preset.rms_aperture_diameter_um,
        patch_size_px=preset.rms_patch_size_px,
        selwyn_patch_px=preset.selwyn_patch_px,
        selwyn_ref_long_px=preset.selwyn_ref_long_px,
        selwyn_samples=preset.selwyn_samples_per_pixel,
        seed=seed,
        push_stops=push_stops,
        agitation=agitation,
        hd=hd,
    )
    mtf = measure_slanted_edge_mtf(
        stock,
        tables,
        readout_tables,
        calibrated,
        hd=hd,
        pixel_pitch_um=preset.mtf_pixel_pitch_um,
        width_px=preset.mtf_width_px,
        height_px=preset.mtf_height_px,
        edge_angle_deg=preset.mtf_edge_angle_deg,
        samples_per_pixel=preset.mtf_samples_per_pixel,
        crystal_realizations=preset.mtf_crystal_realizations,
        seed=seed,
        push_stops=push_stops,
        agitation=agitation,
    )
    halation = measure_halation_profile(
        stock,
        tables,
        readout_tables,
        calibrated,
        samples_per_pixel=preset.color_samples_per_pixel,
        seed=seed,
        push_stops=push_stops,
        agitation=agitation,
    )
    spatial_chemistry = measure_spatial_chemistry_boundary(
        stock,
        tables,
        readout_tables,
        calibrated,
        samples_per_pixel=preset.color_samples_per_pixel,
        seed=seed,
        push_stops=push_stops,
        agitation=agitation,
    )
    colorimetry = measure_colorimetry_audit(
        stock,
        tables,
        readout_tables,
        calibrated,
        specs=ref_specs,
        patch_px=preset.color_patch_px,
        samples_per_pixel=preset.color_samples_per_pixel,
        seed=seed,
        push_stops=push_stops,
        agitation=agitation,
        scan_ev=scan_ev,
    )

    return StockBenchmarkReport(
        stock_key=stock.key,
        stock_name=stock.name,
        stock_code=stock.code,
        datasheet_ref=stock.datasheet_ref,
        iso=stock.iso,
        d_max_target=stock.d_max_target,
        rms_granularity_target=stock.rms_granularity,
        hd=hd,
        granularity=granularity,
        mtf=mtf,
        colorimetry=colorimetry,
        elapsed_seconds=time.perf_counter() - start_time,
        halation=halation,
        spatial_chemistry=spatial_chemistry,
        process=stock.process,
        neutral_axis_mode=stock.neutral_axis_mode,
    )


def _compare_stock_pair(
    ref: StockBenchmarkReport,
    comp: StockBenchmarkReport,
) -> CrossStockSeparationAudit:
    """Compute pairwise character, contrast, latitude, grain, and halation separation."""
    ref_sectors = {s.sector: s.mean_chroma_ratio for s in ref.colorimetry.sector_audits}
    comp_sectors = {s.sector: s.mean_chroma_ratio for s in comp.colorimetry.sector_audits}
    sec_deltas = {
        sec: comp_sectors[sec] - ref_sectors[sec] for sec in ref_sectors if sec in comp_sectors
    }
    if ref.halation is not None and comp.halation is not None:
        halo_red_ratio = comp.halation.optical_halo_excess_rgb_30_100[0] / max(
            ref.halation.optical_halo_excess_rgb_30_100[0], 1e-9
        )
        halo_lift_c_delta = (
            comp.halation.halo_density_lift_cmy_30_100[0]
            - ref.halation.halo_density_lift_cmy_30_100[0]
        )
    else:
        halo_red_ratio = 1.0
        halo_lift_c_delta = 0.0

    return CrossStockSeparationAudit(
        reference_stock=ref.stock_key,
        comparison_stock=comp.stock_key,
        delta_mean_chroma_ratio=(
            comp.colorimetry.colorchecker_mean_chroma_ratio
            - ref.colorimetry.colorchecker_mean_chroma_ratio
        ),
        sector_chroma_deltas=sec_deltas,
        delta_peak_gamma=comp.hd.gamma_max - ref.hd.gamma_max,
        delta_d_max_visual=comp.hd.d_max_visual - ref.hd.d_max_visual,
        delta_rms_granularity=comp.granularity.rms_visual - ref.granularity.rms_visual,
        delta_exposure_latitude_stops=(
            comp.hd.exposure_latitude_stops - ref.hd.exposure_latitude_stops
        ),
        ratio_optical_halo_red_30_100=halo_red_ratio,
        delta_halo_density_lift_c_30_100=halo_lift_c_delta,
    )


def compute_cross_stock_separation(
    reports: tuple[StockBenchmarkReport, ...],
    *,
    specs: ReferenceSpecs | None = None,
) -> tuple[CrossStockSeparationAudit, ...]:
    """Compute pairwise stock-character separation deltas against reference and gated pairs."""
    if len(reports) < 2:
        return ()
    by_key = {report.stock_key: report for report in reports}
    ref = by_key.get("provia_100f", reports[0])
    deltas: list[CrossStockSeparationAudit] = []
    seen_pairs: set[tuple[str, str]] = set()
    for comp in reports:
        if comp.stock_key == ref.stock_key:
            continue
        deltas.append(_compare_stock_pair(ref, comp))
        seen_pairs.add((ref.stock_key, comp.stock_key))

    ref_specs = specs if specs is not None else load_reference_specs()
    for rule in ref_specs.cross_stock_gates:
        pair = (rule.reference_stock, rule.comparison_stock)
        if pair in seen_pairs or rule.reference_stock == rule.comparison_stock:
            continue
        if rule.reference_stock in by_key and rule.comparison_stock in by_key:
            deltas.append(
                _compare_stock_pair(by_key[rule.reference_stock], by_key[rule.comparison_stock])
            )
            seen_pairs.add(pair)

    return tuple(deltas)


def benchmark_stocks(
    stock_names: list[str],
    *,
    seed: int = 20261215,
    fast: bool = False,
    specs: ReferenceSpecs | None = None,
    push_stops: float = 0.0,
    agitation: AgitationMode = "rotary",
    upsampler: str | Path = DEFAULT_SPECTRAL_UPSAMPLER,
    readout_mode: ReadoutMode = DEFAULT_READOUT_MODE,
    scan_ev: float = 0.0,
    include_darkroom_matrix: bool = False,
) -> BenchmarkSuiteReport:
    """Run the quantitative benchmark suite across one or more film stocks."""
    resolved_readout = validate_readout_mode(readout_mode)
    ref_specs = specs if specs is not None else load_reference_specs()
    reports = tuple(
        benchmark_stock(
            name,
            seed=seed,
            fast=fast,
            specs=ref_specs,
            push_stops=push_stops,
            agitation=agitation,
            upsampler=upsampler,
            readout_mode=resolved_readout,
            scan_ev=scan_ev,
        )
        for name in stock_names
    )
    resolved_upsampler = (
        reports[0].colorimetry.spectral_upsampling.upsampler_id
        if reports and reports[0].colorimetry.spectral_upsampling is not None
        else str(upsampler)
    )
    darkroom_results = (
        tuple(
            measure_darkroom_matrix(
                name,
                base_report=report,
                base_push_stops=push_stops,
                base_agitation=agitation,
                base_readout_mode=resolved_readout,
                base_scan_ev=scan_ev,
                seed=seed,
                fast=fast,
                specs=ref_specs,
                upsampler=upsampler,
            )
            for name, report in zip(stock_names, reports, strict=True)
        )
        if include_darkroom_matrix
        else ()
    )
    suite = BenchmarkSuiteReport(
        generated_utc=datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        seed=seed,
        fast_mode=fast,
        stocks=reports,
        upsampler=resolved_upsampler,
        push_stops=push_stops,
        agitation=agitation,
        readout_mode=resolved_readout,
        scan_ev=scan_ev,
        cross_stock_separation=compute_cross_stock_separation(reports, specs=ref_specs),
        darkroom_matrix=darkroom_results,
    )
    return replace(suite, gates=evaluate_benchmark_gates(suite, specs=ref_specs))


__all__ = [
    "BenchmarkPreset",
    "BenchmarkSuiteReport",
    "ColorPatchAudit",
    "ColorProbe",
    "ColorimetryAuditResult",
    "CrossStockGateRule",
    "CrossStockSeparationAudit",
    "DarkroomAgitationPoint",
    "DarkroomMatrixConfig",
    "DarkroomMatrixStockResult",
    "DarkroomPushPoint",
    "DarkroomReadoutPoint",
    "DarkroomScanEvPoint",
    "DatasheetReference",
    "DensityGranularityPoint",
    "DyeSpaceIT8CheckResult",
    "FormatSelwynResult",
    "FourthLayerDIRAuditResult",
    "GateCheckResult",
    "GateStatus",
    "GateThresholds",
    "GranularityResult",
    "HDChannelFitAudit",
    "HDCharacteristicResult",
    "HDDatasheetFitResult",
    "HDRegionError",
    "HalationProfileResult",
    "MemoryColorSectorAudit",
    "PlanckianSweepAuditResult",
    "PlanckianTemperaturePoint",
    "ReferenceSpecs",
    "SlantedEdgeMTFResult",
    "SpatialChemistryBoundaryResult",
    "SpectralUpsamplingAuditResult",
    "SpectralUpsamplingSectorError",
    "SpectralUpsamplingSetAudit",
    "StockBenchmarkReport",
    "SyntheticTargetStockResult",
    "SyntheticTargetZoneMeasurement",
    "benchmark_stock",
    "benchmark_stocks",
    "circular_aperture_kernel",
    "compute_cross_stock_separation",
    "default_benchmarks_dir",
    "default_it8_cache_dir",
    "evaluate_benchmark_gates",
    "format_markdown_report",
    "generate_synthetic_test_target",
    "load_reference_specs",
    "measure_colorimetry_audit",
    "measure_darkroom_matrix",
    "measure_dye_space_it8_check",
    "measure_fourth_layer_dir_audit",
    "measure_halation_profile",
    "measure_hd_curve",
    "measure_iso10508_granularity",
    "measure_planckian_sweep",
    "measure_slanted_edge_mtf",
    "measure_spatial_chemistry_boundary",
    "measure_spectral_upsampling_ground_truth",
    "parse_cgats_it8_file",
    "render_hd_curves_svg",
    "render_mtf_curves_svg",
    "run_synthetic_target_benchmark",
    "write_benchmark_artifacts",
    "write_synthetic_target_tiff",
]
