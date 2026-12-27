"""Darkroom control matrix sweeping push/pull, tank agitation, and Stage 5 readout modes."""

from __future__ import annotations

import math
import time
from pathlib import Path

from src.benchmark.acutance import (
    measure_slanted_edge_mtf,
    measure_spatial_chemistry_boundary,
)
from src.benchmark.colorimetry import measure_colorimetry_audit
from src.benchmark.sensitometry import measure_hd_curve
from src.benchmark.specs import (
    DarkroomAgitationPoint,
    DarkroomMatrixStockResult,
    DarkroomPushPoint,
    DarkroomReadoutPoint,
    HDCharacteristicResult,
    ReferenceSpecs,
    StockBenchmarkReport,
    load_reference_specs,
)
from src.physics.chemistry import AgitationMode
from src.physics.lightbox import DEFAULT_READOUT_MODE, ReadoutMode
from src.physics.spectral_luts import DEFAULT_SPECTRAL_UPSAMPLER
from src.pipeline import E6Pipeline

DARKROOM_PUSH_STOPS: tuple[float, ...] = (-1.0, 0.0, 1.0, 2.0)
DARKROOM_AGITATION_MODES: tuple[AgitationMode, ...] = ("rotary", "intermittent", "stand")
DARKROOM_READOUT_MODES: tuple[ReadoutMode, ...] = ("scanner", "lightbox")


def measure_darkroom_matrix(
    stock_name_or_path: str | Path,
    *,
    base_report: StockBenchmarkReport | None = None,
    base_push_stops: float = 0.0,
    base_agitation: AgitationMode = "rotary",
    base_readout_mode: ReadoutMode = DEFAULT_READOUT_MODE,
    seed: int = 20261215,
    fast: bool = False,
    specs: ReferenceSpecs | None = None,
    upsampler: str | Path = DEFAULT_SPECTRAL_UPSAMPLER,
) -> DarkroomMatrixStockResult:
    """Sweep E-6 push/pull, agitation regimes, and Stage 5 readout modes for one stock.

    Reuses matching nominal measurements from `base_report` when available to avoid redundant
    GPU work while still verifying push speed/contrast scaling, agitation mid-gray invariance
    and Mackie-line lift, and scanner vs. lightbox chroma separation.
    """
    t0 = time.perf_counter()
    ref_specs = specs if specs is not None else load_reference_specs()
    preset = ref_specs.presets["fast" if fast else "full"]
    pipeline = E6Pipeline.from_stock(stock_name_or_path, upsampler=upsampler)
    stock = pipeline.stock
    tables = pipeline.spectral_tables
    calibrated = pipeline.calibrated_crystals
    scanner_lb = pipeline.get_lightbox_tables("scanner")

    # 1. Push/Pull sweep at rotary agitation
    hd_by_push: dict[float, HDCharacteristicResult] = {}
    for push in DARKROOM_PUSH_STOPS:
        if (
            base_report is not None
            and abs(base_push_stops - push) < 1e-6
            and base_agitation == "rotary"
        ):
            hd_by_push[push] = base_report.hd
        else:
            hd_by_push[push] = measure_hd_curve(
                stock,
                tables,
                scanner_lb,
                calibrated,
                n_steps=preset.hd_n_steps,
                log10_h_min=preset.hd_log10_h_min,
                log10_h_max=preset.hd_log10_h_max,
                patch_px=preset.hd_patch_px,
                samples_per_pixel=preset.hd_samples_per_pixel,
                seed=seed,
                push_stops=push,
                agitation="rotary",
            )

    nom_exp_d1 = hd_by_push[0.0].exposure_at_net_d1
    push_points = tuple(
        DarkroomPushPoint(
            push_stops=push,
            midgray_density_visual=hd_by_push[push].midgray_density_visual,
            exposure_at_net_d1=hd_by_push[push].exposure_at_net_d1,
            speed_shift_ev=math.log2(
                max(nom_exp_d1, 1e-9) / max(hd_by_push[push].exposure_at_net_d1, 1e-9)
            ),
            gamma_midscale=hd_by_push[push].gamma_midscale,
            d_max_visual=hd_by_push[push].d_max_visual,
            max_channel_mismatch_od=hd_by_push[push].max_channel_mismatch_od,
        )
        for push in DARKROOM_PUSH_STOPS
    )

    # 2. Agitation sweep at nominal push=0.0
    rotary_midgray = hd_by_push[0.0].midgray_density_visual
    agitation_points: list[DarkroomAgitationPoint] = []
    for mode in DARKROOM_AGITATION_MODES:
        reuse_base = (
            base_report is not None
            and abs(base_push_stops) < 1e-6
            and base_agitation == mode
            and base_report.spatial_chemistry is not None
        )
        if reuse_base and base_report is not None:
            hd_mode = base_report.hd
            mtf_mode = base_report.mtf
            sc_mode = base_report.spatial_chemistry
            assert sc_mode is not None
        else:
            if mode == "rotary":
                hd_mode = hd_by_push[0.0]
            else:
                hd_mode = measure_hd_curve(
                    stock,
                    tables,
                    scanner_lb,
                    calibrated,
                    n_steps=preset.hd_n_steps,
                    log10_h_min=preset.hd_log10_h_min,
                    log10_h_max=preset.hd_log10_h_max,
                    patch_px=preset.hd_patch_px,
                    samples_per_pixel=preset.hd_samples_per_pixel,
                    seed=seed,
                    push_stops=0.0,
                    agitation=mode,
                )
            mtf_mode = measure_slanted_edge_mtf(
                stock,
                tables,
                scanner_lb,
                calibrated,
                hd=hd_mode,
                pixel_pitch_um=preset.mtf_pixel_pitch_um,
                width_px=preset.mtf_width_px,
                height_px=preset.mtf_height_px,
                edge_angle_deg=preset.mtf_edge_angle_deg,
                samples_per_pixel=preset.mtf_samples_per_pixel,
                crystal_realizations=preset.mtf_crystal_realizations,
                seed=seed,
                push_stops=0.0,
                agitation=mode,
            )
            sc_mode = measure_spatial_chemistry_boundary(
                stock,
                tables,
                scanner_lb,
                calibrated,
                samples_per_pixel=preset.color_samples_per_pixel,
                seed=seed,
                push_stops=0.0,
                agitation=mode,
            )
        agitation_points.append(
            DarkroomAgitationPoint(
                agitation=mode,
                midgray_density_visual=hd_mode.midgray_density_visual,
                midgray_delta_vs_rotary_od=hd_mode.midgray_density_visual - rotary_midgray,
                mackie_peak_5_15_cymm=mtf_mode.mackie_peak_5_15_cymm,
                mackie_boost_over_optics_5_15=mtf_mode.mackie_boost_over_optics_5_15,
                mtf_50_freq_cymm=mtf_mode.mtf_50_freq_cymm,
                border_contrast_boost_od=sc_mode.border_contrast_boost_od,
            )
        )

    # 3. Readout sweep at nominal push=0.0, rotary agitation
    readout_points: list[DarkroomReadoutPoint] = []
    for rmode in DARKROOM_READOUT_MODES:
        if (
            base_report is not None
            and abs(base_push_stops) < 1e-6
            and base_agitation == "rotary"
            and base_readout_mode == rmode
        ):
            col_mode = base_report.colorimetry
        else:
            col_mode = measure_colorimetry_audit(
                stock,
                tables,
                pipeline.get_lightbox_tables(rmode),
                calibrated,
                specs=ref_specs,
                patch_px=preset.color_patch_px,
                samples_per_pixel=preset.color_samples_per_pixel,
                seed=seed,
                push_stops=0.0,
                agitation="rotary",
            )
        readout_points.append(
            DarkroomReadoutPoint(
                readout_mode=rmode,
                colorchecker_mean_chroma_ratio=col_mode.colorchecker_mean_chroma_ratio,
                neutral_srgb_max_spread=col_mode.neutral_srgb_max_spread,
                primary_max_clipping_hue_twist_deg=col_mode.primary_max_clipping_hue_twist_deg,
                midgray_srgb=col_mode.midgray_srgb,
            )
        )

    return DarkroomMatrixStockResult(
        stock_key=stock.key,
        stock_name=stock.name,
        push_points=push_points,
        agitation_points=tuple(agitation_points),
        readout_points=tuple(readout_points),
        elapsed_seconds=time.perf_counter() - t0,
    )
