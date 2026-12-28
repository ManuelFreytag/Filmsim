"""Darkroom control matrix sweeping push/pull, tank agitation, and Stage 5 readout modes."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from src.benchmark.acutance import (
    measure_slanted_edge_mtf,
    measure_spatial_chemistry_boundary,
)
from src.benchmark.colorimetry import measure_colorimetry_audit
from src.benchmark.sensitometry import (
    MIDGRAY_EXPOSURE,
    develop_uniform_patch_strip,
    measure_hd_curve,
)
from src.benchmark.specs import (
    DarkroomAgitationPoint,
    DarkroomMatrixStockResult,
    DarkroomPushPoint,
    DarkroomReadoutPoint,
    DarkroomScanEvPoint,
    HDCharacteristicResult,
    ReferenceSpecs,
    StockBenchmarkReport,
    load_reference_specs,
)
from src.physics.chemistry import AgitationMode
from src.physics.readout import DEFAULT_READOUT_MODE, ReadoutMode, evaluate_readout
from src.physics.spectral import apply_actinic_spectral_lut
from src.physics.spectral_luts import DEFAULT_SPECTRAL_UPSAMPLER
from src.pipeline import FilmPipeline
from src.utils.export import linear_to_srgb

_DEFAULT_SPECS = load_reference_specs()
DARKROOM_PUSH_STOPS: tuple[float, ...] = _DEFAULT_SPECS.darkroom_matrix.push_stops
DARKROOM_AGITATION_MODES: tuple[AgitationMode, ...] = _DEFAULT_SPECS.darkroom_matrix.agitation_modes
DARKROOM_READOUT_MODES: tuple[ReadoutMode, ...] = _DEFAULT_SPECS.darkroom_matrix.readout_modes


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
    start_time = time.perf_counter()
    ref_specs = specs if specs is not None else load_reference_specs()
    preset = ref_specs.presets["fast" if fast else "full"]
    pipeline = FilmPipeline.from_stock(stock_name_or_path, upsampler=upsampler)
    stock = pipeline.stock
    tables = pipeline.spectral_tables
    calibrated = pipeline.calibrated_crystals
    scanner_lb = pipeline.get_readout_tables("scanner")

    def _measure_hd(push: float, agitation: AgitationMode) -> HDCharacteristicResult:
        """Run an H&D curve sweep for one push/agitation pair using the active preset."""
        return measure_hd_curve(
            stock,
            tables,
            scanner_lb,
            calibrated,
            n_steps=preset.hd_n_steps,
            log10_h_min=None,
            log10_h_max=None,
            patch_px=preset.hd_patch_px,
            samples_per_pixel=preset.hd_samples_per_pixel,
            seed=seed,
            push_stops=push,
            agitation=agitation,
        )

    push_stops = ref_specs.darkroom_matrix.push_stops
    agitation_modes = ref_specs.darkroom_matrix.agitation_modes
    readout_modes = ref_specs.darkroom_matrix.readout_modes

    # 1. Push/Pull sweep at rotary agitation
    hd_by_push: dict[float, HDCharacteristicResult] = {}
    for push in push_stops:
        if (
            base_report is not None
            and abs(base_push_stops - push) < 1e-6
            and base_agitation == "rotary"
        ):
            hd_by_push[push] = base_report.hd
        else:
            hd_by_push[push] = _measure_hd(push, "rotary")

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
        for push in push_stops
    )

    # 2. Agitation sweep at nominal push=0.0
    rotary_midgray = hd_by_push[0.0].midgray_density_visual
    agitation_points: list[DarkroomAgitationPoint] = []
    for mode in agitation_modes:
        reuse_base = (
            base_report is not None
            and abs(base_push_stops) < 1e-6
            and base_agitation == mode
            and base_report.spatial_chemistry is not None
        )
        if reuse_base and base_report is not None:
            hd_mode = base_report.hd
            mtf_mode = base_report.mtf
            boundary_mode = base_report.spatial_chemistry
            assert boundary_mode is not None
        else:
            hd_mode = hd_by_push[0.0] if mode == "rotary" else _measure_hd(0.0, mode)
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
            boundary_mode = measure_spatial_chemistry_boundary(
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
                border_contrast_boost_od=boundary_mode.border_contrast_boost_od,
            )
        )

    # 3. Readout sweep at nominal push=0.0, rotary agitation
    readout_points: list[DarkroomReadoutPoint] = []
    for readout_mode in readout_modes:
        if (
            base_report is not None
            and abs(base_push_stops) < 1e-6
            and base_agitation == "rotary"
            and base_readout_mode == readout_mode
        ):
            colorimetry_mode = base_report.colorimetry
        else:
            colorimetry_mode = measure_colorimetry_audit(
                stock,
                tables,
                pipeline.get_readout_tables(readout_mode),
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
                readout_mode=readout_mode,
                colorchecker_mean_chroma_ratio=colorimetry_mode.colorchecker_mean_chroma_ratio,
                neutral_srgb_max_spread=colorimetry_mode.neutral_srgb_max_spread,
                primary_max_clipping_hue_twist_deg=(
                    colorimetry_mode.primary_max_clipping_hue_twist_deg
                ),
                midgray_srgb=colorimetry_mode.midgray_srgb,
            )
        )

    # 4. C-41 virtual scanner --scan-ev sweep & +1 EV / -1 scan-ev cancellation
    scan_ev_points: list[DarkroomScanEvPoint] = []
    scan_ev_cancel_err: float | None = None
    if stock.is_negative:
        patch_px = preset.color_patch_px
        margin = max(2, patch_px // 8)
        probe_exps = np.array(
            [
                [MIDGRAY_EXPOSURE, MIDGRAY_EXPOSURE, MIDGRAY_EXPOSURE],
                [MIDGRAY_EXPOSURE * 2.0, MIDGRAY_EXPOSURE * 2.0, MIDGRAY_EXPOSURE * 2.0],
                [5.0, 5.0, 5.0],
            ],
            dtype=np.float32,
        )
        actinic_probes = np.asarray(
            apply_actinic_spectral_lut(probe_exps[None, :, :], tables, input_color_space="srgb")
        )[0]
        cmy_probes = develop_uniform_patch_strip(
            actinic_probes,
            stock,
            calibrated,
            patch_px=patch_px,
            samples_per_pixel=preset.color_samples_per_pixel,
            seed=seed,
            origin_um=11000.0,
            pixel_pitch_um=5.76,
            push_stops=0.0,
            agitation="rotary",
        )

        def _read_patch_srgb(patch_idx: int, scan_ev_val: float) -> np.ndarray:
            lin = np.asarray(
                evaluate_readout(cmy_probes, scanner_lb, color_space="srgb", scan_ev=scan_ev_val),
                dtype=np.float32,
            )
            srgb = linear_to_srgb(lin)
            x0 = patch_idx * patch_px + margin
            x1 = (patch_idx + 1) * patch_px - margin
            return np.mean(
                srgb[margin : patch_px - margin, x0:x1, :], axis=(0, 1), dtype=np.float64
            )

        nom_mid_srgb = _read_patch_srgb(0, 0.0)
        pulled_p1_srgb = _read_patch_srgb(1, -1.0)
        scan_ev_cancel_err = float(abs(np.mean(pulled_p1_srgb) - np.mean(nom_mid_srgb)))

        for scan_ev_val in ref_specs.darkroom_matrix.scan_ev_stops:
            mid_rgb = _read_patch_srgb(0, scan_ev_val)
            peak_rgb = _read_patch_srgb(2, scan_ev_val)
            scan_ev_points.append(
                DarkroomScanEvPoint(
                    scan_ev=float(scan_ev_val),
                    midgray_srgb=(float(mid_rgb[0]), float(mid_rgb[1]), float(mid_rgb[2])),
                    midgray_luma_srgb=float(np.mean(mid_rgb)),
                    neutral_srgb_max_spread=float(np.max(mid_rgb) - np.min(mid_rgb)),
                    peak_white_srgb=float(np.max(peak_rgb)),
                )
            )

    return DarkroomMatrixStockResult(
        stock_key=stock.key,
        stock_name=stock.name,
        push_points=push_points,
        agitation_points=tuple(agitation_points),
        readout_points=tuple(readout_points),
        elapsed_seconds=time.perf_counter() - start_time,
        process=stock.process,
        scan_ev_points=tuple(scan_ev_points),
        scan_ev_cancel_1ev_err_srgb=scan_ev_cancel_err,
    )
