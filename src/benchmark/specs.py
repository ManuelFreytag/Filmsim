"""Benchmark configuration, YAML reference datasheet loader, and typed result models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import yaml

from src.physics.chemistry import AgitationMode
from src.physics.readout import DEFAULT_READOUT_MODE, ReadoutMode
from src.utils.stocks import DensitometryMode, NeutralAxisMode

GateStatus = Literal["PASS", "FAIL", "SKIP"]


@dataclass(frozen=True)
class DatasheetReference:
    """Published manufacturer sensitometric targets for side-by-side verification."""

    ref: str
    d_min: float
    d_max: float
    rms_granularity: int
    gamma_low: float
    gamma_high: float
    mtf_50_cymm: float
    process: str = "E-6"
    latitude_min_stops: float | None = None


@dataclass(frozen=True)
class CrossStockGateRule:
    """Declarative cross-stock character-separation gate loaded from YAML."""

    reference_stock: str
    comparison_stock: str
    name: str
    metric: str
    operator: Literal[">=", "<=", ">", "<", "abs_le"]
    threshold: float
    fast_threshold: float | None = None
    secondary_metric: str | None = None
    secondary_operator: Literal[">=", "<=", ">", "<", "abs_le"] | None = None
    secondary_threshold: float | None = None


@dataclass(frozen=True)
class ColorProbe:
    """Named linear D65 sRGB color probe used in saturated gamut-stress audits."""

    name: str
    rgb: tuple[float, float, float]


@dataclass(frozen=True)
class BenchmarkPreset:
    """Sampling dimensions and Monte Carlo ray counts for a benchmark run."""

    hd_n_steps: int
    hd_patch_px: int
    hd_samples_per_pixel: int
    rms_aperture_diameter_um: float
    rms_sample_pitch_um: float
    rms_patch_size_px: int
    selwyn_patch_px: int
    selwyn_ref_long_px: int
    selwyn_samples_per_pixel: int
    mtf_pixel_pitch_um: float
    mtf_width_px: int
    mtf_height_px: int
    mtf_edge_angle_deg: float
    mtf_samples_per_pixel: int
    mtf_crystal_realizations: int
    color_patch_px: int
    color_samples_per_pixel: int


@dataclass(frozen=True)
class DarkroomMatrixConfig:
    """Declarative sweep axes for the darkroom control matrix."""

    push_stops: tuple[float, ...]
    agitation_modes: tuple[AgitationMode, ...]
    readout_modes: tuple[ReadoutMode, ...]
    scan_ev_stops: tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0)


@dataclass(frozen=True)
class GateThresholds:
    """Declarative numeric tolerances for PASS/FAIL benchmark gate evaluation."""

    hd_datasheet_rms_max_od: float
    hd_datasheet_max_err_od: float
    d_max_tol_od: float
    gamma_tol: float
    active_channel_mismatch_max_od: float
    rms_granularity_tol_full: float
    rms_granularity_tol_fast: float
    selwyn_apsc_ratio_min: float
    selwyn_645_ratio_min: float
    selwyn_645_ratio_max: float
    optics_energy_err_max: float
    mackie_boost_min: float
    mtf_50_tol_cymm: float
    neutral_srgb_spread_max: float
    neutral_actinic_rel_spread_max: float
    clipping_hue_twist_max_deg: float
    darkroom_push1_speed_tol_ev: float
    darkroom_agitation_midgray_tol_od: float
    darkroom_scanner_chroma_lift_min: float
    fourth_layer_neutral_inh_max: float = 1.0e-3
    fourth_layer_cyan_red_inh_delta_min: float = 0.015
    darkroom_scan_ev_cancel_tol_srgb: float = 0.06
    darkroom_scan_ev_peak_srgb_max: float = 0.995
    c41_lightbox_orange_rb_delta_min: float = 0.08
    hd_midgray_slope_rel_err_max: float = 0.20
    halation_half_reach_max_um: float = 160.0
    halation_far_red_excess_max: float = 0.012
    scanner_white90_min_srgb: float = 0.835
    scanner_white90_max_srgb: float = 0.960
    scanner_tonal_l_star_span_min: float = 70.0
    crossover_highlight_rb_max: float = 0.045
    crossover_highlight_grb_max: float = 0.006
    crossover_midshadow_rb_max: float = 0.045
    crossover_neutral_chroma_max: float = 10.0
    planckian_lut_mean_de_max: float = 5.0
    planckian_lut_max_de_max: float = 10.0


@dataclass(frozen=True)
class ReferenceSpecs:
    """Loaded verification reference data (datasheets, probes, thresholds, and presets)."""

    datasheets: dict[str, DatasheetReference]
    colorchecker_24_names: tuple[str, ...]
    colorchecker_24_linear_srgb: np.ndarray
    saturated_primary_probes: tuple[ColorProbe, ...]
    presets: dict[str, BenchmarkPreset]
    memory_color_sectors: dict[str, tuple[str, ...]]
    pmc_skin_foliage_sectors: dict[str, str]
    planckian_temperatures_k: tuple[float, ...]
    darkroom_matrix: DarkroomMatrixConfig
    gate_thresholds: GateThresholds
    cross_stock_gates: tuple[CrossStockGateRule, ...] = ()


@dataclass(frozen=True)
class HDRegionError:
    """RMS and peak absolute optical-density tracking error over one H&D density band."""

    rms_od: float
    max_abs_od: float
    n_points: int


@dataclass(frozen=True)
class HDChannelFitAudit:
    """Per-channel datasheet H&D curve tracking errors split by tone region."""

    channel: str
    overall: HDRegionError
    toe: HDRegionError
    midscale: HDRegionError
    shoulder: HDRegionError
    d_max_measured: float
    d_max_datasheet: float


@dataclass(frozen=True)
class HDDatasheetFitResult:
    """Full-curve ISO 5-3 tracking audit against digitized datasheet H&D curves."""

    source: str
    midgray_log10_h: float
    channels: tuple[HDChannelFitAudit, HDChannelFitAudit, HDChannelFitAudit]
    overall_rms_od: float
    overall_max_abs_od: float
    datasheet_log10_h: tuple[float, ...]
    datasheet_density_rgb: tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]


@dataclass(frozen=True)
class HDCharacteristicResult:
    """41-step sensitometric H&D characteristic curve measurements for one stock."""

    log10_h: tuple[float, ...]
    exposure_linear: tuple[float, ...]
    ev_relative: tuple[float, ...]
    density_c: tuple[float, ...]
    density_m: tuple[float, ...]
    density_y: tuple[float, ...]
    density_visual: tuple[float, ...]
    d_min_visual: float
    d_max_visual: float
    d_min_cmy: tuple[float, float, float]
    d_max_cmy: tuple[float, float, float]
    midgray_density_visual: float
    midgray_density_cmy: tuple[float, float, float]
    gamma_midscale: float
    gamma_midscale_cmy: tuple[float, float, float]
    gamma_max: float
    exposure_latitude_stops: float
    log10_h_latitude_low: float
    log10_h_latitude_high: float
    max_channel_mismatch_od: float
    exposure_at_net_d1: float
    densitometry_mode: DensitometryMode = "status_a"
    midgray_log10_h: float | None = None
    datasheet_fit: HDDatasheetFitResult | None = None


@dataclass(frozen=True)
class FormatSelwynResult:
    """Per-format Selwyn granularity statistics at a fixed reference frame resolution."""

    film_format: str
    film_long_mm: float
    pixel_pitch_um: float
    mean_net_density_visual: float
    sigma_density_visual: float
    rms_per_pixel: float
    selwyn_g_od_um: float


@dataclass(frozen=True)
class DensityGranularityPoint:
    """ISO 10508 diffuse RMS granularity sampled at a single target net density level."""

    label: str
    target_net_density: float
    measured_net_density_visual: float
    rms_visual: float
    exposure_linear: float


@dataclass(frozen=True)
class GranularityResult:
    """ISO 10508 diffuse RMS granularity (48.0 um aperture), NPS texture, and Selwyn scaling."""

    aperture_diameter_um: float
    sample_pitch_um: float
    patch_size_px: int
    exposure_at_net_d1: float
    measured_net_density_visual: float
    rms_visual: float
    rms_cmy: tuple[float, float, float]
    datasheet_rms_target: int
    selwyn_formats: tuple[FormatSelwynResult, ...]
    selwyn_ratio_apsc_to_35mm: float
    selwyn_ratio_645_to_35mm: float
    nps_low_10_40: float = 0.0
    nps_mid_40_100: float = 0.0
    nps_high_100_250: float = 0.0
    nps_coarse_to_fine_ratio: float = 0.0
    multi_density_rms: tuple[DensityGranularityPoint, ...] = ()


@dataclass(frozen=True)
class SlantedEdgeMTFResult:
    """ISO 12233 slanted-edge spatial frequency response (1-120 cy/mm) and optics check."""

    pixel_pitch_um: float
    edge_angle_deg: float
    frequencies_cymm: tuple[float, ...]
    mtf_visual: tuple[float, ...]
    mtf_red: tuple[float, ...]
    mtf_green: tuple[float, ...]
    mtf_blue: tuple[float, ...]
    mackie_peak_5_15_cymm: float
    mackie_peak_freq_cymm: float
    mackie_boost_over_optics_5_15: float
    mtf_at_10_cymm: float
    mtf_at_30_cymm: float
    mtf_at_50_cymm: float
    mtf_50_freq_cymm: float
    mtf_50_freq_rgb_cymm: tuple[float, float, float]
    optics_energy_conservation_err: float


@dataclass(frozen=True)
class ColorPatchAudit:
    """Colorimetric evaluation of a single synthetic ColorChecker or primary probe patch."""

    name: str
    category: str
    input_linear_srgb: tuple[float, float, float]
    output_linear_display_rgb: tuple[float, float, float]
    output_srgb_encoded: tuple[float, float, float]
    unclipped_linear_srgb: tuple[float, float, float]
    cmy_net_density: tuple[float, float, float]
    delta_e_2000: float
    hue_shift_deg: float
    clipping_hue_twist_deg: float
    chroma_in: float
    chroma_out: float
    is_out_of_srgb_gamut: bool


@dataclass(frozen=True)
class MemoryColorSectorAudit:
    """Stock-character hue, chroma, and tonal response aggregated over one memory-color sector."""

    sector: str
    n_patches: int
    mean_chroma_ratio: float
    mean_hue_shift_deg: float
    mean_abs_hue_shift_deg: float
    mean_delta_l_star: float
    tonal_l_star_span: float


@dataclass(frozen=True)
class PlanckianTemperaturePoint:
    """Single blackbody color-temperature sample developed via direct 36-band vs Stage 1 LUT."""

    temperature_k: float
    direct_srgb: tuple[float, float, float]
    lut_srgb: tuple[float, float, float]
    direct_lab: tuple[float, float, float]
    lut_lab: tuple[float, float, float]
    lut_vs_direct_delta_e2000: float


@dataclass(frozen=True)
class PlanckianSweepAuditResult:
    """2700 K–12000 K Planckian illuminant sweep anchored to 5500 K daylight balance."""

    temperatures_k: tuple[float, ...]
    reference_white_k: float
    points: tuple[PlanckianTemperaturePoint, ...]
    neutral_5500k_direct_chroma_ab: float
    neutral_5500k_lut_chroma_ab: float
    neutral_5500k_lut_srgb_spread: float
    direct_max_bend_deg: float
    direct_max_bend_temp_k: float
    lut_max_bend_deg: float
    lut_max_bend_temp_k: float
    lut_vs_direct_mean_delta_e2000: float
    lut_vs_direct_max_delta_e2000: float
    is_b_star_monotonic_direct: bool
    is_b_star_monotonic_lut: bool


@dataclass(frozen=True)
class SpectralUpsamplingSectorError:
    """Stage 1 spectral upsampling error aggregated over one memory-color sector."""

    sector: str
    n_patches: int
    rms_stop_err: float
    max_abs_stop_err: float
    pipeline_mean_delta_e2000: float
    pipeline_max_delta_e2000: float
    worst_patch_name: str


@dataclass(frozen=True)
class SpectralUpsamplingSetAudit:
    """Stage 1 ground-truth accuracy on one measured reflectance dataset."""

    dataset_name: str
    n_patches: int
    mean_abs_stop_err_rgb: tuple[float, float, float]
    rms_stop_err_rgb: tuple[float, float, float]
    max_abs_stop_err_rgb: tuple[float, float, float]
    mean_abs_stop_err: float
    rms_stop_err: float
    max_abs_stop_err: float
    pipeline_mean_delta_e2000: float
    pipeline_rms_delta_e2000: float
    pipeline_max_delta_e2000: float
    worst_patch_name: str
    worst_patch_delta_e2000: float
    illuminant: str = "D65"
    sector_breakdown: tuple[SpectralUpsamplingSectorError, ...] = ()


@dataclass(frozen=True)
class SpectralUpsamplingAuditResult:
    """Stage 1 spectral upsampling ground-truth audit across measured reflectance sets."""

    upsampler_id: str
    lut_sha256: str
    colorchecker_24: SpectralUpsamplingSetAudit
    skin_foliage_heldout: SpectralUpsamplingSetAudit
    non_d65_illuminants: tuple[SpectralUpsamplingSetAudit, ...] = ()


@dataclass(frozen=True)
class DyeSpaceIT8CheckResult:
    """Optional Beer-Lambert dye-space cross-check against a measured IT8.7/1 target."""

    target_id: str
    standard: str
    source_path: str
    sha256: str
    n_patches: int
    n_neutral_patches: int
    neutral_mean_delta_e2000: float
    neutral_max_chroma_ab: float
    dye_reconstruction_mean_delta_e2000: float
    dye_reconstruction_p95_delta_e2000: float
    gamut_area_ratio: float
    within_3de_fraction: float


@dataclass(frozen=True)
class FourthLayerDIRAuditResult:
    """Verification audit for Fujifilm's 4th cyan-sensitive DIR chemistry layer."""

    neutral_max_srgb_delta: float
    neutral_max_inh_abs: float
    cyan_fourth_layer_to_red_ratio: float
    cyan_red_inh_delta: float
    cyan_green_inh_delta: float
    cyan_srgb_delta_e2000: float


@dataclass(frozen=True)
class ColorimetryAuditResult:
    """24-patch ColorChecker, neutral ramp, Planckian sweep, and saturated primary gamut audit."""

    neutral_ramp_exposures: tuple[float, ...]
    neutral_actinic_max_rel_spread: float
    neutral_srgb_max_spread: float
    neutral_max_chroma_ab: float
    midgray_srgb: tuple[float, float, float]
    colorchecker_mean_delta_e2000: float
    colorchecker_mean_chroma_ratio: float
    colorchecker_mean_abs_hue_shift_deg: float
    colorchecker_max_abs_hue_shift_deg: float
    colorchecker_gamut_clip_rate: float
    primary_max_abs_hue_shift_deg: float
    primary_max_clipping_hue_twist_deg: float
    primary_gamut_clip_rate: float
    patches: tuple[ColorPatchAudit, ...]
    spectral_upsampling: SpectralUpsamplingAuditResult | None = None
    colorchecker_tonal_l_star_span: float = 0.0
    sector_audits: tuple[MemoryColorSectorAudit, ...] = ()
    planckian_sweep: PlanckianSweepAuditResult | None = None
    dye_space_check: DyeSpaceIT8CheckResult | None = None
    fourth_layer_dir: FourthLayerDIRAuditResult | None = None


@dataclass(frozen=True)
class HalationProfileResult:
    """Radial HDR specular halation and highlight-shoulder readout for a point light on black."""

    pixel_pitch_um: float
    point_radius_um: float
    peak_exposure: float
    background_exposure: float
    core_density_visual: float
    bg_density_visual: float
    optical_halo_excess_rgb_30_100: tuple[float, float, float]
    optical_halo_r_to_b_ratio: float
    optical_halo_half_reach_um: float
    halo_density_lift_visual_30_100: float
    halo_density_lift_cmy_30_100: tuple[float, float, float]
    radii_um: tuple[float, ...]
    optical_excess_rgb_profile: tuple[tuple[float, float, float], ...]


@dataclass(frozen=True)
class SpatialChemistryBoundaryResult:
    """2D First-Developer Mackie-line and inter-image boundary check without optical blur."""

    pixel_pitch_um: float
    dark_interior_d_visual: float
    dark_edge_d_visual: float
    bright_interior_d_visual: float
    bright_edge_d_visual: float
    dark_edge_density_shift_od: float
    bright_edge_density_shift_od: float
    border_contrast_boost_od: float
    dev_activity_edge_delta: float
    chroma_max_edge_shift_od: float
    red_side_cmy_edge_shift_od: tuple[float, float, float]
    green_side_cmy_edge_shift_od: tuple[float, float, float]


@dataclass(frozen=True)
class StockBenchmarkReport:
    """Complete quantitative sensitometry, granularity, MTF, and colorimetry report."""

    stock_key: str
    stock_name: str
    stock_code: str
    datasheet_ref: str
    iso: int
    d_max_target: float
    rms_granularity_target: int
    hd: HDCharacteristicResult
    granularity: GranularityResult
    mtf: SlantedEdgeMTFResult
    colorimetry: ColorimetryAuditResult
    elapsed_seconds: float
    halation: HalationProfileResult | None = None
    spatial_chemistry: SpatialChemistryBoundaryResult | None = None
    process: str = "E-6"
    neutral_axis_mode: NeutralAxisMode = "full_ramp"


@dataclass(frozen=True)
class CrossStockSeparationAudit:
    """Pairwise stock-character separation deltas between a comparison and reference stock."""

    reference_stock: str
    comparison_stock: str
    delta_mean_chroma_ratio: float
    sector_chroma_deltas: dict[str, float]
    delta_peak_gamma: float
    delta_d_max_visual: float
    delta_rms_granularity: float
    delta_exposure_latitude_stops: float = 0.0
    ratio_optical_halo_red_30_100: float = 1.0
    delta_halo_density_lift_c_30_100: float = 0.0


@dataclass(frozen=True)
class GateCheckResult:
    """Single quantitative PASS/FAIL/SKIP verification check against a physical gate."""

    pillar: str
    name: str
    status: GateStatus
    measured: str
    target: str
    scope: str = "suite"
    detail: str = ""


@dataclass(frozen=True)
class DarkroomPushPoint:
    """Sensitometric response for one E-6 First-Developer push/pull stop setting."""

    push_stops: float
    midgray_density_visual: float
    exposure_at_net_d1: float
    speed_shift_ev: float
    gamma_midscale: float
    d_max_visual: float
    max_channel_mismatch_od: float


@dataclass(frozen=True)
class DarkroomAgitationPoint:
    """Mid-gray invariance and Mackie-line acutance response for one agitation regime."""

    agitation: AgitationMode
    midgray_density_visual: float
    midgray_delta_vs_rotary_od: float
    mackie_peak_5_15_cymm: float
    mackie_boost_over_optics_5_15: float
    mtf_50_freq_cymm: float
    border_contrast_boost_od: float


@dataclass(frozen=True)
class DarkroomReadoutPoint:
    """ColorChecker chroma and safety-rail response for one Stage 5 readout mode."""

    readout_mode: ReadoutMode
    colorchecker_mean_chroma_ratio: float
    neutral_srgb_max_spread: float
    primary_max_clipping_hue_twist_deg: float
    midgray_srgb: tuple[float, float, float]


@dataclass(frozen=True)
class DarkroomScanEvPoint:
    """C-41 virtual scanner `--scan-ev` printer-light offset response for one stop setting."""

    scan_ev: float
    midgray_srgb: tuple[float, float, float]
    midgray_luma_srgb: float
    neutral_srgb_max_spread: float
    peak_white_srgb: float


@dataclass(frozen=True)
class DarkroomMatrixStockResult:
    """Darkroom control matrix sweep across push/pull, agitation, readout, and scan-ev."""

    stock_key: str
    stock_name: str
    push_points: tuple[DarkroomPushPoint, ...]
    agitation_points: tuple[DarkroomAgitationPoint, ...]
    readout_points: tuple[DarkroomReadoutPoint, ...]
    elapsed_seconds: float
    process: str = "E-6"
    scan_ev_points: tuple[DarkroomScanEvPoint, ...] = ()
    scan_ev_cancel_1ev_err_srgb: float | None = None


@dataclass(frozen=True)
class BenchmarkSuiteReport:
    """Collection of per-stock quantitative reports with reproducible run metadata."""

    generated_utc: str
    seed: int
    fast_mode: bool
    stocks: tuple[StockBenchmarkReport, ...]
    upsampler: str = "arctic2026"
    push_stops: float = 0.0
    agitation: AgitationMode = "rotary"
    readout_mode: ReadoutMode = DEFAULT_READOUT_MODE
    scan_ev: float = 0.0
    cross_stock_separation: tuple[CrossStockSeparationAudit, ...] = ()
    gates: tuple[GateCheckResult, ...] = ()
    darkroom_matrix: tuple[DarkroomMatrixStockResult, ...] = ()

    def to_dict(self) -> dict:
        """Convert the full benchmark suite report into a JSON-serializable dict."""
        return asdict(self)


def default_benchmarks_dir() -> Path:
    """Locate the bundled benchmark directory containing reference YAML files."""
    return Path(__file__).resolve().parent


@lru_cache(maxsize=4)
def _load_reference_specs_cached(resolved_path: str) -> ReferenceSpecs:
    """Load and parse reference YAML specs from a resolved filesystem path."""
    yaml_path = Path(resolved_path)
    with yaml_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    datasheets = {
        key: DatasheetReference(
            ref=str(val["ref"]),
            d_min=float(val["d_min"]),
            d_max=float(val["d_max"]),
            rms_granularity=int(val["rms_granularity"]),
            gamma_low=float(val["gamma_low"]),
            gamma_high=float(val["gamma_high"]),
            mtf_50_cymm=float(val["mtf_50_cymm"]),
            process=str(val.get("process", "E-6")),
            latitude_min_stops=(
                float(val["latitude_min_stops"])
                if val.get("latitude_min_stops") is not None
                else None
            ),
        )
        for key, val in raw["datasheets"].items()
    }
    probes = tuple(
        ColorProbe(
            name=str(item["name"]),
            rgb=(float(item["rgb"][0]), float(item["rgb"][1]), float(item["rgb"][2])),
        )
        for item in raw["saturated_primary_probes"]
    )
    presets = {
        name: BenchmarkPreset(
            hd_n_steps=int(cfg["hd_n_steps"]),
            hd_patch_px=int(cfg["hd_patch_px"]),
            hd_samples_per_pixel=int(cfg["hd_samples_per_pixel"]),
            rms_aperture_diameter_um=float(cfg["rms_aperture_diameter_um"]),
            rms_sample_pitch_um=float(cfg["rms_sample_pitch_um"]),
            rms_patch_size_px=int(cfg["rms_patch_size_px"]),
            selwyn_patch_px=int(cfg["selwyn_patch_px"]),
            selwyn_ref_long_px=int(cfg["selwyn_ref_long_px"]),
            selwyn_samples_per_pixel=int(cfg["selwyn_samples_per_pixel"]),
            mtf_pixel_pitch_um=float(cfg["mtf_pixel_pitch_um"]),
            mtf_width_px=int(cfg["mtf_width_px"]),
            mtf_height_px=int(cfg["mtf_height_px"]),
            mtf_edge_angle_deg=float(cfg["mtf_edge_angle_deg"]),
            mtf_samples_per_pixel=int(cfg["mtf_samples_per_pixel"]),
            mtf_crystal_realizations=int(cfg["mtf_crystal_realizations"]),
            color_patch_px=int(cfg["color_patch_px"]),
            color_samples_per_pixel=int(cfg["color_samples_per_pixel"]),
        )
        for name, cfg in raw["presets"].items()
    }

    raw_sectors = raw.get("memory_color_sectors") or {}
    memory_color_sectors = {
        str(sector): tuple(str(name) for name in names) for sector, names in raw_sectors.items()
    }

    colorchecker_entries = raw["colorchecker_24"]
    colorchecker_names = tuple(str(item["name"]) for item in colorchecker_entries)
    colorchecker_rgb = np.array(
        [[float(channel) for channel in item["rgb"]] for item in colorchecker_entries],
        dtype=np.float32,
    )
    pmc_sectors = {
        str(name): str(sector) for name, sector in raw["pmc_skin_foliage_sectors"].items()
    }
    planckian_temps = tuple(float(temp) for temp in raw["planckian_temperatures_k"])
    dm_raw = raw["darkroom_matrix"]
    darkroom_cfg = DarkroomMatrixConfig(
        push_stops=tuple(float(val) for val in dm_raw["push_stops"]),
        agitation_modes=tuple(dm_raw["agitation_modes"]),
        readout_modes=tuple(dm_raw["readout_modes"]),
        scan_ev_stops=tuple(
            float(val) for val in dm_raw.get("scan_ev_stops", [-2.0, -1.0, 0.0, 1.0, 2.0])
        ),
    )
    gt_raw = raw["gate_thresholds"]
    gate_thresholds = GateThresholds(
        **{
            field_name: float(gt_raw[field_name])
            for field_name in GateThresholds.__dataclass_fields__
            if field_name in gt_raw
        }
    )
    raw_cross_gates = raw.get("cross_stock_gates") or []
    cross_stock_gates = tuple(
        CrossStockGateRule(
            reference_stock=str(item["reference_stock"]),
            comparison_stock=str(item["comparison_stock"]),
            name=str(item["name"]),
            metric=str(item["metric"]),
            operator=item["operator"],
            threshold=float(item["threshold"]),
            fast_threshold=(
                float(item["fast_threshold"]) if item.get("fast_threshold") is not None else None
            ),
            secondary_metric=(
                str(item["secondary_metric"]) if item.get("secondary_metric") else None
            ),
            secondary_operator=item.get("secondary_operator"),
            secondary_threshold=(
                float(item["secondary_threshold"])
                if item.get("secondary_threshold") is not None
                else None
            ),
        )
        for item in raw_cross_gates
    )

    return ReferenceSpecs(
        datasheets=datasheets,
        colorchecker_24_names=colorchecker_names,
        colorchecker_24_linear_srgb=colorchecker_rgb,
        saturated_primary_probes=probes,
        presets=presets,
        memory_color_sectors=memory_color_sectors,
        pmc_skin_foliage_sectors=pmc_sectors,
        planckian_temperatures_k=planckian_temps,
        darkroom_matrix=darkroom_cfg,
        gate_thresholds=gate_thresholds,
        cross_stock_gates=cross_stock_gates,
    )


def load_reference_specs(path: str | Path | None = None) -> ReferenceSpecs:
    """Load and cache declarative Fujifilm datasheet targets, probes, and presets from YAML."""
    yaml_path = (
        Path(path) if path is not None else default_benchmarks_dir() / "reference_specs.yaml"
    )
    return _load_reference_specs_cached(str(yaml_path.resolve()))
