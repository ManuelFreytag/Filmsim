"""Benchmark configuration, YAML reference datasheet loader, and typed result models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from src.physics.chemistry import AgitationMode
from src.utils.stocks import DensitometryMode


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


@dataclass(frozen=True)
class ColorProbe:
    """Named linear D65 sRGB color probe used in saturated gamut-stress audits."""

    name: str
    rgb: tuple[float, float, float]


@dataclass(frozen=True)
class BenchmarkPreset:
    """Sampling dimensions and Monte Carlo ray counts for a benchmark run."""

    hd_n_steps: int
    hd_log10_h_min: float
    hd_log10_h_max: float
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
class ReferenceSpecs:
    """Loaded verification reference data (datasheets, probes, and run presets)."""

    datasheets: dict[str, DatasheetReference]
    colorchecker_24_names: tuple[str, ...]
    saturated_primary_probes: tuple[ColorProbe, ...]
    presets: dict[str, BenchmarkPreset]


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
    log10_h_at_d03: float
    log10_h_at_d25: float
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
    unclipped_slide_linear_srgb: tuple[float, float, float]
    cmy_net_density: tuple[float, float, float]
    delta_e_2000: float
    hue_shift_deg: float
    clipping_hue_twist_deg: float
    chroma_in: float
    chroma_out: float
    is_out_of_srgb_gamut: bool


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


@dataclass(frozen=True)
class SpectralUpsamplingAuditResult:
    """Stage 1 spectral upsampling ground-truth audit across measured reflectance sets."""

    upsampler_id: str
    lut_sha256: str
    colorchecker_24: SpectralUpsamplingSetAudit
    skin_foliage_heldout: SpectralUpsamplingSetAudit


@dataclass(frozen=True)
class ColorimetryAuditResult:
    """24-patch ColorChecker, neutral ramp, and saturated primary gamut audit."""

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

    def to_dict(self) -> dict:
        """Convert the full benchmark suite report into a JSON-serializable dict."""
        return asdict(self)


def default_benchmarks_dir() -> Path:
    """Locate the repository benchmarks directory containing declarative reference YAML files."""
    repo_candidate = Path(__file__).resolve().parents[2] / "benchmarks"
    if repo_candidate.is_dir():
        return repo_candidate
    return Path.cwd() / "benchmarks"


def load_reference_specs(path: str | Path | None = None) -> ReferenceSpecs:
    """Load declarative Fujifilm datasheet targets, color probes, and presets from YAML."""
    yaml_path = (
        Path(path) if path is not None else default_benchmarks_dir() / "reference_specs.yaml"
    )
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
            hd_log10_h_min=float(cfg["hd_log10_h_min"]),
            hd_log10_h_max=float(cfg["hd_log10_h_max"]),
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

    return ReferenceSpecs(
        datasheets=datasheets,
        colorchecker_24_names=tuple(str(n) for n in raw["colorchecker_24_names"]),
        saturated_primary_probes=probes,
        presets=presets,
    )
