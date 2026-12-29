"""Film stock datasheet models, process profiles, and YAML loader for E-6 and C-41 emulsions."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

DEFAULT_SPECTRAL_WAVELENGTHS_NM: tuple[float, ...] = tuple(float(wl) for wl in range(380, 740, 10))

DensitometryMode = Literal["status_a", "status_m", "visual"]
VALID_DENSITOMETRY_MODES: tuple[DensitometryMode, ...] = ("status_a", "status_m", "visual")

ProcessId = Literal["E-6", "C-41"]
NeutralAxisMode = Literal["full_ramp", "midgray_anchored"]
VALID_NEUTRAL_AXIS_MODES: tuple[NeutralAxisMode, ...] = ("full_ramp", "midgray_anchored")


@dataclass(frozen=True)
class ProcessProfile:
    """Declarative photochemical polarity, chromogenic structure, and sensitometric rules."""

    process_id: ProcessId
    is_negative: bool
    has_colored_coupler_mask: bool
    default_densitometry: DensitometryMode
    d_min_anchor_wavelengths_nm: tuple[float, float, float]
    net_dmax_floor_od: float
    push_contrast_slope: float
    default_hd_log10_h_bounds: tuple[float, float]
    gamma_label: str
    granularity_slope_div: float
    granularity_max_step_log10: float | None


_PROCESS_PROFILES: dict[str, ProcessProfile] = {
    "E6": ProcessProfile(
        process_id="E-6",
        is_negative=False,
        has_colored_coupler_mask=False,
        default_densitometry="status_a",
        d_min_anchor_wavelengths_nm=(630.0, 530.0, 440.0),
        net_dmax_floor_od=1.5,
        push_contrast_slope=0.45,
        default_hd_log10_h_bounds=(-3.0, 1.5),
        gamma_label="Mid-Scale Gamma",
        granularity_slope_div=1.6,
        granularity_max_step_log10=None,
    ),
    "C41": ProcessProfile(
        process_id="C-41",
        is_negative=True,
        has_colored_coupler_mask=True,
        default_densitometry="status_m",
        d_min_anchor_wavelengths_nm=(640.0, 540.0, 450.0),
        net_dmax_floor_od=0.5,
        push_contrast_slope=0.55,
        default_hd_log10_h_bounds=(-3.0, 2.5),
        gamma_label="Average Gradient (C-41)",
        granularity_slope_div=0.65,
        granularity_max_step_log10=0.60,
    ),
}


def get_process_profile(process: str) -> ProcessProfile:
    """Return the canonical `ProcessProfile` for `'E-6'` or `'C-41'`."""
    key = process.strip().upper().replace("-", "")
    if key not in _PROCESS_PROFILES:
        valid = ", ".join(p.process_id for p in _PROCESS_PROFILES.values())
        raise ValueError(f"Unknown film process '{process}'. Choose from: {valid}")
    return _PROCESS_PROFILES[key]


def validate_neutral_axis_mode(mode: NeutralAxisMode | str) -> NeutralAxisMode:
    """Validate a neutral-axis benchmark rail mode."""
    normalized = str(mode).strip().lower()
    if normalized not in VALID_NEUTRAL_AXIS_MODES:
        valid = ", ".join(VALID_NEUTRAL_AXIS_MODES)
        raise ValueError(f"Unknown neutral_axis_mode '{mode}'. Choose from: {valid}")
    return normalized  # type: ignore[return-value]


def validate_densitometry_mode(mode: DensitometryMode | str) -> DensitometryMode:
    """Validate a spectral densitometry mode against `VALID_DENSITOMETRY_MODES`."""
    if mode not in VALID_DENSITOMETRY_MODES:
        valid = ", ".join(VALID_DENSITOMETRY_MODES)
        raise ValueError(f"Unknown densitometry mode '{mode}'. Choose from: {valid}")
    return mode  # type: ignore[return-value]


FILM_FORMATS_MM: dict[str, tuple[float, float]] = {
    "35mm": (36.0, 24.0),
    "apsc": (23.5, 15.6),
    "645": (56.0, 41.5),
}


@dataclass(frozen=True)
class SensitivityBand:
    """Tabulated layer spectral sensitivity curve from manufacturer datasheets."""

    wavelengths_nm: tuple[float, ...]
    log10_sensitivity: tuple[float, ...]


@dataclass(frozen=True)
class DyeProfile:
    """Tabulated chromogenic CMY dye absorption curve from manufacturer datasheets."""

    wavelengths_nm: tuple[float, ...]
    optical_density: tuple[float, ...]


@dataclass(frozen=True)
class CrystalSublayer:
    """Single crystal speed tier (Slow, Medium, or Fast) within an emulsion layer."""

    name: str
    weight: float
    radius_factor: float
    sensitivity_factor: float


@dataclass(frozen=True)
class LayerCrystalSpec:
    """Per-color-layer microcrystal packing density and log-normal size distribution."""

    crystals_per_cell: float
    mean_radius_um: float
    lognormal_sigma: float


@dataclass(frozen=True)
class CouplerMaskBand:
    """Unreacted C-41 colored coupler profile consumed proportionally on dye formation."""

    peak_density: float
    profile: DyeProfile


@dataclass(frozen=True)
class ColoredCouplerMaskSpec:
    """C-41 orange/yellow colored-coupler mask profiles for Cyan and Magenta layers."""

    cyan_coupler: CouplerMaskBand | None = None
    magenta_coupler: CouplerMaskBand | None = None


@dataclass(frozen=True)
class ScannerSpec:
    """Calibrated positive scanner transfer parameters for C-41 color negative readout."""

    gamma_expansion: float = 2.25
    highlight_shoulder_od: float = 0.03
    shadow_toe_dmax: float = 3.15


DEFAULT_C41_SCANNER_SPEC = ScannerSpec()


@dataclass(frozen=True)
class OpticsSpec:
    """Intra-emulsion Mie turbidity scattering (MTF) and base halation parameters."""

    mtf_sigma_um: tuple[float, float, float]
    halation_radius_um: tuple[float, float, float]
    halation_strength: tuple[float, float, float]
    mtf_sigma_cyan_4th_um: float | None = None
    halation_radius_cyan_4th_um: float | None = None
    halation_strength_cyan_4th: float | None = None
    specular_halation_boost: float = 1.0

    def layer_params(
        self, n_channels: int
    ) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
        """Return uniform per-layer `(mtf_sigma_um, halation_radius_um, halation_strength)`."""
        if n_channels <= 3:
            return (
                self.mtf_sigma_um[:n_channels],
                self.halation_radius_um[:n_channels],
                self.halation_strength[:n_channels],
            )
        sigma_4 = (
            self.mtf_sigma_cyan_4th_um
            if self.mtf_sigma_cyan_4th_um is not None
            else 0.5 * (self.mtf_sigma_um[0] + self.mtf_sigma_um[1])
        )
        radius_4 = (
            self.halation_radius_cyan_4th_um
            if self.halation_radius_cyan_4th_um is not None
            else 0.5 * (self.halation_radius_um[0] + self.halation_radius_um[1])
        )
        strength_4 = (
            self.halation_strength_cyan_4th
            if self.halation_strength_cyan_4th is not None
            else 0.5 * (self.halation_strength[0] + self.halation_strength[1])
        )
        return (
            (*self.mtf_sigma_um, sigma_4),
            (*self.halation_radius_um, radius_4),
            (*self.halation_strength, strength_4),
        )


@dataclass(frozen=True)
class ChemistrySpec:
    """2D developer reaction-diffusion and inter-layer iodide/DIR inhibition parameters."""

    diffusion_steps: int
    developer_diffusion_um: float
    exhaustion_strength: float
    agitation_rate: float
    inter_image_matrix: tuple[tuple[float, float, float], ...]
    cyan_4th_dir_weights: tuple[float, float, float] | None = None
    push_contrast_slope: float | None = None

    def coupling_rows(self, n_channels: int) -> tuple[tuple[float, float, float], ...]:
        """Return `(N_sense, 3)` transposed coupling rows mapping sensing layers to R/G/B."""
        rgb_t = tuple(
            (
                float(self.inter_image_matrix[0][source]),
                float(self.inter_image_matrix[1][source]),
                float(self.inter_image_matrix[2][source]),
            )
            for source in range(3)
        )
        if n_channels <= 3:
            return rgb_t[:n_channels]
        aux_row = self.cyan_4th_dir_weights or (0.0, 0.0, 0.0)
        return (*rgb_t, (float(aux_row[0]), float(aux_row[1]), float(aux_row[2])))


@dataclass(frozen=True)
class CrystalSpec:
    """Procedural cellular Poisson silver-halide crystal parameters."""

    cell_size_um: float
    photon_threshold: int
    dye_cloud_sigma_multiplier: float
    layers_rgb: tuple[LayerCrystalSpec, LayerCrystalSpec, LayerCrystalSpec]
    sublayers_rgb: tuple[
        tuple[CrystalSublayer, ...],
        tuple[CrystalSublayer, ...],
        tuple[CrystalSublayer, ...],
    ]
    midgray_density_target_rgb: tuple[float, float, float]

    @property
    def sublayers(self) -> tuple[CrystalSublayer, ...]:
        """Return reference green-channel sublayers (shared across RGB for E-6 stocks)."""
        return self.sublayers_rgb[1]

    @property
    def midgray_density_target(self) -> float:
        """Return mean mid-gray net optical density target across R/G/B."""
        r_val, g_val, b_val = self.midgray_density_target_rgb
        return r_val if (r_val == g_val == b_val) else (r_val + g_val + b_val) / 3.0


@dataclass(frozen=True)
class CharacteristicCurvesSpec:
    """Digitized manufacturer H&D characteristic curves (density vs. log10 H in lux-seconds)."""

    densitometry: DensitometryMode
    log10_h: tuple[float, ...]
    density_rgb: tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]
    midgray_log10_h: float
    source: str = ""


@dataclass(frozen=True)
class DyeSpaceReferenceSpec:
    """Optional external measured dye-space reference target (e.g., Wolf Faust IT8.7/1)."""

    target_id: str
    standard: str = "IT8.7/1"
    sha256: str | None = None
    illuminant: str = "D50"


def _interp_1d(x: float, xs: tuple[float, ...], ys: tuple[float, ...]) -> float:
    """Linearly interpolate a strictly increasing 1D table with endpoint clamping."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    hi = bisect.bisect_right(xs, x)
    lo = hi - 1
    alpha = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + alpha * (ys[hi] - ys[lo])


@dataclass(frozen=True)
class FilmStock:
    """Complete physical datasheet specification for a photographic film stock."""

    key: str
    name: str
    code: str
    datasheet_ref: str
    process: str
    iso: int
    rms_granularity: int
    description: str
    sensitivity_rgb: tuple[SensitivityBand, SensitivityBand, SensitivityBand]
    dyes_cmy: tuple[DyeProfile, DyeProfile, DyeProfile]
    d_min_wavelengths_nm: tuple[float, ...]
    d_min_spectrum: tuple[float, ...]
    d_max_rgb: tuple[float, float, float]
    optics: OpticsSpec
    chemistry: ChemistrySpec
    crystals: CrystalSpec
    illuminant: str
    viewing_flare: float
    characteristic_curves: CharacteristicCurvesSpec | None = None
    dye_space_reference: DyeSpaceReferenceSpec | None = None
    taking_illuminant: str = ""
    neutral_axis_mode: NeutralAxisMode = "full_ramp"
    sensitivity_cyan_4th: SensitivityBand | None = None
    colored_coupler_mask: ColoredCouplerMaskSpec | None = None
    scanner: ScannerSpec | None = None

    def __post_init__(self) -> None:
        if not self.taking_illuminant:
            object.__setattr__(self, "taking_illuminant", self.illuminant)

    @property
    def d_max_target(self) -> float:
        """Return mean target maximum optical density across R/G/B."""
        r_val, g_val, b_val = self.d_max_rgb
        return r_val if (r_val == g_val == b_val) else (r_val + g_val + b_val) / 3.0

    @property
    def process_profile(self) -> ProcessProfile:
        """Return the declarative `ProcessProfile` for this stock's process."""
        return get_process_profile(self.process)

    @property
    def is_negative(self) -> bool:
        """Return True for negative processes (e.g. C-41), False for reversal (E-6)."""
        return self.process_profile.is_negative

    @property
    def has_fourth_layer(self) -> bool:
        """Return True when the stock defines a 4th cyan-sensitive color layer."""
        return self.sensitivity_cyan_4th is not None

    @property
    def sensing_layers(self) -> tuple[SensitivityBand, ...]:
        """Return all `N_sense` spectral sensing layers (3 standard RGB or 4 with cyan layer)."""
        if self.sensitivity_cyan_4th is not None:
            return (*self.sensitivity_rgb, self.sensitivity_cyan_4th)
        return self.sensitivity_rgb

    @property
    def sensing_relative_speed(self) -> tuple[float, ...]:
        """Return per-sensing-layer speed multipliers relative to mid-gray RGB anchors.

        R/G/B layers are individually anchored at 18% mid-gray (`1.0`); auxiliary sensing layers
        preserve their datasheet peak `log10_sensitivity` offset relative to the Green layer.
        """
        if self.sensitivity_cyan_4th is None:
            return (1.0, 1.0, 1.0)
        green_peak = max(self.sensitivity_rgb[1].log10_sensitivity)
        aux_peak = max(self.sensitivity_cyan_4th.log10_sensitivity)
        return (1.0, 1.0, 1.0, float(10.0 ** (aux_peak - green_peak)))

    @property
    def d_min_rgb(self) -> tuple[float, float, float]:
        """Return per-channel base+fog optical density at process-appropriate R/G/B filter peaks."""
        anchors = self.process_profile.d_min_anchor_wavelengths_nm
        return (
            _interp_1d(anchors[0], self.d_min_wavelengths_nm, self.d_min_spectrum),
            _interp_1d(anchors[1], self.d_min_wavelengths_nm, self.d_min_spectrum),
            _interp_1d(anchors[2], self.d_min_wavelengths_nm, self.d_min_spectrum),
        )

    @property
    def mean_d_min(self) -> float:
        """Return mean base+fog optical density across R/G/B filter peaks."""
        return sum(self.d_min_rgb) / 3.0

    @property
    def net_dmax_rgb(self) -> tuple[float, float, float]:
        """Return per-channel net peak dye density (`d_max_rgb - d_min`), safely floored.

        For processes with a colored-coupler mask (e.g. C-41), subtracts per-channel `d_min_rgb`.
        For clear-base reversal processes (E-6), subtracts uniform `mean_d_min` to preserve exact
        neutral `E=0` channel symmetry.
        """
        profile = self.process_profile
        floor_od = profile.net_dmax_floor_od
        if profile.has_colored_coupler_mask:
            d_min = self.d_min_rgb
            return (
                max(self.d_max_rgb[0] - d_min[0], floor_od),
                max(self.d_max_rgb[1] - d_min[1], floor_od),
                max(self.d_max_rgb[2] - d_min[2], floor_od),
            )
        mean_dmin = self.mean_d_min
        return (
            max(self.d_max_rgb[0] - mean_dmin, floor_od),
            max(self.d_max_rgb[1] - mean_dmin, floor_od),
            max(self.d_max_rgb[2] - mean_dmin, floor_od),
        )

    @property
    def net_dmax(self) -> float:
        """Return mean net peak dye density across R/G/B channels."""
        return sum(self.net_dmax_rgb) / 3.0


def default_stocks_dir() -> Path:
    """Locate the bundled film stock YAML directory inside this package."""
    return Path(__file__).resolve().parents[1] / "stocks"


def list_stock_names(stocks_dir: Path | None = None) -> list[str]:
    """Return sorted stock identifiers available as YAML files."""
    folder = stocks_dir or default_stocks_dir()
    return sorted(path.stem for path in folder.glob("*.yaml"))


def _parse_tabulated_curve(
    raw_values: list[Any],
    raw_wavelengths: list[Any] | None,
    *,
    label: str,
    non_negative: bool = False,
    require_positive_peak: bool = False,
    x_name: str = "wavelengths",
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Validate and normalize a tabulated 1D curve from stock YAML.

    Ensures finite strictly increasing x-axis samples matching the value length, defaulting to
    the standard 36-band `380-730 nm` grid when `raw_wavelengths` is omitted for 36 samples.
    """
    values = tuple(float(v) for v in raw_values)
    if len(values) < 2:
        raise ValueError(
            f"Tabulated curve '{label}' requires at least 2 samples, got {len(values)}"
        )
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"Tabulated curve '{label}' contains non-finite values")
    if non_negative and any(v < 0.0 for v in values):
        raise ValueError(f"Tabulated curve '{label}' must be non-negative")
    if require_positive_peak and max(values) <= 0.0:
        raise ValueError(f"Tabulated curve '{label}' must have a strictly positive peak")

    if raw_wavelengths is None:
        if len(values) != len(DEFAULT_SPECTRAL_WAVELENGTHS_NM):
            raise ValueError(
                f"Tabulated curve '{label}' has {len(values)} values; provide explicit "
                f"'wavelengths_nm' when length != {len(DEFAULT_SPECTRAL_WAVELENGTHS_NM)}"
            )
        wavelengths = DEFAULT_SPECTRAL_WAVELENGTHS_NM
    else:
        wavelengths = tuple(float(wl) for wl in raw_wavelengths)
        if len(wavelengths) != len(values):
            raise ValueError(
                f"Tabulated curve '{label}' length mismatch: "
                f"{len(wavelengths)} {x_name} vs {len(values)} values"
            )
        if not all(math.isfinite(wl) for wl in wavelengths):
            raise ValueError(f"Tabulated curve '{label}' contains non-finite {x_name}")
        if any(wavelengths[i] >= wavelengths[i + 1] for i in range(len(wavelengths) - 1)):
            raise ValueError(f"Tabulated curve '{label}' {x_name} must be strictly increasing")

    return wavelengths, values


def _parse_sensitivity(
    raw: dict[str, Any],
    *,
    label: str,
    default_wavelengths: list[Any] | None = None,
) -> SensitivityBand:
    """Build a SensitivityBand from tabulated datasheet log10 sensitivity values."""
    if raw.get("log10_sensitivity") is None:
        raise ValueError(f"spectral_sensitivity.{label} requires tabulated 'log10_sensitivity'")
    tab_wl, tab_log_sens = _parse_tabulated_curve(
        raw["log10_sensitivity"],
        raw.get("wavelengths_nm", default_wavelengths),
        label=f"spectral_sensitivity.{label}",
    )
    return SensitivityBand(wavelengths_nm=tab_wl, log10_sensitivity=tab_log_sens)


def _parse_dye(
    raw: dict[str, Any],
    *,
    label: str,
    default_wavelengths: list[Any] | None = None,
) -> DyeProfile:
    """Build a DyeProfile from tabulated datasheet optical density values."""
    if raw.get("optical_density") is None:
        raise ValueError(f"spectral_dyes.{label} requires tabulated 'optical_density'")
    tab_wl, tab_od = _parse_tabulated_curve(
        raw["optical_density"],
        raw.get("wavelengths_nm", default_wavelengths),
        label=f"spectral_dyes.{label}",
        non_negative=True,
        require_positive_peak=True,
    )
    return DyeProfile(wavelengths_nm=tab_wl, optical_density=tab_od)


def _parse_characteristic_curves(raw: dict[str, Any]) -> CharacteristicCurvesSpec:
    """Validate and parse digitized R/G/B H&D characteristic curves from stock YAML."""
    densitometry = validate_densitometry_mode(str(raw["densitometry"]).strip().lower())
    raw_log10_h = raw["log10_h"]
    log10_h: tuple[float, ...] = ()
    channels: list[tuple[float, ...]] = []
    for channel in ("red", "green", "blue"):
        log10_h, vals = _parse_tabulated_curve(
            raw[channel],
            raw_log10_h,
            label=f"characteristic_curves.{channel}",
            non_negative=True,
            x_name="log10_h",
        )
        channels.append(vals)

    midgray_log10_h = float(raw["midgray_log10_h"])
    if not math.isfinite(midgray_log10_h) or not (log10_h[0] <= midgray_log10_h <= log10_h[-1]):
        raise ValueError(
            f"characteristic_curves.midgray_log10_h ({midgray_log10_h}) must lie within "
            f"[{log10_h[0]}, {log10_h[-1]}]"
        )

    return CharacteristicCurvesSpec(
        densitometry=densitometry,
        log10_h=log10_h,
        density_rgb=(channels[0], channels[1], channels[2]),
        midgray_log10_h=midgray_log10_h,
        source=str(raw.get("source", "")),
    )


def _parse_dye_space_reference(raw: dict[str, Any]) -> DyeSpaceReferenceSpec:
    """Validate and parse an optional external dye-space target reference from stock YAML."""
    target_id = str(raw["target_id"]).strip()
    if not target_id:
        raise ValueError("dye_space_reference.target_id must be a non-empty string")
    raw_sha = raw.get("sha256")
    normalized_sha = str(raw_sha).strip().lower() if raw_sha else None
    return DyeSpaceReferenceSpec(
        target_id=target_id,
        standard=str(raw.get("standard", "IT8.7/1")).strip() or "IT8.7/1",
        sha256=normalized_sha,
        illuminant=str(raw.get("illuminant", "D50")).strip() or "D50",
    )


def _parse_sublayer_list(raw_subs: list[dict[str, Any]]) -> tuple[CrystalSublayer, ...]:
    """Parse a 3-tier list of crystal speed sublayers from stock YAML."""
    return tuple(
        CrystalSublayer(
            name=str(sub["name"]),
            weight=float(sub["weight"]),
            radius_factor=float(sub["radius_factor"]),
            sensitivity_factor=float(sub["sensitivity_factor"]),
        )
        for sub in raw_subs
    )


def _parse_colored_coupler_mask(
    raw: dict[str, Any],
    *,
    default_wavelengths: list[Any] | None = None,
) -> ColoredCouplerMaskSpec:
    """Parse optional C-41 unreacted colored-coupler mask profiles."""

    def _parse_band(key: str) -> CouplerMaskBand | None:
        band_raw = raw.get(key)
        if band_raw is None:
            return None
        peak = float(band_raw["peak_density"])
        if not math.isfinite(peak) or peak < 0.0:
            raise ValueError(f"colored_coupler_mask.{key}.peak_density must be >= 0, got {peak}")
        profile = _parse_dye(
            band_raw,
            label=f"colored_coupler_mask.{key}",
            default_wavelengths=default_wavelengths,
        )
        return CouplerMaskBand(peak_density=peak, profile=profile)

    return ColoredCouplerMaskSpec(
        cyan_coupler=_parse_band("cyan_coupler"),
        magenta_coupler=_parse_band("magenta_coupler"),
    )


def _parse_scanner_spec(raw: dict[str, Any]) -> ScannerSpec:
    """Parse optional calibrated C-41 scanner transfer parameters."""
    gamma_exp = float(raw.get("gamma_expansion", DEFAULT_C41_SCANNER_SPEC.gamma_expansion))
    hi_od = float(raw.get("highlight_shoulder_od", DEFAULT_C41_SCANNER_SPEC.highlight_shoulder_od))
    lo_od = float(raw.get("shadow_toe_dmax", DEFAULT_C41_SCANNER_SPEC.shadow_toe_dmax))
    if not (math.isfinite(gamma_exp) and gamma_exp > 0.0):
        raise ValueError(f"scanner.gamma_expansion must be positive, got {gamma_exp}")
    if not (math.isfinite(hi_od) and math.isfinite(lo_od) and 0.0 <= hi_od < 0.70 < lo_od):
        raise ValueError(
            f"scanner shoulder/toe densities must satisfy 0 <= hi < 0.70 < lo, got {hi_od}, {lo_od}"
        )
    return ScannerSpec(
        gamma_expansion=gamma_exp,
        highlight_shoulder_od=hi_od,
        shadow_toe_dmax=lo_od,
    )


def _parse_rgb_or_scalar(
    section: dict[str, Any],
    *,
    rgb_key: str,
    scalar_key: str,
    section_label: str,
) -> tuple[float, float, float]:
    """Parse either a per-channel RGB triplet (dict or 3-list) or a uniform scalar target."""
    raw_rgb = section.get(rgb_key)
    if raw_rgb is None:
        scalar = float(section[scalar_key])
        return (scalar, scalar, scalar)
    if isinstance(raw_rgb, dict):
        return (float(raw_rgb["red"]), float(raw_rgb["green"]), float(raw_rgb["blue"]))
    if len(raw_rgb) != 3:
        raise ValueError(f"{section_label}.{rgb_key} must have 3 values")
    return (float(raw_rgb[0]), float(raw_rgb[1]), float(raw_rgb[2]))


def _parse_crystals_spec(raw_cryst: dict[str, Any]) -> CrystalSpec:
    """Parse and validate crystal sublayers, layer distributions, and midgray target."""
    if raw_cryst.get("sublayers_rgb") is not None:
        raw_sub_rgb = raw_cryst["sublayers_rgb"]
        sublayers_rgb = (
            _parse_sublayer_list(raw_sub_rgb["red"]),
            _parse_sublayer_list(raw_sub_rgb["green"]),
            _parse_sublayer_list(raw_sub_rgb["blue"]),
        )
    else:
        shared_sublayers = _parse_sublayer_list(raw_cryst["sublayers"])
        sublayers_rgb = (shared_sublayers, shared_sublayers, shared_sublayers)

    midgray_rgb = _parse_rgb_or_scalar(
        raw_cryst,
        rgb_key="midgray_density_target_rgb",
        scalar_key="midgray_density_target",
        section_label="crystals",
    )

    layers_rgb = tuple(
        LayerCrystalSpec(
            crystals_per_cell=float(raw_cryst["layers"][channel]["crystals_per_cell"]),
            mean_radius_um=float(raw_cryst["layers"][channel]["mean_radius_um"]),
            lognormal_sigma=float(raw_cryst["layers"][channel]["lognormal_sigma"]),
        )
        for channel in ("red", "green", "blue")
    )
    for layer in layers_rgb:
        if layer.crystals_per_cell <= 0.0:
            raise ValueError(f"crystals_per_cell must be positive, got {layer.crystals_per_cell}")

    photon_threshold = int(raw_cryst["photon_threshold"])
    if photon_threshold < 1:
        raise ValueError(f"photon_threshold must be >= 1, got {photon_threshold}")

    return CrystalSpec(
        cell_size_um=float(raw_cryst["cell_size_um"]),
        photon_threshold=photon_threshold,
        dye_cloud_sigma_multiplier=float(raw_cryst["dye_cloud_sigma_multiplier"]),
        layers_rgb=layers_rgb,  # type: ignore[arg-type]
        sublayers_rgb=sublayers_rgb,
        midgray_density_target_rgb=midgray_rgb,
    )


def _parse_optics_spec(raw_optics: dict[str, Any]) -> OpticsSpec:
    """Parse and validate 3- or 4-layer Mie turbidity MTF and halation parameters."""
    hal_radii = tuple(float(val) for val in raw_optics["halation"]["radius_um"])
    hal_strengths = tuple(float(val) for val in raw_optics["halation"]["strength"])
    if len(hal_radii) not in (3, 4) or len(hal_strengths) not in (3, 4):
        raise ValueError("optics.halation radius_um and strength must have 3 or 4 entries")
    mtf_section = raw_optics["mtf_sigma_um"]
    mtf_4th = float(mtf_section["cyan_4th"]) if mtf_section.get("cyan_4th") is not None else None
    raw_spec_boost = raw_optics["halation"].get("specular_boost", 1.0)
    spec_boost = float(raw_spec_boost)
    if spec_boost < 1.0:
        raise ValueError(f"optics.halation.specular_boost must be >= 1.0, got {spec_boost}")
    return OpticsSpec(
        mtf_sigma_um=(
            float(mtf_section["red"]),
            float(mtf_section["green"]),
            float(mtf_section["blue"]),
        ),
        halation_radius_um=(hal_radii[0], hal_radii[1], hal_radii[2]),
        halation_strength=(hal_strengths[0], hal_strengths[1], hal_strengths[2]),
        mtf_sigma_cyan_4th_um=mtf_4th,
        halation_radius_cyan_4th_um=hal_radii[3] if len(hal_radii) == 4 else None,
        halation_strength_cyan_4th=hal_strengths[3] if len(hal_strengths) == 4 else None,
        specular_halation_boost=spec_boost,
    )


def _parse_chemistry_spec(raw_chem: dict[str, Any]) -> ChemistrySpec:
    """Parse and validate developer diffusion, exhaustion, and inter-image/DIR parameters."""
    raw_dir_4th = raw_chem.get("cyan_4th_dir_weights")
    dir_4th: tuple[float, float, float] | None = None
    if raw_dir_4th is not None:
        if len(raw_dir_4th) != 3:
            raise ValueError("chemistry.cyan_4th_dir_weights must have 3 entries [R, G, B]")
        dir_4th = (float(raw_dir_4th[0]), float(raw_dir_4th[1]), float(raw_dir_4th[2]))
    raw_push_slope = raw_chem.get("push_contrast_slope")
    push_slope = float(raw_push_slope) if raw_push_slope is not None else None
    return ChemistrySpec(
        diffusion_steps=int(raw_chem["diffusion_steps"]),
        developer_diffusion_um=float(raw_chem["developer_diffusion_um"]),
        exhaustion_strength=float(raw_chem["exhaustion_strength"]),
        agitation_rate=float(raw_chem["agitation_rate"]),
        inter_image_matrix=tuple(
            tuple(float(entry) for entry in row) for row in raw_chem["inter_image_matrix"]
        ),  # type: ignore[arg-type]
        cyan_4th_dir_weights=dir_4th,
        push_contrast_slope=push_slope,
    )


def load_stock(name_or_path: str | Path, stocks_dir: Path | None = None) -> FilmStock:
    """Load a FilmStock specification from a stock key (e.g. 'provia_100f') or YAML file path."""
    candidate = Path(name_or_path)
    if candidate.is_file():
        yaml_path = candidate
    else:
        folder = stocks_dir or default_stocks_dir()
        yaml_path = folder / f"{name_or_path}.yaml"
        if not yaml_path.is_file():
            available = ", ".join(list_stock_names(folder))
            raise FileNotFoundError(
                f"Unknown film stock '{name_or_path}'. Available stocks: {available}"
            )

    with yaml_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    process_str = str(data["process"])
    get_process_profile(process_str)  # validate process early

    sens = data["spectral_sensitivity"]
    dyes = data["spectral_dyes"]
    viewing = data["viewing"]

    sens_wl = sens.get("wavelengths_nm")
    dyes_wl = dyes.get("wavelengths_nm")
    if dyes.get("d_min_spectrum") is None:
        raise ValueError("spectral_dyes requires tabulated 'd_min_spectrum'")
    d_min_wl, d_min_spec = _parse_tabulated_curve(
        dyes["d_min_spectrum"],
        dyes.get("d_min_wavelengths_nm", dyes_wl),
        label="spectral_dyes.d_min_spectrum",
        non_negative=True,
    )

    d_max_rgb = _parse_rgb_or_scalar(
        dyes,
        rgb_key="d_max_rgb",
        scalar_key="d_max_target",
        section_label="spectral_dyes",
    )

    sens_cyan_4th = (
        _parse_sensitivity(sens["cyan_4th"], label="cyan_4th", default_wavelengths=sens_wl)
        if sens.get("cyan_4th") is not None
        else None
    )
    colored_mask = (
        _parse_colored_coupler_mask(dyes["colored_coupler_mask"], default_wavelengths=dyes_wl)
        if dyes.get("colored_coupler_mask") is not None
        else None
    )
    char_curves = (
        _parse_characteristic_curves(data["characteristic_curves"])
        if data.get("characteristic_curves") is not None
        else None
    )
    dye_space_ref = (
        _parse_dye_space_reference(data["dye_space_reference"])
        if data.get("dye_space_reference") is not None
        else None
    )
    scanner_spec = _parse_scanner_spec(data["scanner"]) if data.get("scanner") is not None else None
    illuminant_str = str(viewing["illuminant"])
    taking_illuminant = str(data.get("taking_illuminant", illuminant_str))
    neutral_axis_mode = validate_neutral_axis_mode(data.get("neutral_axis_mode", "full_ramp"))

    return FilmStock(
        key=yaml_path.stem,
        name=str(data["name"]),
        code=str(data["code"]),
        datasheet_ref=str(data["datasheet_ref"]),
        process=process_str,
        iso=int(data["iso"]),
        rms_granularity=int(data["rms_granularity"]),
        description=str(data["description"]),
        sensitivity_rgb=(
            _parse_sensitivity(sens["red"], label="red", default_wavelengths=sens_wl),
            _parse_sensitivity(sens["green"], label="green", default_wavelengths=sens_wl),
            _parse_sensitivity(sens["blue"], label="blue", default_wavelengths=sens_wl),
        ),
        dyes_cmy=(
            _parse_dye(dyes["cyan"], label="cyan", default_wavelengths=dyes_wl),
            _parse_dye(dyes["magenta"], label="magenta", default_wavelengths=dyes_wl),
            _parse_dye(dyes["yellow"], label="yellow", default_wavelengths=dyes_wl),
        ),
        d_min_wavelengths_nm=d_min_wl,
        d_min_spectrum=d_min_spec,
        d_max_rgb=d_max_rgb,
        optics=_parse_optics_spec(data["optics"]),
        chemistry=_parse_chemistry_spec(data["chemistry"]),
        crystals=_parse_crystals_spec(data["crystals"]),
        illuminant=illuminant_str,
        viewing_flare=float(viewing["viewing_flare"]),
        characteristic_curves=char_curves,
        dye_space_reference=dye_space_ref,
        taking_illuminant=taking_illuminant,
        neutral_axis_mode=neutral_axis_mode,
        sensitivity_cyan_4th=sens_cyan_4th,
        colored_coupler_mask=colored_mask,
        scanner=scanner_spec,
    )
