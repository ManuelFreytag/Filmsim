"""Film stock datasheet models and YAML loader for E-6 reversal emulsions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

DEFAULT_SPECTRAL_WAVELENGTHS_NM: tuple[float, ...] = tuple(float(wl) for wl in range(380, 740, 10))

DensitometryMode = Literal["status_a", "status_m", "visual"]
VALID_DENSITOMETRY_MODES: tuple[DensitometryMode, ...] = ("status_a", "status_m", "visual")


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
    """Layer spectral sensitivity from digitized datasheet tables or Gaussian fallback."""

    peak_nm: float = 0.0
    sigma_short_nm: float = 1.0
    sigma_long_nm: float = 1.0
    secondary_peak_nm: float = 0.0
    secondary_sigma_nm: float = 1.0
    secondary_weight: float = 0.0
    wavelengths_nm: tuple[float, ...] | None = None
    log10_sensitivity: tuple[float, ...] | None = None


@dataclass(frozen=True)
class SideAbsorption:
    """Secondary unwanted spectral absorption lobe of a chromogenic image dye."""

    peak_nm: float
    sigma_nm: float
    weight: float


@dataclass(frozen=True)
class DyeProfile:
    """Chromogenic CMY dye density from digitized datasheet tables or Gaussian fallback."""

    peak_nm: float = 0.0
    sigma_short_nm: float = 1.0
    sigma_long_nm: float = 1.0
    side_absorptions: tuple[SideAbsorption, ...] = ()
    wavelengths_nm: tuple[float, ...] | None = None
    optical_density: tuple[float, ...] | None = None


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
class OpticsSpec:
    """Intra-emulsion Mie turbidity scattering (MTF) and base halation parameters."""

    mtf_sigma_um: tuple[float, float, float]
    halation_radius_um: tuple[float, float, float]
    halation_strength: tuple[float, float, float]


@dataclass(frozen=True)
class ChemistrySpec:
    """E-6 First-Developer reaction-diffusion and inter-layer iodide inhibition parameters."""

    diffusion_steps: int
    developer_diffusion_um: float
    exhaustion_strength: float
    agitation_rate: float
    inter_image_matrix: tuple[tuple[float, float, float], ...]


@dataclass(frozen=True)
class CrystalSpec:
    """Procedural cellular Poisson silver-halide crystal parameters."""

    cell_size_um: float
    photon_threshold: int
    dye_cloud_sigma_multiplier: float
    midgray_density_target: float
    sublayers: tuple[CrystalSublayer, ...]
    layers_rgb: tuple[LayerCrystalSpec, LayerCrystalSpec, LayerCrystalSpec]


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
    d_min_rgb: tuple[float, float, float]
    d_max_target: float
    optics: OpticsSpec
    chemistry: ChemistrySpec
    crystals: CrystalSpec
    illuminant: str
    viewing_flare: float
    d_min_wavelengths_nm: tuple[float, ...] | None = None
    d_min_spectrum: tuple[float, ...] | None = None
    characteristic_curves: CharacteristicCurvesSpec | None = None
    dye_space_reference: DyeSpaceReferenceSpec | None = None

    @property
    def net_dmax(self) -> float:
        """Return net peak dye density (`d_max_target - mean(d_min_rgb)`), floored at 1.5 OD."""
        return max(self.d_max_target - sum(self.d_min_rgb) / 3.0, 1.5)


def default_stocks_dir() -> Path:
    """Locate the repository stocks directory relative to this package."""
    repo_candidate = Path(__file__).resolve().parents[2] / "stocks"
    if repo_candidate.is_dir():
        return repo_candidate
    return Path.cwd() / "stocks"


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
    """Build a SensitivityBand from tabulated log10 sensitivity and/or Gaussian parameters."""
    tab_wl: tuple[float, ...] | None = None
    tab_log_sens: tuple[float, ...] | None = None
    if raw.get("log10_sensitivity") is not None:
        tab_wl, tab_log_sens = _parse_tabulated_curve(
            raw["log10_sensitivity"],
            raw.get("wavelengths_nm", default_wavelengths),
            label=f"spectral_sensitivity.{label}",
        )

    has_gaussian = "peak_nm" in raw
    if tab_log_sens is None and not has_gaussian:
        raise ValueError(
            f"spectral_sensitivity.{label} requires either 'log10_sensitivity' or Gaussian params"
        )

    return SensitivityBand(
        peak_nm=float(raw["peak_nm"]) if has_gaussian else 0.0,
        sigma_short_nm=float(raw["sigma_short_nm"]) if has_gaussian else 1.0,
        sigma_long_nm=float(raw["sigma_long_nm"]) if has_gaussian else 1.0,
        secondary_peak_nm=float(raw["secondary_peak_nm"]) if has_gaussian else 0.0,
        secondary_sigma_nm=float(raw["secondary_sigma_nm"]) if has_gaussian else 1.0,
        secondary_weight=float(raw["secondary_weight"]) if has_gaussian else 0.0,
        wavelengths_nm=tab_wl,
        log10_sensitivity=tab_log_sens,
    )


def _parse_dye(
    raw: dict[str, Any],
    *,
    label: str,
    default_wavelengths: list[Any] | None = None,
) -> DyeProfile:
    """Build a DyeProfile from tabulated optical density and/or Gaussian coupler parameters."""
    tab_wl: tuple[float, ...] | None = None
    tab_od: tuple[float, ...] | None = None
    if raw.get("optical_density") is not None:
        tab_wl, tab_od = _parse_tabulated_curve(
            raw["optical_density"],
            raw.get("wavelengths_nm", default_wavelengths),
            label=f"spectral_dyes.{label}",
            non_negative=True,
            require_positive_peak=True,
        )

    has_gaussian = "peak_nm" in raw
    if tab_od is None and not has_gaussian:
        raise ValueError(
            f"spectral_dyes.{label} requires either 'optical_density' or Gaussian params"
        )

    sides = tuple(
        SideAbsorption(
            peak_nm=float(item["peak_nm"]),
            sigma_nm=float(item["sigma_nm"]),
            weight=float(item["weight"]),
        )
        for item in raw.get("side_absorptions", [])
    )
    return DyeProfile(
        peak_nm=float(raw["peak_nm"]) if has_gaussian else 0.0,
        sigma_short_nm=float(raw["sigma_short_nm"]) if has_gaussian else 1.0,
        sigma_long_nm=float(raw["sigma_long_nm"]) if has_gaussian else 1.0,
        side_absorptions=sides,
        wavelengths_nm=tab_wl,
        optical_density=tab_od,
    )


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
    return DyeSpaceReferenceSpec(
        target_id=target_id,
        standard=str(raw.get("standard", "IT8.7/1")).strip() or "IT8.7/1",
        sha256=str(raw_sha).strip().lower() if raw_sha else None,
        illuminant=str(raw.get("illuminant", "D50")).strip() or "D50",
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

    sens = data["spectral_sensitivity"]
    dyes = data["spectral_dyes"]
    opt = data["optics"]
    chem = data["chemistry"]
    cryst = data["crystals"]
    light = data["lightbox"]

    sublayers = tuple(
        CrystalSublayer(
            name=str(sub["name"]),
            weight=float(sub["weight"]),
            radius_factor=float(sub["radius_factor"]),
            sensitivity_factor=float(sub["sensitivity_factor"]),
        )
        for sub in cryst["sublayers"]
    )

    layers_rgb = tuple(
        LayerCrystalSpec(
            crystals_per_cell=float(cryst["layers"][channel]["crystals_per_cell"]),
            mean_radius_um=float(cryst["layers"][channel]["mean_radius_um"]),
            lognormal_sigma=float(cryst["layers"][channel]["lognormal_sigma"]),
        )
        for channel in ("red", "green", "blue")
    )
    for layer in layers_rgb:
        if layer.crystals_per_cell <= 0.0:
            raise ValueError(f"crystals_per_cell must be positive, got {layer.crystals_per_cell}")

    photon_threshold = int(cryst["photon_threshold"])
    if photon_threshold < 1:
        raise ValueError(f"photon_threshold must be >= 1, got {photon_threshold}")

    sens_wl = sens.get("wavelengths_nm")
    dyes_wl = dyes.get("wavelengths_nm")
    d_min_wl: tuple[float, ...] | None = None
    d_min_spec: tuple[float, ...] | None = None
    if dyes.get("d_min_spectrum") is not None:
        d_min_wl, d_min_spec = _parse_tabulated_curve(
            dyes["d_min_spectrum"],
            dyes.get("d_min_wavelengths_nm", dyes_wl),
            label="spectral_dyes.d_min_spectrum",
            non_negative=True,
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

    return FilmStock(
        key=yaml_path.stem,
        name=str(data["name"]),
        code=str(data["code"]),
        datasheet_ref=str(data["datasheet_ref"]),
        process=str(data["process"]),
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
        d_min_rgb=(
            float(dyes["d_min_rgb_approx"][0]),
            float(dyes["d_min_rgb_approx"][1]),
            float(dyes["d_min_rgb_approx"][2]),
        ),
        d_max_target=float(dyes["d_max_target"]),
        optics=OpticsSpec(
            mtf_sigma_um=(
                float(opt["mtf_sigma_um"]["red"]),
                float(opt["mtf_sigma_um"]["green"]),
                float(opt["mtf_sigma_um"]["blue"]),
            ),
            halation_radius_um=tuple(float(v) for v in opt["halation"]["radius_um"]),  # type: ignore[arg-type]
            halation_strength=tuple(float(v) for v in opt["halation"]["strength"]),  # type: ignore[arg-type]
        ),
        chemistry=ChemistrySpec(
            diffusion_steps=int(chem["diffusion_steps"]),
            developer_diffusion_um=float(chem["developer_diffusion_um"]),
            exhaustion_strength=float(chem["exhaustion_strength"]),
            agitation_rate=float(chem["agitation_rate"]),
            inter_image_matrix=tuple(
                tuple(float(x) for x in row) for row in chem["inter_image_matrix"]
            ),  # type: ignore[arg-type]
        ),
        crystals=CrystalSpec(
            cell_size_um=float(cryst["cell_size_um"]),
            photon_threshold=photon_threshold,
            dye_cloud_sigma_multiplier=float(cryst["dye_cloud_sigma_multiplier"]),
            midgray_density_target=float(cryst["midgray_density_target"]),
            sublayers=sublayers,
            layers_rgb=layers_rgb,  # type: ignore[arg-type]
        ),
        illuminant=str(light["illuminant"]),
        viewing_flare=float(light["viewing_flare"]),
        d_min_wavelengths_nm=d_min_wl,
        d_min_spectrum=d_min_spec,
        characteristic_curves=char_curves,
        dye_space_reference=dye_space_ref,
    )
