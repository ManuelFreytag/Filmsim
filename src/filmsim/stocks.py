"""Film stock datasheet models and YAML loader for E-6 reversal emulsions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

FILM_FORMATS_MM: dict[str, tuple[float, float]] = {
    "35mm": (36.0, 24.0),
    "apsc": (23.5, 15.6),
    "645": (56.0, 41.5),
}


@dataclass(frozen=True)
class SensitivityBand:
    """Dual-lobe asymmetric Gaussian parameterization of layer spectral sensitivity."""

    peak_nm: float
    sigma_short_nm: float
    sigma_long_nm: float
    secondary_peak_nm: float
    secondary_sigma_nm: float
    secondary_weight: float


@dataclass(frozen=True)
class SideAbsorption:
    """Secondary unwanted spectral absorption lobe of a chromogenic image dye."""

    peak_nm: float
    sigma_nm: float
    weight: float


@dataclass(frozen=True)
class DyeProfile:
    """Primary and secondary spectral absorption parameters for a single CMY dye."""

    peak_nm: float
    sigma_short_nm: float
    sigma_long_nm: float
    side_absorptions: tuple[SideAbsorption, ...]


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

    crystals_per_cell: int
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


def _parse_sensitivity(raw: dict[str, Any]) -> SensitivityBand:
    """Build a SensitivityBand from its YAML mapping."""
    return SensitivityBand(
        peak_nm=float(raw["peak_nm"]),
        sigma_short_nm=float(raw["sigma_short_nm"]),
        sigma_long_nm=float(raw["sigma_long_nm"]),
        secondary_peak_nm=float(raw["secondary_peak_nm"]),
        secondary_sigma_nm=float(raw["secondary_sigma_nm"]),
        secondary_weight=float(raw["secondary_weight"]),
    )


def _parse_dye(raw: dict[str, Any]) -> DyeProfile:
    """Build a DyeProfile including any unwanted coupler side-absorptions."""
    sides = tuple(
        SideAbsorption(
            peak_nm=float(item["peak_nm"]),
            sigma_nm=float(item["sigma_nm"]),
            weight=float(item["weight"]),
        )
        for item in raw.get("side_absorptions", [])
    )
    return DyeProfile(
        peak_nm=float(raw["peak_nm"]),
        sigma_short_nm=float(raw["sigma_short_nm"]),
        sigma_long_nm=float(raw["sigma_long_nm"]),
        side_absorptions=sides,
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
            crystals_per_cell=int(cryst["layers"][channel]["crystals_per_cell"]),
            mean_radius_um=float(cryst["layers"][channel]["mean_radius_um"]),
            lognormal_sigma=float(cryst["layers"][channel]["lognormal_sigma"]),
        )
        for channel in ("red", "green", "blue")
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
            _parse_sensitivity(sens["red"]),
            _parse_sensitivity(sens["green"]),
            _parse_sensitivity(sens["blue"]),
        ),
        dyes_cmy=(
            _parse_dye(dyes["cyan"]),
            _parse_dye(dyes["magenta"]),
            _parse_dye(dyes["yellow"]),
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
            photon_threshold=int(cryst["photon_threshold"]),
            dye_cloud_sigma_multiplier=float(cryst["dye_cloud_sigma_multiplier"]),
            midgray_density_target=float(cryst["midgray_density_target"]),
            sublayers=sublayers,
            layers_rgb=layers_rgb,  # type: ignore[arg-type]
        ),
        illuminant=str(light["illuminant"]),
        viewing_flare=float(light["viewing_flare"]),
    )
