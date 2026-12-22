"""Core physical E-6 emulsion stages (spectral, optics, chemistry, crystals, lightbox)."""

from src.physics.chemistry import solve_e6_first_developer_chemistry
from src.physics.crystals import (
    CalibratedCrystalParams,
    calibrate_stock_crystals,
    simulate_crystals_and_dye_clouds,
)
from src.physics.lightbox import (
    VALID_OUTPUT_COLOR_SPACES,
    LightboxTables,
    OutputColorSpace,
    SpectralDensitometer,
    apply_cmy_spectral_lut,
    build_lightbox_tables,
    build_spectral_densitometer,
    gamut_map_linear_rgb,
    validate_output_color_space,
)
from src.physics.optics import apply_emulsion_optics
from src.physics.spectral import (
    InputColorSpace,
    SpectralTables,
    apply_actinic_spectral_lut,
    build_spectral_tables,
    linear_srgb_to_rec2020,
)
from src.physics.spectral_luts import DEFAULT_SPECTRAL_UPSAMPLER

__all__ = [
    "CalibratedCrystalParams",
    "DEFAULT_SPECTRAL_UPSAMPLER",
    "InputColorSpace",
    "LightboxTables",
    "OutputColorSpace",
    "SpectralDensitometer",
    "SpectralTables",
    "VALID_OUTPUT_COLOR_SPACES",
    "apply_actinic_spectral_lut",
    "apply_cmy_spectral_lut",
    "apply_emulsion_optics",
    "build_lightbox_tables",
    "build_spectral_densitometer",
    "build_spectral_tables",
    "calibrate_stock_crystals",
    "gamut_map_linear_rgb",
    "linear_srgb_to_rec2020",
    "simulate_crystals_and_dye_clouds",
    "solve_e6_first_developer_chemistry",
    "validate_output_color_space",
]
