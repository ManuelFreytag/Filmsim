"""Core physical E-6 emulsion simulation stages (spectral, optics, chemistry, crystals)."""

from src.physics.chemistry import solve_e6_first_developer_chemistry
from src.physics.crystals import (
    CalibratedCrystalParams,
    calibrate_stock_crystals,
    simulate_crystals_and_dye_clouds,
)
from src.physics.optics import apply_emulsion_optics
from src.physics.spectral import (
    SpectralDensitometer,
    SpectralTables,
    apply_actinic_spectral_lut,
    apply_cmy_spectral_lut,
    build_spectral_densitometer,
    build_spectral_tables,
)

__all__ = [
    "CalibratedCrystalParams",
    "SpectralDensitometer",
    "SpectralTables",
    "apply_actinic_spectral_lut",
    "apply_cmy_spectral_lut",
    "apply_emulsion_optics",
    "build_spectral_densitometer",
    "build_spectral_tables",
    "calibrate_stock_crystals",
    "simulate_crystals_and_dye_clouds",
    "solve_e6_first_developer_chemistry",
]
