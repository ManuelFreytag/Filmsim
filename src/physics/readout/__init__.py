"""Stage 5 Beer-Lambert densitometry, scanner/lightbox readout, and CIE Lab gamut mapping."""

from __future__ import annotations

from src.physics.readout.densitometry import (
    ReadoutConfig,
    SpectralDensitometer,
    build_d_min_spectrum,
    build_dye_curve,
    build_spectral_densitometer,
    default_densitometry_for_process,
    get_status_filter_weights,
    load_readout_config,
)
from src.physics.readout.gamut import gamut_map_linear_rgb
from src.physics.readout.medium import (
    DEFAULT_CMY_LUT_SIZE,
    DEFAULT_READOUT_MODE,
    VALID_READOUT_MODES,
    C41ScannerCalibration,
    ReadoutMode,
    ReadoutTables,
    apply_c41_scanner_transfer,
    apply_cmy_spectral_lut,
    build_readout_tables,
    evaluate_readout,
    validate_readout_mode,
)

__all__ = [
    "DEFAULT_CMY_LUT_SIZE",
    "DEFAULT_READOUT_MODE",
    "VALID_READOUT_MODES",
    "C41ScannerCalibration",
    "ReadoutConfig",
    "ReadoutMode",
    "ReadoutTables",
    "SpectralDensitometer",
    "apply_c41_scanner_transfer",
    "apply_cmy_spectral_lut",
    "build_d_min_spectrum",
    "build_dye_curve",
    "build_readout_tables",
    "build_spectral_densitometer",
    "default_densitometry_for_process",
    "evaluate_readout",
    "gamut_map_linear_rgb",
    "get_status_filter_weights",
    "load_readout_config",
    "validate_readout_mode",
]
