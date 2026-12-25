"""Shared pure-NumPy CIE XYZ, RGB color-space matrices, Bradford CAT, and sRGB EOTF."""

from __future__ import annotations

from typing import Literal

import numpy as np

OutputColorSpace = Literal["srgb", "p3"]
VALID_OUTPUT_COLOR_SPACES: tuple[OutputColorSpace, ...] = ("srgb", "p3")

# Reference CIE D65 2-degree white point shared across sRGB, Display P3, and Rec.2020 matrices
# so neutral grays (R == G == B) map identically across every RGB space to float64 precision.
D65_WHITE_XYZ = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)

_BRADFORD_M = np.array(
    [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ],
    dtype=np.float64,
)
_BRADFORD_M_INV = np.linalg.inv(_BRADFORD_M)


def validate_output_color_space(color_space: OutputColorSpace | str) -> OutputColorSpace:
    """Validate an output display color space string against `VALID_OUTPUT_COLOR_SPACES`."""
    if color_space not in VALID_OUTPUT_COLOR_SPACES:
        valid = ", ".join(VALID_OUTPUT_COLOR_SPACES)
        raise ValueError(f"Unknown color_space '{color_space}'. Choose from: {valid}")
    return color_space  # type: ignore[return-value]


def _rgb_to_xyz_matrix(
    primaries_xy: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    white_xyz: np.ndarray = D65_WHITE_XYZ,
) -> np.ndarray:
    """Compute the exact 3x3 linear RGB -> CIE XYZ matrix from primary xy coordinates and white."""
    xs = np.array([p[0] for p in primaries_xy], dtype=np.float64)
    ys = np.array([p[1] for p in primaries_xy], dtype=np.float64)
    prim_mat = np.stack([xs / ys, np.ones(3, dtype=np.float64), (1.0 - xs - ys) / ys], axis=0)
    scales = np.linalg.solve(prim_mat, white_xyz)
    return prim_mat * scales[None, :]


# Standard sRGB (IEC 61966-2-1, D65) <-> CIE XYZ matrices
SRGB_TO_XYZ_D65 = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
XYZ_D65_TO_SRGB = np.linalg.inv(SRGB_TO_XYZ_D65)

# Wide-gamut ITU-R BT.2020 (Rec.2020, D65) <-> CIE XYZ matrices
REC2020_TO_XYZ_D65 = _rgb_to_xyz_matrix(((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)))
XYZ_D65_TO_REC2020 = np.linalg.inv(REC2020_TO_XYZ_D65)

# Wide-gamut Display P3 (SMPTE RP 431-2 primaries, D65 white) <-> CIE XYZ matrices
DISPLAY_P3_TO_XYZ_D65 = _rgb_to_xyz_matrix(((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)))
XYZ_D65_TO_DISPLAY_P3 = np.linalg.inv(DISPLAY_P3_TO_XYZ_D65)

# Exact inter-space conversion matrices (row sums == 1.0 for exact neutral preservation)
SRGB_TO_REC2020 = XYZ_D65_TO_REC2020 @ SRGB_TO_XYZ_D65
REC2020_TO_SRGB = XYZ_D65_TO_SRGB @ REC2020_TO_XYZ_D65
DISPLAY_P3_TO_SRGB = XYZ_D65_TO_SRGB @ DISPLAY_P3_TO_XYZ_D65


def bradford_cat_matrix(src_white_xyz: np.ndarray, dst_white_xyz: np.ndarray) -> np.ndarray:
    """Compute the 3x3 Bradford chromatic adaptation matrix between two XYZ white points."""
    src_lms = _BRADFORD_M @ src_white_xyz
    dst_lms = _BRADFORD_M @ dst_white_xyz
    scale = np.diag(dst_lms / src_lms)
    return _BRADFORD_M_INV @ scale @ _BRADFORD_M


def linear_srgb_to_rec2020(linear_srgb: np.ndarray) -> np.ndarray:
    """Convert linear D65 sRGB radiance to linear D65 Rec.2020 without gamut clipping."""
    arr = np.asarray(linear_srgb, dtype=np.float32)
    mat = SRGB_TO_REC2020.astype(np.float32).T
    return np.maximum(arr @ mat, 0.0).astype(np.float32)


def srgb_to_linear(encoded: np.ndarray) -> np.ndarray:
    """Invert the IEC 61966-2-1 sRGB transfer function to linear scene light in `[0, 1]`."""
    arr = np.asarray(encoded)
    out_dtype = np.float32 if arr.dtype == np.float32 else np.float64
    clipped = np.clip(arr.astype(out_dtype, copy=False), 0.0, 1.0)
    return np.where(
        clipped <= 0.04045,
        clipped / 12.92,
        np.power((clipped + 0.055) / 1.055, 2.4),
    ).astype(out_dtype)
