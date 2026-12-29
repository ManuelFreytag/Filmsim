"""Shared CPU reference oracles and spectral LUT helpers for the test suite."""

from __future__ import annotations

import numpy as np

from src.physics.spectral import WAVELENGTHS_NM, InputColorSpace, SpectralTables
from src.physics.spectral_luts import (
    LoadedSpectralLUT,
    resample_spectral_grid,
    sample_lut_cubic_2d,
    xyz_to_tc_b,
)
from src.utils.colorimetry import (
    D65_WHITE_XYZ,
    SRGB_TO_XYZ_D65,
    XYZ_D65_TO_DISPLAY_P3,
    XYZ_D65_TO_SRGB,
    OutputColorSpace,
    validate_output_color_space,
)

# CIE 1976 L*a*b* piecewise constants
_LAB_DELTA = 6.0 / 29.0
_LAB_DELTA3 = _LAB_DELTA**3
_LAB_THREE_DELTA2 = 3.0 * (_LAB_DELTA**2)
_LAB_INV_3D2 = 1.0 / _LAB_THREE_DELTA2
_LAB_FOUR_29 = 4.0 / 29.0


def evaluate_actinic_lut_cpu(
    linear_rgb: np.ndarray,
    tables: SpectralTables,
    *,
    input_color_space: InputColorSpace | None = None,
) -> np.ndarray:
    """Evaluate the 2D `tc` spectral exposure LUT on CPU via SciPy 2D cubic B-splines."""
    rgb = np.maximum(np.asarray(linear_rgb, dtype=np.float64), 0.0)
    orig_shape = rgb.shape
    mat = tables.rgb_to_xyz_scene(input_color_space)
    tc, brightness = xyz_to_tc_b(rgb.reshape(-1, 3) @ mat.T)

    out = np.zeros((tc.shape[0], tables.n_channels), dtype=np.float64)
    nonzero = brightness > 1e-12
    if np.any(nonzero):
        unit_act = sample_lut_cubic_2d(tables.actinic_lut_2d, tc[nonzero])
        out[nonzero] = np.maximum(unit_act, 0.0) * brightness[nonzero, None]
    return out.astype(np.float32).reshape((*orig_shape[:-1], tables.n_channels))


def upsample_xyz_to_spectra(xyz: np.ndarray, loaded: LoadedSpectralLUT) -> np.ndarray:
    """Directly upsample CIE XYZ `(..., 3)` via 2D cubic B-splines for test cross-checks."""
    arr = np.asarray(xyz, dtype=np.float64)
    tc, brightness = xyz_to_tc_b(arr.reshape(-1, 3))
    spectra_36 = resample_spectral_grid(loaded.spectra_2d, loaded.wavelengths_nm, WAVELENGTHS_NM)
    unit_spectra = np.maximum(sample_lut_cubic_2d(spectra_36, tc), 0.0)
    scaled = np.where(brightness[:, None] > 1e-12, unit_spectra * brightness[:, None], 0.0)
    return scaled.reshape((*arr.shape[:-1], len(WAVELENGTHS_NM)))


def _lab_f_np(values: np.ndarray) -> np.ndarray:
    """Evaluate the CIE 1976 L*a*b* forward transfer function on non-negative normalized XYZ."""
    return np.where(
        values > _LAB_DELTA3,
        np.cbrt(np.maximum(values, 0.0)),
        _LAB_INV_3D2 * values + _LAB_FOUR_29,
    )


def _lab_f_inv_np(values: np.ndarray) -> np.ndarray:
    """Evaluate the CIE 1976 L*a*b* inverse transfer function."""
    return np.where(
        values > _LAB_DELTA,
        values * values * values,
        _LAB_THREE_DELTA2 * (values - _LAB_FOUR_29),
    )


def gamut_map_linear_rgb_cpu(
    unclipped_linear_srgb: np.ndarray,
    color_space: OutputColorSpace = "srgb",
    knee: float = 0.90,
) -> np.ndarray:
    """CPU reference oracle for smooth CIE Lab constant-(L*, hue) gamut compression."""
    target_space = validate_output_color_space(color_space)
    xyz_to_tgt = XYZ_D65_TO_SRGB if target_space == "srgb" else XYZ_D65_TO_DISPLAY_P3
    k_val = float(np.clip(knee, 0.5, 0.9999))
    s_span = max(1.0 - k_val, 1e-5)

    arr = np.asarray(unclipped_linear_srgb, dtype=np.float64)
    orig_shape = arr.shape
    flat = arr.reshape(-1, 3)

    xyz = np.maximum(flat @ SRGB_TO_XYZ_D65.T, 0.0)
    y_vals = xyz[:, 1]
    super_white = y_vals > 1.0
    if np.any(super_white):
        xyz[super_white] = xyz[super_white] / y_vals[super_white, None]
        y_vals = xyz[:, 1]

    rgb_tgt = xyz @ xyz_to_tgt.T
    out = np.clip(rgb_tgt, 0.0, 1.0)

    nonzero = y_vals > 1e-7
    if not np.any(nonzero):
        return np.zeros(orig_shape, dtype=np.float32)

    fx = _lab_f_np(xyz[:, 0] / D65_WHITE_XYZ[0])
    fy = _lab_f_np(xyz[:, 1] / D65_WHITE_XYZ[1])
    fz = _lab_f_np(xyz[:, 2] / D65_WHITE_XYZ[2])
    a_val = 500.0 * (fx - fy)
    b_val = 200.0 * (fy - fz)
    chroma = np.hypot(a_val, b_val)

    chrom_mask = nonzero & (chroma >= 1e-6)
    if not np.any(chrom_mask):
        out[~nonzero] = 0.0
        return out.astype(np.float32).reshape(orig_shape)

    def _eval_rgb(
        fy_v: np.ndarray, y_v: np.ndarray, da_v: np.ndarray, db_v: np.ndarray, c_v: np.ndarray
    ) -> np.ndarray:
        fx_t = fy_v + (c_v * da_v) / 500.0
        fz_t = fy_v - (c_v * db_v) / 200.0
        xyz_t = np.stack(
            [D65_WHITE_XYZ[0] * _lab_f_inv_np(fx_t), y_v, D65_WHITE_XYZ[2] * _lab_f_inv_np(fz_t)],
            axis=-1,
        )
        return xyz_t @ xyz_to_tgt.T

    def _in_cube(rgb_v: np.ndarray) -> np.ndarray:
        return np.all((rgb_v >= 0.0) & (rgb_v <= 1.0), axis=-1)

    idx_c = np.where(chrom_mask)[0]
    fy_c = fy[idx_c]
    y_c = y_vals[idx_c]
    c_c = chroma[idx_c]
    da_c = a_val[idx_c] / c_c
    db_c = b_val[idx_c] / c_c
    inside_c = _in_cube(rgb_tgt[idx_c])

    def _bisect_and_compress(
        sub_idx: np.ndarray, lo: np.ndarray, hi: np.ndarray, iters: int
    ) -> None:
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            ok = _in_cube(_eval_rgb(fy_c[sub_idx], y_c[sub_idx], da_c[sub_idx], db_c[sub_idx], mid))
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
        c_max = np.maximum(lo, 1e-6)
        d_rel = c_c[sub_idx] / c_max
        t_ex = np.maximum(d_rel - k_val, 0.0)
        d_new = k_val + s_span * (t_ex / (t_ex + s_span))
        mapped = _eval_rgb(fy_c[sub_idx], y_c[sub_idx], da_c[sub_idx], db_c[sub_idx], d_new * c_max)
        out[idx_c[sub_idx]] = np.clip(mapped, 0.0, 1.0)

    in_idx = np.where(inside_c)[0]
    if in_idx.size > 0:
        c_probe = c_c[in_idx] / k_val
        probe_ok = _in_cube(
            _eval_rgb(fy_c[in_idx], y_c[in_idx], da_c[in_idx], db_c[in_idx], c_probe)
        )
        out[idx_c[in_idx[probe_ok]]] = rgb_tgt[idx_c[in_idx[probe_ok]]]
        near_idx = in_idx[~probe_ok]
        if near_idx.size > 0:
            _bisect_and_compress(near_idx, c_c[near_idx].copy(), c_probe[~probe_ok].copy(), 9)

    oog_idx = np.where(~inside_c)[0]
    if oog_idx.size > 0:
        _bisect_and_compress(
            oog_idx, np.zeros(oog_idx.size, dtype=np.float64), c_c[oog_idx].copy(), 12
        )

    out[~nonzero] = 0.0
    return out.astype(np.float32).reshape(orig_shape)
