"""Stage 1: 36-band (380-730 nm) spectral upsampling, 2D `tc` LUTs, and shared colorimetry."""

from __future__ import annotations

import hashlib
import warnings
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mlx.core as mx
import numpy as np
from scipy.ndimage import spline_filter

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import colour

from src.physics.spectral_luts import (
    DEFAULT_SPECTRAL_UPSAMPLER,
    LoadedSpectralLUT,
    load_spectral_lut,
    resample_spectral_grid,
    sample_lut_cubic_2d,
    xyz_to_tc_b,
)
from src.utils.stocks import FilmStock, SensitivityBand

WAVELENGTHS_NM = np.arange(380.0, 740.0, 10.0, dtype=np.float64)

InputColorSpace = Literal["rec2020", "srgb"]
VALID_INPUT_COLOR_SPACES: tuple[InputColorSpace, ...] = ("rec2020", "srgb")

# Reference CIE D65 2-degree white point shared across sRGB, Display P3, and Rec.2020 matrices
# so neutral grays (R == G == B) map identically across every RGB space to float64 precision.
D65_WHITE_XYZ = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)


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
SRGB_TO_DISPLAY_P3 = XYZ_D65_TO_DISPLAY_P3 @ SRGB_TO_XYZ_D65
DISPLAY_P3_TO_SRGB = XYZ_D65_TO_SRGB @ DISPLAY_P3_TO_XYZ_D65
REC2020_TO_DISPLAY_P3 = XYZ_D65_TO_DISPLAY_P3 @ REC2020_TO_XYZ_D65
DISPLAY_P3_TO_REC2020 = XYZ_D65_TO_REC2020 @ DISPLAY_P3_TO_XYZ_D65


def linear_srgb_to_rec2020(linear_srgb: np.ndarray) -> np.ndarray:
    """Convert linear D65 sRGB radiance to linear D65 Rec.2020 without gamut clipping."""
    arr = np.asarray(linear_srgb, dtype=np.float32)
    mat = SRGB_TO_REC2020.astype(np.float32).T
    return np.maximum(arr @ mat, 0.0).astype(np.float32)


@dataclass(frozen=True)
class SpectralTables:
    """Pre-integrated 36-band Stage 1 spectral sensitization 2D `tc` LUT for GPU execution."""

    wavelengths_nm: np.ndarray
    sensitivity_curves_rgb: np.ndarray
    actinic_lut_2d: np.ndarray
    spline_coeffs_2d: np.ndarray
    cat_d65_to_scene: np.ndarray
    input_color_space: InputColorSpace = "rec2020"
    upsampler_id: str = DEFAULT_SPECTRAL_UPSAMPLER
    lut_sha256: str = ""

    def rgb_to_xyz_scene(self, color_space: InputColorSpace | None = None) -> np.ndarray:
        """Return the 3x3 linear RGB -> XYZ matrix adapted to the LUT's scene illuminant."""
        space = color_space or self.input_color_space
        base = REC2020_TO_XYZ_D65 if space == "rec2020" else SRGB_TO_XYZ_D65
        return self.cat_d65_to_scene @ base


def _asymmetric_gaussian(
    wl: np.ndarray, peak_nm: float, sigma_short_nm: float, sigma_long_nm: float
) -> np.ndarray:
    """Evaluate a smooth two-sided Gaussian spectral lobe at wavelengths `wl`."""
    sigma = np.where(wl <= peak_nm, sigma_short_nm, sigma_long_nm)
    return np.exp(-0.5 * ((wl - peak_nm) / sigma) ** 2)


def build_sensitivity_curve(band: SensitivityBand, wl: np.ndarray = WAVELENGTHS_NM) -> np.ndarray:
    """Construct a layer's normalized spectral sensitivity curve S(lambda) across 380-730 nm.

    Uses digitized datasheet `log10_sensitivity` tables when provided (interpolating in log10
    space so steep spectral cutoffs remain exponential) and falls back to the dual-asymmetric
    Gaussian parameterization otherwise.
    """
    if band.log10_sensitivity is not None:
        src_wl = (
            np.asarray(band.wavelengths_nm, dtype=np.float64)
            if band.wavelengths_nm is not None
            else WAVELENGTHS_NM
        )
        log_vals = np.asarray(band.log10_sensitivity, dtype=np.float64)
        log_interp = np.interp(wl, src_wl, log_vals)
        return np.power(10.0, log_interp - np.max(log_interp))

    primary = _asymmetric_gaussian(wl, band.peak_nm, band.sigma_short_nm, band.sigma_long_nm)
    secondary = band.secondary_weight * np.exp(
        -0.5 * ((wl - band.secondary_peak_nm) / band.secondary_sigma_nm) ** 2
    )
    curve = primary + secondary
    return curve / np.max(curve)


def _cie_cmfs_and_illuminant(illuminant_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample CIE 1931 2-degree CMFs and D55/D65 spectral power distributions onto 380-730 nm."""
    shape = colour.SpectralShape(380, 730, 10)
    cmfs = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"].copy().align(shape)
    illum = colour.SDS_ILLUMINANTS[illuminant_name].copy().align(shape)
    d65 = colour.SDS_ILLUMINANTS["D65"].copy().align(shape)
    return cmfs.values, illum.values, d65.values


def _bradford_cat_matrix(src_white_xyz: np.ndarray, dst_white_xyz: np.ndarray) -> np.ndarray:
    """Compute the 3x3 Bradford chromatic adaptation matrix between two XYZ white points."""
    m_bradford = np.array(
        [
            [0.8951, 0.2664, -0.1614],
            [-0.7502, 1.7135, 0.0367],
            [0.0389, -0.0685, 1.0296],
        ],
        dtype=np.float64,
    )
    src_lms = m_bradford @ src_white_xyz
    dst_lms = m_bradford @ dst_white_xyz
    scale = np.diag(dst_lms / src_lms)
    return np.linalg.inv(m_bradford) @ scale @ m_bradford


def _scene_illuminant_cat(scene_illuminant: str | None, observer_name: str) -> np.ndarray:
    """Return the 3x3 Bradford CAT from D65 to `scene_illuminant` (identity for D65 / None)."""
    if scene_illuminant is None or scene_illuminant.upper() == "D65":
        return np.eye(3, dtype=np.float64)

    shape = colour.SpectralShape(380, 730, 10)
    cmfs = colour.MSDS_CMFS[observer_name].copy().align(shape).values
    illum_spd = colour.SDS_ILLUMINANTS[scene_illuminant].copy().align(shape).values
    white_xyz = np.sum(illum_spd[:, None] * cmfs, axis=0)
    white_xyz = white_xyz / max(float(white_xyz[1]), 1e-12)
    return _bradford_cat_matrix(D65_WHITE_XYZ, white_xyz)


def _prefilter_cubic_2d_float4(table_2d: np.ndarray) -> np.ndarray:
    """Prefilter `(N, N, 3)` into a `(N+3, N+3, 4)` float32 cubic B-spline halo for Metal.

    Matches SciPy `map_coordinates(..., order=3, mode="nearest")` by edge-prepadding 12 cells
    prior to `spline_filter` and keeping the 1-lo / 2-hi halo needed for branchless 4x4 taps.
    """
    n = table_2d.shape[0]
    pad = 12
    coeffs = np.zeros((n + 3, n + 3, 4), dtype=np.float32)
    for ch in range(3):
        padded = np.pad(table_2d[:, :, ch], pad, mode="edge")
        filtered = spline_filter(padded, order=3, mode="nearest")
        coeffs[:, :, ch] = filtered[pad - 1 : pad + n + 2, pad - 1 : pad + n + 2].astype(np.float32)
    return coeffs


def _build_actinic_2d_lut(
    loaded: LoadedSpectralLUT,
    sens_rgb: np.ndarray,
    taking_illuminant: str,
    cat_d65_to_scene: np.ndarray,
) -> np.ndarray:
    """Fold 36-band spectral integration and midgray normalization into a `(N, N, 3)` `tc` LUT."""
    spectra_36 = resample_spectral_grid(loaded.spectra_2d, loaded.wavelengths_nm, WAVELENGTHS_NM)

    if loaded.kind == "reflectance":
        _, taking_spd, _ = _cie_cmfs_and_illuminant(taking_illuminant)
        weights = sens_rgb.astype(np.float64) * taking_spd[None, :]
    else:
        weights = sens_rgb.astype(np.float64)

    act_2d_raw = spectra_36 @ weights.T  # (N, N, 3)

    xyz_mid = (loaded.midgray * (cat_d65_to_scene @ D65_WHITE_XYZ))[None, :]
    tc_mid, b_mid = xyz_to_tc_b(xyz_mid)
    act_mid_raw = sample_lut_cubic_2d(act_2d_raw, tc_mid)[0] * b_mid[0]
    if np.any(act_mid_raw <= 0.0) or not np.all(np.isfinite(act_mid_raw)):
        raise ValueError(
            f"Spectral LUT '{loaded.identifier}' produced non-positive midgray "
            f"response: {act_mid_raw}"
        )

    act_2d_norm = act_2d_raw * (loaded.midgray / act_mid_raw)[None, None, :]
    if not np.all(np.isfinite(act_2d_norm)):
        raise ValueError(f"Integrated 2D actinic LUT for '{loaded.identifier}' is non-finite")
    return act_2d_norm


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

    out = np.zeros((tc.shape[0], 3), dtype=np.float64)
    nonzero = brightness > 1e-12
    if np.any(nonzero):
        unit_act = sample_lut_cubic_2d(tables.actinic_lut_2d, tc[nonzero])
        out[nonzero] = np.maximum(unit_act, 0.0) * brightness[nonzero, None]
    return out.astype(np.float32).reshape(orig_shape)


def build_spectral_tables(
    stock: FilmStock,
    input_color_space: InputColorSpace = "rec2020",
    upsampler: str | Path = DEFAULT_SPECTRAL_UPSAMPLER,
) -> SpectralTables:
    """Precompute the Stage 1 native 2D `tc` spectral sensitization LUT for `stock`."""
    wavelengths = WAVELENGTHS_NM
    sens_rgb = np.stack(
        [build_sensitivity_curve(band, wavelengths) for band in stock.sensitivity_rgb], axis=0
    )

    loaded = load_spectral_lut(upsampler)
    cat_d65_to_scene = _scene_illuminant_cat(loaded.scene_illuminant, loaded.observer)
    act_2d_f64 = _build_actinic_2d_lut(
        loaded,
        sens_rgb,
        taking_illuminant=stock.illuminant,
        cat_d65_to_scene=cat_d65_to_scene,
    )
    act_2d_f32 = act_2d_f64.astype(np.float32)
    spline_coeffs_2d = _prefilter_cubic_2d_float4(act_2d_f64)
    lut_sha256 = hashlib.sha256(act_2d_f32.tobytes()).hexdigest()

    return SpectralTables(
        wavelengths_nm=wavelengths.astype(np.float32),
        sensitivity_curves_rgb=sens_rgb.astype(np.float32),
        actinic_lut_2d=act_2d_f32,
        spline_coeffs_2d=spline_coeffs_2d,
        cat_d65_to_scene=cat_d65_to_scene,
        input_color_space=input_color_space,
        upsampler_id=loaded.identifier,
        lut_sha256=lut_sha256,
    )


_ACTINIC_LUT2D_KERNEL_HEADER = """
inline float3 eval_cubic2d_actinic(
    float r_raw,
    float g_raw,
    float b_raw,
    float3 m0,
    float3 m1,
    float3 m2,
    const device float4* lut4,
    uint N,
    uint stride_u
) {
    float3 rgb = max(float3(r_raw, g_raw, b_raw), float3(0.0f));
    float X = dot(m0, rgb);
    float Y = dot(m1, rgb);
    float Z = dot(m2, rgb);

    float b_sum = X + Y + Z;
    if (b_sum <= 1e-12f) {
        return float3(0.0f);
    }

    float inv_b = 1.0f / b_sum;
    float one_minus_x = max(1.0f - X * inv_b, 1e-12f);
    float u = clamp(one_minus_x * one_minus_x, 0.0f, 1.0f);
    float v = clamp((Y * inv_b) / one_minus_x, 0.0f, 1.0f);

    float max_idx = float(N - 1u);
    float fu = u * max_idx;
    float fv = v * max_idx;
    uint iu = min(uint(fu), N - 1u);
    uint iv = min(uint(fv), N - 1u);
    float fx = fu - float(iu);
    float fy = fv - float(iv);

    float omx = 1.0f - fx;
    float fx2 = fx * fx;
    float fx3 = fx2 * fx;
    float wx0 = (omx * omx * omx) * (1.0f / 6.0f);
    float wx1 = (3.0f * fx3 - 6.0f * fx2 + 4.0f) * (1.0f / 6.0f);
    float wx2 = (-3.0f * fx3 + 3.0f * fx2 + 3.0f * fx + 1.0f) * (1.0f / 6.0f);
    float wx3 = fx3 * (1.0f / 6.0f);

    float omy = 1.0f - fy;
    float fy2 = fy * fy;
    float fy3 = fy2 * fy;
    float wy0 = (omy * omy * omy) * (1.0f / 6.0f);
    float wy1 = (3.0f * fy3 - 6.0f * fy2 + 4.0f) * (1.0f / 6.0f);
    float wy2 = (-3.0f * fy3 + 3.0f * fy2 + 3.0f * fy + 1.0f) * (1.0f / 6.0f);
    float wy3 = fy3 * (1.0f / 6.0f);

    uint row0 = iu * stride_u + iv;
    float4 r0 = wy0 * lut4[row0] + wy1 * lut4[row0 + 1u]
              + wy2 * lut4[row0 + 2u] + wy3 * lut4[row0 + 3u];
    uint row1 = row0 + stride_u;
    float4 r1 = wy0 * lut4[row1] + wy1 * lut4[row1 + 1u]
              + wy2 * lut4[row1 + 2u] + wy3 * lut4[row1 + 3u];
    uint row2 = row1 + stride_u;
    float4 r2 = wy0 * lut4[row2] + wy1 * lut4[row2 + 1u]
              + wy2 * lut4[row2 + 2u] + wy3 * lut4[row2 + 3u];
    uint row3 = row2 + stride_u;
    float4 r3 = wy0 * lut4[row3] + wy1 * lut4[row3 + 1u]
              + wy2 * lut4[row3 + 2u] + wy3 * lut4[row3 + 3u];

    float4 val = wx0 * r0 + wx1 * r1 + wx2 * r2 + wx3 * r3;
    return max(val.xyz * b_sum, float3(0.0f));
}

inline void load_rgb4(
    const device float* rgb_in,
    uint idx4,
    thread float4& v0,
    thread float4& v1,
    thread float4& v2
) {
    const device float4* in4 = reinterpret_cast<const device float4*>(rgb_in);
    uint vec_base = idx4 * 3u;
    v0 = in4[vec_base + 0u];
    v1 = in4[vec_base + 1u];
    v2 = in4[vec_base + 2u];
}

inline void load_rgb4(
    const constant float* rgb_in,
    uint idx4,
    thread float4& v0,
    thread float4& v1,
    thread float4& v2
) {
    uint base = idx4 * 12u;
    v0 = float4(rgb_in[base + 0u], rgb_in[base + 1u], rgb_in[base + 2u], rgb_in[base + 3u]);
    v1 = float4(rgb_in[base + 4u], rgb_in[base + 5u], rgb_in[base + 6u], rgb_in[base + 7u]);
    v2 = float4(rgb_in[base + 8u], rgb_in[base + 9u], rgb_in[base + 10u], rgb_in[base + 11u]);
}
"""

_ACTINIC_LUT2D_KERNEL_BODY = """
uint idx4 = thread_position_in_grid.x;
uint n_pixels = uint(lut_params[0]);
uint N = uint(lut_params[1]);
uint n_quads = n_pixels >> 2u;
uint stride_u = N + 3u;

float3 m0 = float3(rgb_to_xyz[0], rgb_to_xyz[1], rgb_to_xyz[2]);
float3 m1 = float3(rgb_to_xyz[3], rgb_to_xyz[4], rgb_to_xyz[5]);
float3 m2 = float3(rgb_to_xyz[6], rgb_to_xyz[7], rgb_to_xyz[8]);
const device float4* lut4 = reinterpret_cast<const device float4*>(lut);

if (idx4 < n_quads) {
    device float4* out4 = reinterpret_cast<device float4*>(actinic_out);
    uint vec_base = idx4 * 3u;

    float4 v0;
    float4 v1;
    float4 v2;
    load_rgb4(rgb_in, idx4, v0, v1, v2);

    float3 e0 = eval_cubic2d_actinic(v0.x, v0.y, v0.z, m0, m1, m2, lut4, N, stride_u);
    float3 e1 = eval_cubic2d_actinic(v0.w, v1.x, v1.y, m0, m1, m2, lut4, N, stride_u);
    float3 e2 = eval_cubic2d_actinic(v1.z, v1.w, v2.x, m0, m1, m2, lut4, N, stride_u);
    float3 e3 = eval_cubic2d_actinic(v2.y, v2.z, v2.w, m0, m1, m2, lut4, N, stride_u);

    out4[vec_base + 0u] = float4(e0.x, e0.y, e0.z, e1.x);
    out4[vec_base + 1u] = float4(e1.y, e1.z, e2.x, e2.y);
    out4[vec_base + 2u] = float4(e2.z, e3.x, e3.y, e3.z);
    return;
}

if (idx4 == n_quads) {
    for (uint p = n_quads * 4u; p < n_pixels; ++p) {
        uint base3 = p * 3u;
        float3 e = eval_cubic2d_actinic(
            rgb_in[base3], rgb_in[base3 + 1u], rgb_in[base3 + 2u],
            m0, m1, m2, lut4, N, stride_u
        );
        actinic_out[base3 + 0u] = e.x;
        actinic_out[base3 + 1u] = e.y;
        actinic_out[base3 + 2u] = e.z;
    }
}
"""

_COMPILED_ACTINIC_LUT2D_KERNEL = None
_ACTINIC_LUT_GPU_CACHE: dict[int, mx.array] = {}
_ACTINIC_MAT_GPU_CACHE: dict[int, dict[InputColorSpace, mx.array]] = {}
_ACTINIC_PARAMS_CACHE: dict[tuple[int, int], mx.array] = {}


def _get_actinic_lut2d_kernel():
    """Compile and cache the inline Metal 2D cubic B-spline `tc` spectral LUT kernel."""
    global _COMPILED_ACTINIC_LUT2D_KERNEL
    if _COMPILED_ACTINIC_LUT2D_KERNEL is None:
        _COMPILED_ACTINIC_LUT2D_KERNEL = mx.fast.metal_kernel(
            name="actinic_spectral_lut2d_cubic_vec4_kernel",
            input_names=["rgb_in", "lut", "rgb_to_xyz", "lut_params"],
            output_names=["actinic_out"],
            header=_ACTINIC_LUT2D_KERNEL_HEADER,
            source=_ACTINIC_LUT2D_KERNEL_BODY,
        )
    return _COMPILED_ACTINIC_LUT2D_KERNEL


def apply_actinic_spectral_lut(
    linear_rgb: mx.array | np.ndarray,
    tables: SpectralTables,
    *,
    input_color_space: InputColorSpace | None = None,
) -> mx.array:
    """Upsample linear D65 RGB to 3-layer actinic exposure via the 2D `tc` Metal cubic LUT.

    Evaluates the native `(N, N, 3)` chromaticity LUT directly in `(u, v, b)` space using a
    prefiltered 4x4 cubic B-spline kernel, preserving exact neutral grays, native chromaticity
    resolution, and unbounded HDR linearity across `"rec2020"` and `"srgb"` inputs.
    """
    kernel = _get_actinic_lut2d_kernel()
    src_space = input_color_space or tables.input_color_space
    rgb_mx = (
        mx.contiguous(linear_rgb)
        if isinstance(linear_rgb, mx.array)
        else mx.array(np.asarray(linear_rgb, dtype=np.float32))
    )
    height, width, _ = rgb_mx.shape
    lut_n = int(tables.actinic_lut_2d.shape[0])

    cache_key = id(tables)
    if cache_key not in _ACTINIC_LUT_GPU_CACHE:
        lut_arr = mx.array(tables.spline_coeffs_2d.reshape(-1))
        mx.eval(lut_arr)
        _ACTINIC_LUT_GPU_CACHE[cache_key] = lut_arr
        _ACTINIC_MAT_GPU_CACHE[cache_key] = {}
        weakref.finalize(tables, _ACTINIC_LUT_GPU_CACHE.pop, cache_key, None)
        weakref.finalize(tables, _ACTINIC_MAT_GPU_CACHE.pop, cache_key, None)
    lut_mx = _ACTINIC_LUT_GPU_CACHE[cache_key]

    mat_cache = _ACTINIC_MAT_GPU_CACHE[cache_key]
    if src_space not in mat_cache:
        mat_arr = mx.array(tables.rgb_to_xyz_scene(src_space).astype(np.float32).reshape(-1))
        mx.eval(mat_arr)
        mat_cache[src_space] = mat_arr
    mat_mx = mat_cache[src_space]

    n_pixels = height * width
    max_single_dispatch = 67_108_864
    if n_pixels <= max_single_dispatch:
        p_key = (n_pixels, lut_n)
        if p_key not in _ACTINIC_PARAMS_CACHE:
            p_arr = mx.array(np.array([n_pixels, lut_n], dtype=np.int32))
            mx.eval(p_arr)
            _ACTINIC_PARAMS_CACHE[p_key] = p_arr
        params = _ACTINIC_PARAMS_CACHE[p_key]
        n_threads = (n_pixels >> 2) + (1 if (n_pixels & 3) else 0)
        (actinic_flat,) = kernel(
            inputs=[rgb_mx.reshape(-1), lut_mx, mat_mx, params],
            grid=(max(1, n_threads), 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_pixels * 3,)],
            output_dtypes=[mx.float32],
        )
        out = actinic_flat.reshape((height, width, 3))
        mx.eval(out)
        return out

    strip_rows = max(1, (max_single_dispatch // max(width, 1)) & ~3)
    strips: list[mx.array] = []
    for row_start in range(0, height, strip_rows):
        row_end = min(row_start + strip_rows, height)
        strip_height = row_end - row_start
        spixels = strip_height * width
        params = mx.array(np.array([spixels, lut_n], dtype=np.int32))
        n_threads = (spixels >> 2) + (1 if (spixels & 3) else 0)
        (strip_flat,) = kernel(
            inputs=[mx.contiguous(rgb_mx[row_start:row_end]).reshape(-1), lut_mx, mat_mx, params],
            grid=(max(1, n_threads), 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(spixels * 3,)],
            output_dtypes=[mx.float32],
        )
        strip_out = strip_flat.reshape((strip_height, width, 3))
        mx.eval(strip_out)
        strips.append(strip_out)
    out = mx.concatenate(strips, axis=0)
    mx.eval(out)
    return out
