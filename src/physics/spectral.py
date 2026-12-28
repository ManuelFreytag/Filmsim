"""Stage 1: 36-band (380-730 nm) spectral upsampling and 2D `tc` LUTs on MLX GPU."""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from functools import lru_cache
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
from src.utils.colorimetry import (
    D65_WHITE_XYZ,
    REC2020_TO_XYZ_D65,
    SRGB_TO_XYZ_D65,
    bradford_cat_matrix,
)
from src.utils.stocks import FilmStock, SensitivityBand

WAVELENGTHS_NM = np.arange(380.0, 740.0, 10.0, dtype=np.float64)

InputColorSpace = Literal["rec2020", "srgb"]


@dataclass(frozen=True)
class SpectralTables:
    """Pre-integrated 36-band Stage 1 spectral sensitization 2D `tc` LUT for GPU execution."""

    wavelengths_nm: np.ndarray
    sensitivity_curves_rgb: np.ndarray
    actinic_lut_2d: np.ndarray
    spline_coeffs_mx: mx.array
    rec2020_to_xyz_mx: mx.array
    srgb_to_xyz_mx: mx.array
    cat_d65_to_scene: np.ndarray
    input_color_space: InputColorSpace = "rec2020"
    upsampler_id: str = DEFAULT_SPECTRAL_UPSAMPLER
    lut_sha256: str = ""
    n_channels: int = 3
    daylight_vs_native_gain: tuple[float, ...] = (1.0, 1.0, 1.0)
    sensitivity_curves: np.ndarray | None = None

    def rgb_to_xyz_scene(self, color_space: InputColorSpace | None = None) -> np.ndarray:
        """Return the 3x3 linear RGB -> XYZ matrix adapted to the LUT's scene illuminant."""
        space = color_space or self.input_color_space
        base = REC2020_TO_XYZ_D65 if space == "rec2020" else SRGB_TO_XYZ_D65
        return self.cat_d65_to_scene @ base


def build_sensitivity_curve(band: SensitivityBand, wl: np.ndarray = WAVELENGTHS_NM) -> np.ndarray:
    """Construct a layer's normalized spectral sensitivity curve S(lambda) across 380-730 nm."""
    src_wl = np.asarray(band.wavelengths_nm, dtype=np.float64)
    log_vals = np.asarray(band.log10_sensitivity, dtype=np.float64)
    log_interp = np.interp(wl, src_wl, log_vals)
    return np.power(10.0, log_interp - np.max(log_interp))


def _cie_cmfs_and_illuminant(illuminant_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample CIE 1931 2-deg CMFs and D55/D65/blackbody `<T>K` SPDs onto 380-730 nm."""
    shape = colour.SpectralShape(380, 730, 10)
    cmfs = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"].copy().align(shape)
    name_clean = illuminant_name.strip()
    if name_clean.upper().endswith("K"):
        temp_k = float(name_clean[:-1])
        illum_vals = colour.sd_blackbody(temp_k, shape=shape).values
    else:
        illum_vals = colour.SDS_ILLUMINANTS[name_clean].copy().align(shape).values
    d65 = colour.SDS_ILLUMINANTS["D65"].copy().align(shape)
    return cmfs.values, illum_vals, d65.values


def _scene_illuminant_cat(scene_illuminant: str | None, observer_name: str) -> np.ndarray:
    """Return the 3x3 Bradford CAT from D65 to `scene_illuminant` (identity for D65 / None)."""
    if scene_illuminant is None or scene_illuminant.upper() == "D65":
        return np.eye(3, dtype=np.float64)

    shape = colour.SpectralShape(380, 730, 10)
    cmfs = colour.MSDS_CMFS[observer_name].copy().align(shape).values
    illum_spd = colour.SDS_ILLUMINANTS[scene_illuminant].copy().align(shape).values
    white_xyz = np.sum(illum_spd[:, None] * cmfs, axis=0)
    white_xyz = white_xyz / max(float(white_xyz[1]), 1e-12)
    return bradford_cat_matrix(D65_WHITE_XYZ, white_xyz)


def _prefilter_cubic_2d_float4(table_2d: np.ndarray) -> np.ndarray:
    """Prefilter `(N, N, C)` (`C` in {3, 4}) into a `(N+3, N+3, 4)` float32 B-spline halo.

    Matches SciPy `map_coordinates(..., order=3, mode="nearest")` by edge-prepadding 12 cells
    prior to `spline_filter` and keeping the 1-lo / 2-hi halo needed for branchless 4x4 taps.
    """
    n = table_2d.shape[0]
    n_channels = table_2d.shape[2]
    pad = 12
    coeffs = np.zeros((n + 3, n + 3, 4), dtype=np.float32)
    for ch in range(n_channels):
        padded = np.pad(table_2d[:, :, ch], pad, mode="edge")
        filtered = spline_filter(padded, order=3, mode="nearest")
        coeffs[:, :, ch] = filtered[pad - 1 : pad + n + 2, pad - 1 : pad + n + 2].astype(np.float32)
    return coeffs


def _build_actinic_2d_lut(
    loaded: LoadedSpectralLUT,
    sens_layers: np.ndarray,
    taking_illuminant: str,
    cat_d65_to_scene: np.ndarray,
) -> np.ndarray:
    """Fold 36-band spectral integration and midgray normalization into a `(N, N, C)` `tc` LUT."""
    spectra_36 = resample_spectral_grid(loaded.spectra_2d, loaded.wavelengths_nm, WAVELENGTHS_NM)

    if loaded.kind == "reflectance":
        _, taking_spd, _ = _cie_cmfs_and_illuminant(taking_illuminant)
        weights = sens_layers.astype(np.float64) * taking_spd[None, :]
    else:
        weights = sens_layers.astype(np.float64)

    act_2d_raw = spectra_36 @ weights.T  # (N, N, C)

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


def _compute_daylight_vs_native_gain(
    sens_layers: np.ndarray, taking_illuminant: str
) -> tuple[float, ...]:
    """Compute per-channel actinic gain when 5500K daylight strikes a non-daylight emulsion."""
    n_channels = sens_layers.shape[0]
    if taking_illuminant.strip().upper() == "D55":
        return (1.0,) * n_channels
    _, d55_spd, _ = _cie_cmfs_and_illuminant("D55")
    _, native_spd, _ = _cie_cmfs_and_illuminant(taking_illuminant)
    d55_resp = sens_layers @ d55_spd
    native_resp = sens_layers @ native_spd
    ratio = d55_resp / np.maximum(native_resp, 1e-12)
    norm_ratio = ratio / max(float(ratio[1]), 1e-12)
    return tuple(float(v) for v in norm_ratio)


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
    if stock.sensitivity_cyan_4th is not None:
        sens_c4 = build_sensitivity_curve(stock.sensitivity_cyan_4th, wavelengths)[None, :]
        sens_layers = np.concatenate([sens_rgb, sens_c4], axis=0)
    else:
        sens_layers = sens_rgb
    n_channels = int(sens_layers.shape[0])

    loaded = load_spectral_lut(upsampler)
    cat_d65_to_scene = _scene_illuminant_cat(loaded.scene_illuminant, loaded.observer)
    act_2d_f64 = _build_actinic_2d_lut(
        loaded,
        sens_layers,
        taking_illuminant=stock.taking_illuminant,
        cat_d65_to_scene=cat_d65_to_scene,
    )
    daylight_gain = _compute_daylight_vs_native_gain(sens_layers, stock.taking_illuminant)
    act_2d_f32 = act_2d_f64.astype(np.float32)
    spline_coeffs_mx = mx.array(_prefilter_cubic_2d_float4(act_2d_f64))
    rec2020_to_xyz_mx = mx.array(
        (cat_d65_to_scene @ REC2020_TO_XYZ_D65).astype(np.float32).reshape(-1)
    )
    srgb_to_xyz_mx = mx.array((cat_d65_to_scene @ SRGB_TO_XYZ_D65).astype(np.float32).reshape(-1))
    mx.eval(spline_coeffs_mx, rec2020_to_xyz_mx, srgb_to_xyz_mx)
    lut_sha256 = hashlib.sha256(act_2d_f32.tobytes()).hexdigest()

    return SpectralTables(
        wavelengths_nm=wavelengths.astype(np.float32),
        sensitivity_curves_rgb=sens_rgb.astype(np.float32),
        actinic_lut_2d=act_2d_f32,
        spline_coeffs_mx=spline_coeffs_mx,
        rec2020_to_xyz_mx=rec2020_to_xyz_mx,
        srgb_to_xyz_mx=srgb_to_xyz_mx,
        cat_d65_to_scene=cat_d65_to_scene,
        input_color_space=input_color_space,
        upsampler_id=loaded.identifier,
        lut_sha256=lut_sha256,
        n_channels=n_channels,
        daylight_vs_native_gain=daylight_gain,
        sensitivity_curves=sens_layers.astype(np.float32),
    )


_ACTINIC_LUT2D_KERNEL_HEADER = """
inline float4 eval_cubic2d_actinic4(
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
        return float4(0.0f);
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
    return max(val * b_sum, float4(0.0f));
}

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
    return eval_cubic2d_actinic4(r_raw, g_raw, b_raw, m0, m1, m2, lut4, N, stride_u).xyz;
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


_ACTINIC_LUT2D_KERNEL_BODY_4CH = """
uint idx = thread_position_in_grid.x;
uint n_pixels = uint(lut_params[0]);
if (idx >= n_pixels) return;
uint N = uint(lut_params[1]);
uint stride_u = N + 3u;

float3 m0 = float3(rgb_to_xyz[0], rgb_to_xyz[1], rgb_to_xyz[2]);
float3 m1 = float3(rgb_to_xyz[3], rgb_to_xyz[4], rgb_to_xyz[5]);
float3 m2 = float3(rgb_to_xyz[6], rgb_to_xyz[7], rgb_to_xyz[8]);
const device float4* lut4 = reinterpret_cast<const device float4*>(lut);

uint base3 = idx * 3u;
float4 e = eval_cubic2d_actinic4(
    rgb_in[base3], rgb_in[base3 + 1u], rgb_in[base3 + 2u],
    m0, m1, m2, lut4, N, stride_u
);
device float4* out4 = reinterpret_cast<device float4*>(actinic_out);
out4[idx] = e;
"""


@lru_cache(maxsize=2)
def _get_actinic_lut2d_kernel(n_channels: int = 3):
    """Compile and cache the inline Metal 2D cubic B-spline `tc` spectral LUT kernel."""
    if n_channels == 4:
        return mx.fast.metal_kernel(
            name="actinic_spectral_lut2d_cubic_4ch_kernel",
            input_names=["rgb_in", "lut", "rgb_to_xyz", "lut_params"],
            output_names=["actinic_out"],
            header=_ACTINIC_LUT2D_KERNEL_HEADER,
            source=_ACTINIC_LUT2D_KERNEL_BODY_4CH,
        )
    return mx.fast.metal_kernel(
        name="actinic_spectral_lut2d_cubic_vec4_kernel",
        input_names=["rgb_in", "lut", "rgb_to_xyz", "lut_params"],
        output_names=["actinic_out"],
        header=_ACTINIC_LUT2D_KERNEL_HEADER,
        source=_ACTINIC_LUT2D_KERNEL_BODY,
    )


def apply_actinic_spectral_lut(
    linear_rgb: mx.array | np.ndarray,
    tables: SpectralTables,
    *,
    input_color_space: InputColorSpace | None = None,
    apply_daylight_mismatch: bool = False,
) -> mx.array:
    """Upsample linear D65 RGB to 3- or 4-layer actinic exposure via the 2D `tc` Metal cubic LUT.

    Evaluates the native `(N, N, C)` chromaticity LUT directly in `(u, v, b)` space using a
    prefiltered 4x4 cubic B-spline kernel, preserving exact neutral grays, native chromaticity
    resolution, and unbounded HDR linearity across `"rec2020"` and `"srgb"` inputs.
    """
    n_channels = int(tables.n_channels)
    kernel = _get_actinic_lut2d_kernel(n_channels)
    src_space = input_color_space or tables.input_color_space
    rgb_mx = (
        mx.contiguous(linear_rgb)
        if isinstance(linear_rgb, mx.array)
        else mx.array(np.asarray(linear_rgb, dtype=np.float32))
    )
    height, width, _ = rgb_mx.shape
    lut_n = int(tables.actinic_lut_2d.shape[0])
    lut_mx = tables.spline_coeffs_mx.reshape(-1)
    mat_mx = tables.rec2020_to_xyz_mx if src_space == "rec2020" else tables.srgb_to_xyz_mx

    max_single_dispatch = 67_108_864
    single_dispatch = (height * width) <= max_single_dispatch
    strip_rows = height if single_dispatch else max(1, (max_single_dispatch // max(width, 1)) & ~3)

    strips: list[mx.array] = []
    for row_start in range(0, height, strip_rows):
        row_end = min(row_start + strip_rows, height)
        strip_height = row_end - row_start
        spixels = strip_height * width
        params = mx.array([spixels, lut_n], dtype=mx.int32)
        chunk_in = rgb_mx if single_dispatch else mx.contiguous(rgb_mx[row_start:row_end])

        n_threads = spixels if n_channels == 4 else ((spixels >> 2) + (1 if (spixels & 3) else 0))
        (strip_flat,) = kernel(
            inputs=[chunk_in.reshape(-1), lut_mx, mat_mx, params],
            grid=(max(1, n_threads), 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(spixels * n_channels,)],
            output_dtypes=[mx.float32],
        )
        strip_out = strip_flat.reshape((strip_height, width, n_channels))
        mx.eval(strip_out)
        strips.append(strip_out)

    out = strips[0] if len(strips) == 1 else mx.concatenate(strips, axis=0)
    if apply_daylight_mismatch and any(abs(g - 1.0) > 1e-6 for g in tables.daylight_vs_native_gain):
        gain_mx = mx.array(np.array(tables.daylight_vs_native_gain, dtype=np.float32))[
            None, None, :
        ]
        out = out * gain_mx
    mx.eval(out)
    return out
