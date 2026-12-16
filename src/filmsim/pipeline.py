"""End-to-end E-6 silver-halide simulation pipeline, Metal 3D LUT readout, and file export."""

from __future__ import annotations

import time
import weakref
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
import tifffile
from PIL import Image

from filmsim.chemistry import solve_e6_first_developer_chemistry
from filmsim.crystals_metal import (
    CalibratedCrystalParams,
    calibrate_stock_crystals,
    simulate_crystals_and_dye_clouds,
)
from filmsim.optics import apply_emulsion_optics
from filmsim.raw_loader import WhiteBalanceMode, load_linear_scene
from filmsim.spectral import SpectralTables, build_spectral_tables
from filmsim.stocks import FILM_FORMATS_MM, FilmStock, load_stock

_LUT3D_KERNEL_BODY = """
uint idx = thread_position_in_grid.x;
uint n_pixels = uint(lut_params[0]);
uint L = uint(lut_params[1]);
if (idx >= n_pixels) return;

float inv_max = max_density_inv[0];
float scale = float(L - 1u);
uint base3 = idx * 3u;

float fc = clamp(cmy_in[base3 + 0u] * inv_max, 0.0f, 1.0f) * scale;
float fm = clamp(cmy_in[base3 + 1u] * inv_max, 0.0f, 1.0f) * scale;
float fy = clamp(cmy_in[base3 + 2u] * inv_max, 0.0f, 1.0f) * scale;

uint c0 = min(uint(fc), L - 2u);
uint m0 = min(uint(fm), L - 2u);
uint y0 = min(uint(fy), L - 2u);
uint c1 = c0 + 1u;
uint m1 = m0 + 1u;
uint y1 = y0 + 1u;

float dc = fc - float(c0);
float dm = fm - float(m0);
float dy = fy - float(y0);

uint stride_m = L * 3u;
uint stride_c = L * stride_m;

auto fetch = [&](uint ic, uint im, uint iy) -> float3 {
    uint off = ic * stride_c + im * stride_m + iy * 3u;
    return float3(lut[off], lut[off + 1u], lut[off + 2u]);
};

float3 c00 = mix(fetch(c0, m0, y0), fetch(c0, m0, y1), dy);
float3 c01 = mix(fetch(c0, m1, y0), fetch(c0, m1, y1), dy);
float3 c10 = mix(fetch(c1, m0, y0), fetch(c1, m0, y1), dy);
float3 c11 = mix(fetch(c1, m1, y0), fetch(c1, m1, y1), dy);

float3 c0x = mix(c00, c01, dm);
float3 c1x = mix(c10, c11, dm);
float3 rgb = mix(c0x, c1x, dc);

rgb_out[base3 + 0u] = rgb.x;
rgb_out[base3 + 1u] = rgb.y;
rgb_out[base3 + 2u] = rgb.z;
"""

_ACTINIC_LUT3D_KERNEL_HEADER = """
inline float3 eval_tetrahedral_actinic(
    float r_raw,
    float g_raw,
    float b_raw,
    const device float* lut,
    uint L,
    float max_L,
    uint stride_r,
    uint stride_g
) {
    float r = max(r_raw, 0.0f);
    float g = max(g_raw, 0.0f);
    float b = max(b_raw, 0.0f);

    float hdr_scale = max(1.0f, max(r, max(g, b)));
    float scale = max_L / hdr_scale;

    float fr = clamp(r * scale, 0.0f, max_L);
    float fg = clamp(g * scale, 0.0f, max_L);
    float fb = clamp(b * scale, 0.0f, max_L);

    uint r0 = min(uint(fr), L - 2u);
    uint g0 = min(uint(fg), L - 2u);
    uint b0 = min(uint(fb), L - 2u);
    uint r1 = r0 + 1u;
    uint g1 = g0 + 1u;
    uint b1 = b0 + 1u;

    float dr = fr - float(r0);
    float dg = fg - float(g0);
    float db = fb - float(b0);

    auto fetch = [&](uint ir, uint ig, uint ib) -> float3 {
        uint off = ir * stride_r + ig * stride_g + ib * 3u;
        return float3(lut[off], lut[off + 1u], lut[off + 2u]);
    };

    float3 c000 = fetch(r0, g0, b0);
    float3 c111 = fetch(r1, g1, b1);
    float3 v;

    if (dr >= dg) {
        if (dg >= db) {
            v = (1.0f - dr) * c000 + (dr - dg) * fetch(r1, g0, b0)
              + (dg - db) * fetch(r1, g1, b0) + db * c111;
        } else if (dr >= db) {
            v = (1.0f - dr) * c000 + (dr - db) * fetch(r1, g0, b0)
              + (db - dg) * fetch(r1, g0, b1) + dg * c111;
        } else {
            v = (1.0f - db) * c000 + (db - dr) * fetch(r0, g0, b1)
              + (dr - dg) * fetch(r1, g0, b1) + dg * c111;
        }
    } else {
        if (dr >= db) {
            v = (1.0f - dg) * c000 + (dg - dr) * fetch(r0, g1, b0)
              + (dr - db) * fetch(r1, g1, b0) + db * c111;
        } else if (dg >= db) {
            v = (1.0f - dg) * c000 + (dg - db) * fetch(r0, g1, b0)
              + (db - dr) * fetch(r0, g1, b1) + dr * c111;
        } else {
            v = (1.0f - db) * c000 + (db - dg) * fetch(r0, g0, b1)
              + (dg - dr) * fetch(r0, g1, b1) + dr * c111;
        }
    }
    return max(v * hdr_scale, float3(0.0f));
}
"""

_ACTINIC_LUT3D_KERNEL_BODY = """
uint idx4 = thread_position_in_grid.x;
uint n_pixels = uint(lut_params[0]);
uint L = uint(lut_params[1]);
uint n_quads = n_pixels >> 2u;

float max_L = float(L - 1u);
uint stride_g = L * 3u;
uint stride_r = L * stride_g;

if (idx4 < n_quads) {
    const device float4* in4 = reinterpret_cast<const device float4*>(rgb_in);
    device float4* out4 = reinterpret_cast<device float4*>(actinic_out);
    uint vec_base = idx4 * 3u;

    float4 v0 = in4[vec_base + 0u];
    float4 v1 = in4[vec_base + 1u];
    float4 v2 = in4[vec_base + 2u];

    float3 e0 = eval_tetrahedral_actinic(v0.x, v0.y, v0.z, lut, L, max_L, stride_r, stride_g);
    float3 e1 = eval_tetrahedral_actinic(v0.w, v1.x, v1.y, lut, L, max_L, stride_r, stride_g);
    float3 e2 = eval_tetrahedral_actinic(v1.z, v1.w, v2.x, lut, L, max_L, stride_r, stride_g);
    float3 e3 = eval_tetrahedral_actinic(v2.y, v2.z, v2.w, lut, L, max_L, stride_r, stride_g);

    out4[vec_base + 0u] = float4(e0.x, e0.y, e0.z, e1.x);
    out4[vec_base + 1u] = float4(e1.y, e1.z, e2.x, e2.y);
    out4[vec_base + 2u] = float4(e2.z, e3.x, e3.y, e3.z);
    return;
}

if (idx4 == n_quads) {
    for (uint p = n_quads * 4u; p < n_pixels; ++p) {
        uint base3 = p * 3u;
        float3 e = eval_tetrahedral_actinic(
            rgb_in[base3], rgb_in[base3 + 1u], rgb_in[base3 + 2u],
            lut, L, max_L, stride_r, stride_g
        );
        actinic_out[base3 + 0u] = e.x;
        actinic_out[base3 + 1u] = e.y;
        actinic_out[base3 + 2u] = e.z;
    }
}
"""

_COMPILED_LUT3D_KERNEL = None
_COMPILED_ACTINIC_LUT3D_KERNEL = None
_ACTINIC_LUT_GPU_CACHE: dict[int, mx.array] = {}
_ACTINIC_PARAMS_CACHE: dict[tuple[int, int], mx.array] = {}
_STOCK_RUNTIME_CACHE: dict[str, tuple[FilmStock, SpectralTables, CalibratedCrystalParams]] = {}


def _get_actinic_lut3d_kernel():
    """Compile and cache the inline Metal 64^3 Jakob-Hanika spectral upsampling LUT kernel."""
    global _COMPILED_ACTINIC_LUT3D_KERNEL
    if _COMPILED_ACTINIC_LUT3D_KERNEL is None:
        _COMPILED_ACTINIC_LUT3D_KERNEL = mx.fast.metal_kernel(
            name="jakob_hanika_actinic_lut3d_vec4_kernel",
            input_names=["rgb_in", "lut", "lut_params"],
            output_names=["actinic_out"],
            header=_ACTINIC_LUT3D_KERNEL_HEADER,
            source=_ACTINIC_LUT3D_KERNEL_BODY,
        )
    return _COMPILED_ACTINIC_LUT3D_KERNEL


def _get_lut3d_kernel():
    """Compile and cache the inline Metal trilinear 3D spectral LUT interpolation kernel."""
    global _COMPILED_LUT3D_KERNEL
    if _COMPILED_LUT3D_KERNEL is None:
        _COMPILED_LUT3D_KERNEL = mx.fast.metal_kernel(
            name="beer_lambert_lut3d_kernel",
            input_names=["cmy_in", "lut", "max_density_inv", "lut_params"],
            output_names=["rgb_out"],
            source=_LUT3D_KERNEL_BODY,
        )
    return _COMPILED_LUT3D_KERNEL


@dataclass(frozen=True)
class DevelopConfig:
    """User-configurable physical exposure and rendering settings for a development run."""

    stock_name: str = "provia_100f"
    film_format: str = "35mm"
    ev_compensation: float = 0.0
    auto_exposure: bool = False
    wb_mode: WhiteBalanceMode = "as-shot"
    honor_fuji_dr: bool = True
    samples_per_pixel: int = 12
    max_dimension: int | None = None
    seed: int = 20261215
    render_microscope: bool = False
    microscope_center_xy: tuple[float, float] = (0.5, 0.5)
    microscope_size_px: int = 512
    microscope_pitch_um: float = 0.14


@dataclass(frozen=True)
class DevelopResult:
    """Outputs and diagnostic timing/physical metrics from developing one frame."""

    stock: FilmStock
    srgb_encoded: np.ndarray
    linear_display_rgb: np.ndarray
    cmy_optical_density: np.ndarray
    microscope_srgb: np.ndarray | None
    pixel_pitch_um: float
    estimated_crystals_frame: int
    elapsed_seconds: float


def get_prepared_stock(
    stock_name_or_path: str | Path,
) -> tuple[FilmStock, SpectralTables, CalibratedCrystalParams]:
    """Load, spectrally pre-integrate, and sensitometrically calibrate a film stock (cached)."""
    key = str(stock_name_or_path)
    if key not in _STOCK_RUNTIME_CACHE:
        stock = load_stock(stock_name_or_path)
        tables = build_spectral_tables(stock, lut_size=64)
        calibrated = calibrate_stock_crystals(stock)
        _STOCK_RUNTIME_CACHE[key] = (stock, tables, calibrated)
    return _STOCK_RUNTIME_CACHE[key]


def linear_to_srgb(linear_rgb: np.ndarray) -> np.ndarray:
    """Encode linear D65 sRGB light into IEC 61966-2-1 display sRGB [0, 1]."""
    out = np.clip(linear_rgb, 0.0, 1.0).astype(np.float32, copy=True)
    hi = out > np.float32(0.0031308)
    out[~hi] *= np.float32(12.92)
    out[hi] = np.float32(1.055) * np.power(out[hi], np.float32(1.0 / 2.4)) - np.float32(0.055)
    return out


def apply_actinic_spectral_lut(
    linear_srgb: mx.array | np.ndarray,
    tables: SpectralTables,
) -> mx.array:
    """Upsample linear D65 sRGB to 3-layer actinic exposure via the 64^3 Jakob-Hanika Metal LUT.

    Executes unbounded HDR tetrahedral 3D LUT interpolation in a single Metal dispatch for frames
    up to 67 MP (`< 3 ms` on 26.1 MP X-S20 frames on Apple M2 Pro), preserving exact neutral grays
    while capturing non-negative narrowband spectral metamerism.
    """
    kernel = _get_actinic_lut3d_kernel()
    rgb_mx = (
        mx.contiguous(linear_srgb)
        if isinstance(linear_srgb, mx.array)
        else mx.array(np.asarray(linear_srgb, dtype=np.float32))
    )
    h, w, _ = rgb_mx.shape
    lut_size = int(tables.rgb_to_actinic_lut.shape[0])

    cache_key = id(tables)
    if cache_key not in _ACTINIC_LUT_GPU_CACHE:
        lut_arr = mx.array(tables.rgb_to_actinic_lut.reshape(-1))
        mx.eval(lut_arr)
        _ACTINIC_LUT_GPU_CACHE[cache_key] = lut_arr
        weakref.finalize(tables, _ACTINIC_LUT_GPU_CACHE.pop, cache_key, None)
    lut_mx = _ACTINIC_LUT_GPU_CACHE[cache_key]

    n_pixels = h * w
    max_single_dispatch = 67_108_864
    if n_pixels <= max_single_dispatch:
        p_key = (n_pixels, lut_size)
        if p_key not in _ACTINIC_PARAMS_CACHE:
            p_arr = mx.array(np.array([n_pixels, lut_size], dtype=np.int32))
            mx.eval(p_arr)
            _ACTINIC_PARAMS_CACHE[p_key] = p_arr
        params = _ACTINIC_PARAMS_CACHE[p_key]
        n_threads = (n_pixels >> 2) + (1 if (n_pixels & 3) else 0)
        (actinic_flat,) = kernel(
            inputs=[rgb_mx.reshape(-1), lut_mx, params],
            grid=(max(1, n_threads), 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_pixels * 3,)],
            output_dtypes=[mx.float32],
        )
        out = actinic_flat.reshape((h, w, 3))
        mx.eval(out)
        return out

    strip_rows = max(1, (max_single_dispatch // max(w, 1)) & ~3)
    strips: list[mx.array] = []
    for r0 in range(0, h, strip_rows):
        r1 = min(r0 + strip_rows, h)
        sh = r1 - r0
        spixels = sh * w
        params = mx.array(np.array([spixels, lut_size], dtype=np.int32))
        n_threads = (spixels >> 2) + (1 if (spixels & 3) else 0)
        (strip_flat,) = kernel(
            inputs=[mx.contiguous(rgb_mx[r0:r1]).reshape(-1), lut_mx, params],
            grid=(max(1, n_threads), 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(spixels * 3,)],
            output_dtypes=[mx.float32],
        )
        strip_out = strip_flat.reshape((sh, w, 3))
        mx.eval(strip_out)
        strips.append(strip_out)
    out = mx.concatenate(strips, axis=0)
    mx.eval(out)
    return out


def _apply_cmy_spectral_lut(
    cmy_density: mx.array, tables: SpectralTables, strip_rows: int = 2048
) -> mx.array:
    """Evaluate 36-band Beer-Lambert transmission and D55 lightbox colorimetry via 3D LUT."""
    kernel = _get_lut3d_kernel()
    h, w, _ = cmy_density.shape
    lut_size = tables.cmy_density_lut.shape[0]

    lut_mx = mx.array(tables.cmy_density_lut.reshape(-1))
    inv_max = mx.array(np.array([1.0 / tables.cmy_lut_max_density], dtype=np.float32))

    strips: list[mx.array] = []
    for r0 in range(0, h, strip_rows):
        r1 = min(r0 + strip_rows, h)
        sh = r1 - r0
        n_pixels = sh * w
        params = mx.array(np.array([n_pixels, lut_size], dtype=np.int32))
        (rgb_flat,) = kernel(
            inputs=[mx.contiguous(cmy_density[r0:r1]).reshape(-1), lut_mx, inv_max, params],
            grid=(n_pixels, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_pixels * 3,)],
            output_dtypes=[mx.float32],
        )
        strip_out = rgb_flat.reshape((sh, w, 3))
        mx.eval(strip_out)
        strips.append(strip_out)

    out = mx.concatenate(strips, axis=0) if len(strips) > 1 else strips[0]
    mx.eval(out)
    return out


def _sample_patch_nearest_bilinear(
    field: np.ndarray | mx.array,
    cx_norm: float,
    cy_norm: float,
    out_sz: int,
    span_px: float,
) -> np.ndarray:
    """Sample a continuous sub-region of an exposure or chemistry field for microscope zoom."""
    h, w = field.shape[:2]
    cx = np.clip(cx_norm, 0.0, 1.0) * (w - 1)
    cy = np.clip(cy_norm, 0.0, 1.0) * (h - 1)

    xs = np.clip(np.linspace(cx - 0.5 * span_px, cx + 0.5 * span_px, out_sz), 0.0, w - 1.001)
    ys = np.clip(np.linspace(cy - 0.5 * span_px, cy + 0.5 * span_px, out_sz), 0.0, h - 1.001)

    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    x_base, x_stop = int(x0.min()), int(x1.max()) + 1
    y_base, y_stop = int(y0.min()), int(y1.max()) + 1
    patch = np.asarray(field[y_base:y_stop, x_base:x_stop], dtype=np.float32)
    lx0, lx1 = x0 - x_base, x1 - x_base
    ly0, ly1 = y0 - y_base, y1 - y_base

    wx = (xs - x0).astype(np.float32)
    wy = (ys - y0).astype(np.float32)
    if patch.ndim == 3:
        wx = wx[None, :, None]
        wy = wy[:, None, None]
    else:
        wx = wx[None, :]
        wy = wy[:, None]

    top = (1.0 - wx) * patch[ly0][:, lx0] + wx * patch[ly0][:, lx1]
    bot = (1.0 - wx) * patch[ly1][:, lx0] + wx * patch[ly1][:, lx1]
    return ((1.0 - wy) * top + wy * bot).astype(np.float32)


def render_grain_microscope_patch(
    actinic_opt_np: np.ndarray | mx.array,
    dev_np: np.ndarray | mx.array,
    inh_np: np.ndarray | mx.array,
    stock: FilmStock,
    tables: SpectralTables,
    calibrated: CalibratedCrystalParams,
    image_pixel_pitch_um: float,
    center_xy: tuple[float, float] = (0.5, 0.5),
    size_px: int = 512,
    microscope_pitch_um: float = 0.14,
    seed: int = 20261215,
) -> np.ndarray:
    """Render a sub-micron optical Grain Microscope crop resolving individual CMY dye clouds."""
    h, w, _ = actinic_opt_np.shape
    patch_width_um = size_px * microscope_pitch_um
    span_image_px = patch_width_um / max(image_pixel_pitch_um, 1e-3)

    exp_sub = mx.array(
        _sample_patch_nearest_bilinear(
            actinic_opt_np, center_xy[0], center_xy[1], size_px, span_image_px
        )
    )
    dev_sub = mx.array(
        _sample_patch_nearest_bilinear(dev_np, center_xy[0], center_xy[1], size_px, span_image_px)
    )
    inh_sub = mx.array(
        _sample_patch_nearest_bilinear(inh_np, center_xy[0], center_xy[1], size_px, span_image_px)
    )

    origin_x_um = max(0.0, center_xy[0] * w * image_pixel_pitch_um - 0.5 * patch_width_um)
    origin_y_um = max(0.0, center_xy[1] * h * image_pixel_pitch_um - 0.5 * patch_width_um)

    cmy_micro = simulate_crystals_and_dye_clouds(
        actinic_exposure=exp_sub,
        dev_activity=dev_sub,
        iodide_inhibition=inh_sub,
        stock=stock,
        calibrated=calibrated,
        origin_x_um=origin_x_um,
        origin_y_um=origin_y_um,
        pixel_pitch_um=microscope_pitch_um,
        samples_per_pixel=4,
        seed=seed,
    )
    lin_rgb = _apply_cmy_spectral_lut(cmy_micro, tables)
    lin_rgb_np = np.array(lin_rgb, dtype=np.float32, copy=True)
    del exp_sub, dev_sub, inh_sub, cmy_micro, lin_rgb
    mx.clear_cache()
    return linear_to_srgb(lin_rgb_np)


def develop_linear_rgb(linear_srgb: np.ndarray, config: DevelopConfig) -> DevelopResult:
    """Run the 6-stage physical E-6 silver-halide emulsion pipeline on a linear sRGB image."""
    t0 = time.perf_counter()
    stock, tables, calibrated = get_prepared_stock(config.stock_name)

    if config.film_format not in FILM_FORMATS_MM:
        valid = ", ".join(FILM_FORMATS_MM)
        raise ValueError(f"Unknown film_format '{config.film_format}'. Choose from: {valid}")

    h, w, _ = linear_srgb.shape
    film_long_mm, _ = FILM_FORMATS_MM[config.film_format]
    long_px = max(h, w)
    pixel_pitch_um = (film_long_mm * 1000.0) / float(long_px)

    # Stage 1: Spectral sensitization (linear D65 sRGB -> 64^3 Jakob & Hanika 2019 36-band LUT)
    actinic_0 = apply_actinic_spectral_lut(linear_srgb, tables)

    # Stage 2: Intra-emulsion Mie turbidity MTF & film-base halation via tiled 2D GPU FFT
    actinic_opt = apply_emulsion_optics(actinic_0, stock.optics, pixel_pitch_um=pixel_pitch_um)
    mx.eval(actinic_opt)
    del actinic_0
    mx.clear_cache()

    # Stage 4: E-6 First-Developer 2D reaction-diffusion & cross-layer iodide inhibition
    dev_act, iodide_inh = solve_e6_first_developer_chemistry(
        actinic_opt,
        stock=stock,
        base_sensitivities_rgb=calibrated.base_sensitivities_rgb,
        pixel_pitch_um=pixel_pitch_um,
    )
    mx.eval(dev_act, iodide_inh)
    mx.clear_cache()

    micro_np = None
    if config.render_microscope:
        micro_np = render_grain_microscope_patch(
            actinic_opt_np=actinic_opt,
            dev_np=dev_act,
            inh_np=iodide_inh,
            stock=stock,
            tables=tables,
            calibrated=calibrated,
            image_pixel_pitch_um=pixel_pitch_um,
            center_xy=config.microscope_center_xy,
            size_px=config.microscope_size_px,
            microscope_pitch_um=config.microscope_pitch_um,
            seed=config.seed,
        )

    # Stage 3 & 5: Procedural cellular Poisson AgBrI crystals + E-6 Gaussian CMY dye clouds
    cmy_density = simulate_crystals_and_dye_clouds(
        actinic_exposure=actinic_opt,
        dev_activity=dev_act,
        iodide_inhibition=iodide_inh,
        stock=stock,
        calibrated=calibrated,
        origin_x_um=0.0,
        origin_y_um=0.0,
        pixel_pitch_um=pixel_pitch_um,
        samples_per_pixel=config.samples_per_pixel,
        seed=config.seed,
    )
    del actinic_opt, dev_act, iodide_inh
    mx.clear_cache()

    # Stage 6: 36-band Beer-Lambert CMY + side-absorptions + D55 lightbox readout
    lin_display = _apply_cmy_spectral_lut(cmy_density, tables)
    lin_np = np.array(lin_display, dtype=np.float32, copy=True)
    del lin_display
    cmy_np = np.array(cmy_density, dtype=np.float32, copy=True)
    del cmy_density
    mx.clear_cache()
    srgb_np = linear_to_srgb(lin_np)

    frame_area_um2 = (w * pixel_pitch_um) * (h * pixel_pitch_um)
    crystals_per_cell = sum(layer.crystals_per_cell for layer in stock.crystals.layers_rgb)
    crystals_frame = int(
        round(frame_area_um2 / (stock.crystals.cell_size_um**2) * crystals_per_cell)
    )

    return DevelopResult(
        stock=stock,
        srgb_encoded=srgb_np,
        linear_display_rgb=lin_np,
        cmy_optical_density=cmy_np,
        microscope_srgb=micro_np,
        pixel_pitch_um=pixel_pitch_um,
        estimated_crystals_frame=crystals_frame,
        elapsed_seconds=time.perf_counter() - t0,
    )


def save_developed_outputs(
    result: DevelopResult,
    output_dir: Path,
    stem: str,
    save_tiff16: bool = True,
    save_jpeg: bool = True,
) -> list[Path]:
    """Write 16-bit sRGB TIFF, high-quality sRGB JPEG, and optional Grain Microscope PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    base = f"{stem}_{result.stock.key}"

    if save_tiff16:
        tiff_path = output_dir / f"{base}.tif"
        uint16_rgb = np.round(np.clip(result.srgb_encoded, 0.0, 1.0) * 65535.0).astype(np.uint16)
        tifffile.imwrite(tiff_path, uint16_rgb, photometric="rgb", compression="deflate")
        written.append(tiff_path)

    if save_jpeg:
        jpg_path = output_dir / f"{base}.jpg"
        uint8_rgb = np.round(np.clip(result.srgb_encoded, 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(uint8_rgb, mode="RGB").save(jpg_path, quality=96, subsampling=0)
        written.append(jpg_path)

    if result.microscope_srgb is not None:
        micro_path = output_dir / f"{base}_microscope.png"
        micro_u8 = np.round(np.clip(result.microscope_srgb, 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(micro_u8, mode="RGB").save(micro_path)
        written.append(micro_path)

    return written


def develop_file(
    input_path: str | Path,
    output_dir: str | Path,
    config: DevelopConfig,
    save_tiff16: bool = True,
    save_jpeg: bool = True,
) -> tuple[DevelopResult, list[Path]]:
    """Load a camera RAW (.RAF) or image, develop through E-6 crystal physics, and save outputs."""
    scene = load_linear_scene(
        input_path,
        ev_compensation=config.ev_compensation,
        wb_mode=config.wb_mode,
        auto_exposure=config.auto_exposure,
        max_dimension=config.max_dimension,
        honor_fuji_dr=config.honor_fuji_dr,
    )
    result = develop_linear_rgb(scene.linear_srgb, config=config)
    saved = save_developed_outputs(
        result,
        output_dir=Path(output_dir),
        stem=scene.source_path.stem,
        save_tiff16=save_tiff16,
        save_jpeg=save_jpeg,
    )
    return result, saved
