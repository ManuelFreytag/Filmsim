"""Stage 5 CIE Lab constant-hue display gamut compression on Metal GPU."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
import numpy as np

from src.utils.colorimetry import (
    XYZ_D65_TO_DISPLAY_P3,
    XYZ_D65_TO_SRGB,
    OutputColorSpace,
    validate_output_color_space,
)

_SHADERS_DIR = Path(__file__).resolve().parents[1] / "shaders"
_MAX_SINGLE_DISPATCH_PIXELS = 67_108_864


@lru_cache(maxsize=2)
def get_gamut_matrix_mx(target_space: OutputColorSpace) -> mx.array:
    """Return the cached flat 3x3 float32 `XYZ -> target RGB` GPU matrix."""
    matrix = XYZ_D65_TO_SRGB if target_space == "srgb" else XYZ_D65_TO_DISPLAY_P3
    matrix_mx = mx.array(matrix.astype(np.float32).reshape(-1))
    mx.eval(matrix_mx)
    return matrix_mx


@lru_cache(maxsize=1)
def _get_gamut_map_kernel():
    """Load, compile, and cache the Metal CIE Lab constant-hue gamut compression kernel."""
    header = (_SHADERS_DIR / "readout_gamut_common.metal").read_text(encoding="utf-8")
    source = (_SHADERS_DIR / "readout_gamut.metal").read_text(encoding="utf-8")
    return mx.fast.metal_kernel(
        name="cielab_hue_preserving_gamut_map_kernel",
        input_names=["rgb_in", "xyz_to_tgt", "knee_param", "n_pixels_param"],
        output_names=["rgb_out"],
        header=header,
        source=source,
    )


def dispatch_rgb_pixels(
    array_mx: mx.array,
    *,
    launch_strip: Callable[[mx.array, int], mx.array],
    max_single_dispatch_pixels: int = _MAX_SINGLE_DISPATCH_PIXELS,
) -> mx.array:
    """Run a 1D-pixel Metal kernel over `(H, W, 3)` in one dispatch up to 67M pixels."""
    height, width, _ = array_mx.shape
    total_pixels = height * width
    if total_pixels <= max_single_dispatch_pixels:
        flat_out = launch_strip(mx.contiguous(array_mx).reshape(-1), total_pixels)
        result = flat_out.reshape((height, width, 3))
        mx.eval(result)
        return result

    strip_rows = max(1, (max_single_dispatch_pixels // max(width, 1)) & ~3)
    strips: list[mx.array] = []
    for row_start in range(0, height, strip_rows):
        row_end = min(row_start + strip_rows, height)
        strip_height = row_end - row_start
        n_pixels = strip_height * width
        chunk = array_mx[row_start:row_end]
        flat_out = launch_strip(mx.contiguous(chunk).reshape(-1), n_pixels)
        strip_out = flat_out.reshape((strip_height, width, 3))
        mx.eval(strip_out)
        strips.append(strip_out)
    result = mx.concatenate(strips, axis=0)
    mx.eval(result)
    return result


def gamut_map_linear_rgb(
    unclipped_linear_srgb: mx.array | np.ndarray,
    *,
    color_space: OutputColorSpace = "srgb",
    knee: float = 0.90,
) -> mx.array:
    """Smoothly gamut-map unclipped linear D65 sRGB into sRGB or Display P3 on Metal GPU.

    Preserves CIE photopic luminance `Y`, neutral grays, and CIE `L*a*b*` hue angle without hard
    channel clipping or hue twists.
    """
    target_space = validate_output_color_space(color_space)
    kernel = _get_gamut_map_kernel()
    rgb_mx = (
        mx.contiguous(unclipped_linear_srgb)
        if isinstance(unclipped_linear_srgb, mx.array)
        else mx.array(np.asarray(unclipped_linear_srgb, dtype=np.float32))
    )
    matrix_gpu = get_gamut_matrix_mx(target_space)
    knee_mx = mx.array(np.array([float(knee)], dtype=np.float32))

    def _launch(flat_in: mx.array, n_pixels: int) -> mx.array:
        n_param = mx.array(np.array([n_pixels], dtype=np.int32))
        (rgb_flat,) = kernel(
            inputs=[flat_in, matrix_gpu, knee_mx, n_param],
            grid=(n_pixels, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_pixels * 3,)],
            output_dtypes=[mx.float32],
        )
        return rgb_flat

    return dispatch_rgb_pixels(rgb_mx, launch_strip=_launch)
