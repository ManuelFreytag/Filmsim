"""Stage 2 intra-emulsion optical transport (Mie turbidity MTF and halation) on MLX GPU."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
from scipy.fft import next_fast_len

from src.utils.stocks import OpticsSpec

_MAX_FFT_TILE_DIM = 2048


def _reflect_indices(start: int, length: int, size: int) -> np.ndarray:
    """Generate 1D reflect-padded source indices in `[0, size)` without full-frame copies."""
    if size <= 1:
        return np.zeros(length, dtype=np.int32)
    idx = np.arange(start, start + length, dtype=np.int32)
    period = 2 * (size - 1)
    folded = np.mod(idx, period)
    return np.where(folded < size, folded, period - folded).astype(np.int32)


def _build_otf(ph: int, pw: int, optics: OpticsSpec, pixel_pitch_um: float) -> mx.array:
    """Build the 3-channel 2D real-FFT optical transfer function (Mie MTF + base halation)."""
    fy = np.fft.fftfreq(ph, d=pixel_pitch_um).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(pw, d=pixel_pitch_um).astype(np.float32)[None, :]
    f2 = fx * fx + fy * fy

    two_pi_sq = 2.0 * (math.pi**2)
    four_pi_sq = 4.0 * (math.pi**2)

    otf_channels = []
    for ch in range(3):
        sigma_um = optics.mtf_sigma_um[ch]
        r_hal_um = optics.halation_radius_um[ch]
        alpha = optics.halation_strength[ch]

        mtf_otf = np.exp(-two_pi_sq * (sigma_um**2) * f2)
        hal_otf = np.power(1.0 + four_pi_sq * (r_hal_um**2) * f2, -1.5)
        # Normalize energy so uniform white exposure remains 1.0 (energy-conserving scatter)
        combined = ((1.0 - alpha) * mtf_otf + alpha * hal_otf).astype(np.float32)
        otf_channels.append(combined)

    return mx.array(np.stack(otf_channels, axis=-1))


def apply_emulsion_optics(
    actinic_exposure: mx.array,
    optics: OpticsSpec,
    pixel_pitch_um: float,
) -> mx.array:
    """Convolve 3-layer actinic exposure with MTF scatter and film-base halation via tiled 2D FFT.

    In Fourier space (cycles/um), narrow-angle Mie turbidity inside gelatin follows a Gaussian
    OTF `exp(-2 * pi^2 * sigma_um^2 * f^2)`, while wide-angle diffuse reflection from the film
    base (exponential radial decay `exp(-r / r_hal)` in 2D space) has the exact analytical 2D
    Hankel/Fourier transform `(1 + (2 * pi * r_hal * f)^2)^(-3/2)`.

    Uses overlap-save tiling with `{2, 3, 5}`-smooth FFT lengths `<= 2048` so MLX executes
    native Metal Stockham FFTs rather than falling back to multi-gigabyte Bluestein chirp-Z
    buffers when frame dimensions exceed 4096.
    """
    h, w, _ = actinic_exposure.shape

    max_hal_px = max(optics.halation_radius_um) / max(pixel_pitch_um, 1e-3)
    halo = int(min(256, max(32, round(max_hal_px * 4.5))))
    core_step = _MAX_FFT_TILE_DIM - 2 * halo

    otf_cache: dict[tuple[int, int], mx.array] = {}
    out_rows: list[mx.array] = []

    for y0 in range(0, h, core_step):
        y1 = min(y0 + core_step, h)
        out_h = y1 - y0
        ph = next_fast_len(out_h + 2 * halo, real=True)
        ry = _reflect_indices(y0 - halo, ph, h)
        y_in_bounds = (y0 - halo >= 0) and (y0 - halo + ph <= h)

        row_tiles: list[mx.array] = []
        for x0 in range(0, w, core_step):
            x1 = min(x0 + core_step, w)
            out_w = x1 - x0
            pw = next_fast_len(out_w + 2 * halo, real=True)
            x_in_bounds = (x0 - halo >= 0) and (x0 - halo + pw <= w)

            if y_in_bounds and x_in_bounds:
                padded_tile = actinic_exposure[
                    y0 - halo : y0 - halo + ph,
                    x0 - halo : x0 - halo + pw,
                    :,
                ]
            else:
                rx = _reflect_indices(x0 - halo, pw, w)
                y_min, y_max = int(ry.min()), int(ry.max()) + 1
                x_min, x_max = int(rx.min()), int(rx.max()) + 1
                sub = actinic_exposure[y_min:y_max, x_min:x_max, :]
                padded_tile = sub[mx.array(ry - y_min)][:, mx.array(rx - x_min), :]

            otf_key = (ph, pw)
            if otf_key not in otf_cache:
                otf_cache[otf_key] = _build_otf(ph, pw, optics, pixel_pitch_um)

            spectrum = mx.fft.rfft2(padded_tile, axes=(0, 1))
            filtered = mx.fft.irfft2(spectrum * otf_cache[otf_key], s=(ph, pw), axes=(0, 1))
            tile_out = mx.maximum(filtered[halo : halo + out_h, halo : halo + out_w, :], 0.0)
            mx.eval(tile_out)
            row_tiles.append(tile_out)

        row_out = mx.concatenate(row_tiles, axis=1) if len(row_tiles) > 1 else row_tiles[0]
        mx.eval(row_out)
        out_rows.append(row_out)

    result = mx.concatenate(out_rows, axis=0) if len(out_rows) > 1 else out_rows[0]
    mx.eval(result)
    return result
