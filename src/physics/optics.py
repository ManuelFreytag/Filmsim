"""Stage 2 intra-emulsion optical transport (Mie turbidity MTF and halation) on MLX GPU."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
from scipy.fft import next_fast_len

from src.utils.stocks import OpticsSpec

_MAX_FFT_TILE_DIM = 2048
_SPECULAR_CLIP_START_FRACTION = 0.85
# Radiometric reference luminance (ISO 2720 EV100) for a practical bare bulb / neon emitter
# (~360 cd/m^2). When a camera sensor clips at `scene_clip_ev100 < _SPECULAR_EMITTER_EV100`
# (e.g. night street scenes at EV_clip ~= 5.0), the missing specular headroom above sensor
# saturation is approximately `2 ** (_SPECULAR_EMITTER_EV100 - scene_clip_ev100)`, capped at
# the stock's `optics.specular_halation_boost`. In bright daylight (EV_clip >= 11.5) or blown
# overcast skies (EV_clip ~= 11.1), this automatically scales down toward 1.0x without spatial
# or color heuristics.
SPECULAR_EMITTER_EV100 = 11.5


def resolve_specular_halation_boost(
    optics: OpticsSpec,
    *,
    sensor_clip_ceiling: float | None,
    scene_clip_ev100: float | None = None,
    specular_halation_boost: float | None = None,
) -> float:
    """Resolve the active red-only specular halation boost multiplier for a frame.

    Rules:
    - If `specular_halation_boost` is explicitly provided (e.g. CLI `--specular-halation`),
      validates `>= 1.0` and honors it directly (even when `scene_clip_ev100` is bright).
    - Otherwise starts from the stock's declarative `optics.specular_halation_boost` (e.g. `8.0`
      on remjet-off `eterna_500t`, `1.0` on AHU stocks).
    - Returns `1.0` (disabled) when `sensor_clip_ceiling` is absent/non-positive (synthetic HDR
      targets, benchmarks, or non-RAW images).
    - When capture-time `scene_clip_ev100` is known from EXIF (`EV100 + log2(raw_ceil / 0.18)`),
      attenuates the automatic boost radiometrically as `clamp(2^(11.5 - EV_clip), 1.0, max)`
      so night bulbs keep full `8.0x` recovery while blown daylight overcast skies stay subtle.
    """
    if specular_halation_boost is not None:
        explicit = float(specular_halation_boost)
        if explicit < 1.0:
            raise ValueError(f"specular_halation_boost must be >= 1.0, got {explicit}")
        if sensor_clip_ceiling is None or sensor_clip_ceiling <= 0.0:
            return 1.0
        return explicit

    max_boost = float(optics.specular_halation_boost)
    if max_boost < 1.0:
        raise ValueError(f"optics.specular_halation_boost must be >= 1.0, got {max_boost}")
    if max_boost <= 1.0 or sensor_clip_ceiling is None or sensor_clip_ceiling <= 0.0:
        return 1.0
    if scene_clip_ev100 is None or not math.isfinite(scene_clip_ev100):
        return max_boost
    radiometric_headroom = 2.0 ** (SPECULAR_EMITTER_EV100 - float(scene_clip_ev100))
    return float(min(max_boost, max(1.0, radiometric_headroom)))


def _reflect_indices(*, start: int, length: int, size: int) -> np.ndarray:
    """Generate 1D reflect-padded source indices in `[0, size)` without full-frame copies."""
    if size <= 1:
        return np.zeros(length, dtype=np.int32)
    idx = np.arange(start, start + length, dtype=np.int32)
    period = 2 * (size - 1)
    folded = np.mod(idx, period)
    return np.where(folded < size, folded, period - folded).astype(np.int32)


def _build_otf(
    *,
    padded_height: int,
    padded_width: int,
    optics: OpticsSpec,
    pixel_pitch_um: float,
    n_channels: int = 3,
) -> tuple[mx.array, mx.array]:
    """Build the N-channel 2D real-FFT OTF and red-channel base-halation OTF."""
    fy = np.fft.fftfreq(padded_height, d=pixel_pitch_um).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(padded_width, d=pixel_pitch_um).astype(np.float32)[None, :]
    f2 = fx * fx + fy * fy

    two_pi_sq = 2.0 * (math.pi**2)
    four_pi_sq = 4.0 * (math.pi**2)
    sigmas_um, radii_um, strengths = optics.layer_params(n_channels)

    otf_channels = []
    red_hal_otf: np.ndarray | None = None
    for channel in range(n_channels):
        sigma_um = sigmas_um[channel]
        r_hal_um = radii_um[channel]
        alpha = strengths[channel]

        mtf_otf = np.exp(-two_pi_sq * (sigma_um**2) * f2)
        hal_otf = np.power(1.0 + four_pi_sq * (r_hal_um**2) * f2, -1.5)
        if channel == 0:
            red_hal_otf = (alpha * hal_otf).astype(np.float32)
        # Normalize energy so uniform white exposure remains 1.0 (energy-conserving scatter)
        combined = ((1.0 - alpha) * mtf_otf + alpha * hal_otf).astype(np.float32)
        otf_channels.append(combined)

    assert red_hal_otf is not None
    return mx.array(np.stack(otf_channels, axis=-1)), mx.array(red_hal_otf)


def _build_specular_red_excess(
    actinic_exposure: mx.array,
    *,
    sensor_clip_ceiling: float | None,
    specular_boost: float,
) -> mx.array | None:
    """Return extra red halation flux on near-clipped RAW pixels, or `None` when inactive.

    Smoothly ramps from `0` at `85%` of `sensor_clip_ceiling` to `(specular_boost - 1) * R`
    at `100%`, leaving unclipped midtones, walls, and HDR synthetic targets untouched.
    """
    if specular_boost <= 1.0 or sensor_clip_ceiling is None or sensor_clip_ceiling <= 0.0:
        return None
    thresh = _SPECULAR_CLIP_START_FRACTION * float(sensor_clip_ceiling)
    peak = mx.max(actinic_exposure[:, :, :3], axis=-1)
    if not bool(mx.any(peak > thresh).item()):
        return None
    span = max(float(sensor_clip_ceiling) - thresh, 1e-6)
    t = mx.clip((peak - thresh) / span, 0.0, 1.0)
    weight = t * t * (3.0 - 2.0 * t)
    extra_red = actinic_exposure[:, :, 0] * (float(specular_boost) - 1.0) * weight
    mx.eval(extra_red)
    return extra_red


def apply_emulsion_optics(
    actinic_exposure: mx.array,
    optics: OpticsSpec,
    pixel_pitch_um: float,
    *,
    sensor_clip_ceiling: float | None = None,
    scene_clip_ev100: float | None = None,
    specular_halation_boost: float | None = None,
) -> mx.array:
    """Convolve 3- or 4-layer actinic exposure with MTF scatter and halation via tiled 2D FFT.

    In Fourier space (cycles/um), narrow-angle Mie turbidity inside gelatin follows a Gaussian
    OTF `exp(-2 * pi^2 * sigma_um^2 * f^2)`, while wide-angle diffuse reflection from the film
    base (exponential radial decay `exp(-r / r_hal)` in 2D space) has the exact analytical 2D
    Hankel/Fourier transform `(1 + (2 * pi * r_hal * f)^2)^(-3/2)`.

    When `sensor_clip_ceiling` is supplied (camera RAWs) and the resolved specular boost exceeds
    `1.0`, adds an extra red-channel base-reflection halation pass solely from pixels above 85%
    of `sensor_clip_ceiling`. When capture-time `scene_clip_ev100` is also present from EXIF,
    the automatic boost scales radiometrically via `2 ** (SPECULAR_EMITTER_EV100 - EV_clip)` so
    clipped night bulbs bloom like unclipped filaments while blown daylight overcast skies stay
    subtle and midtones/green/blue sharpness remain untouched.

    Uses overlap-save tiling with `{2, 3, 5}`-smooth FFT lengths `<= 2048` so MLX executes
    native Metal Stockham FFTs rather than falling back to multi-gigabyte Bluestein chirp-Z
    buffers when frame dimensions exceed 4096.
    """
    height, width, n_channels = actinic_exposure.shape
    effective_boost = resolve_specular_halation_boost(
        optics,
        sensor_clip_ceiling=sensor_clip_ceiling,
        scene_clip_ev100=scene_clip_ev100,
        specular_halation_boost=specular_halation_boost,
    )
    extra_red = _build_specular_red_excess(
        actinic_exposure,
        sensor_clip_ceiling=sensor_clip_ceiling,
        specular_boost=effective_boost,
    )

    _, active_radii, _ = optics.layer_params(n_channels)
    max_hal_px = max(active_radii) / max(pixel_pitch_um, 1e-3)
    halo = int(min(384, max(32, round(max_hal_px * 4.5))))
    core_step = _MAX_FFT_TILE_DIM - 2 * halo

    otf_cache: dict[tuple[int, int], tuple[mx.array, mx.array]] = {}
    out_rows: list[mx.array] = []

    for y0 in range(0, height, core_step):
        y1 = min(y0 + core_step, height)
        out_height = y1 - y0
        padded_height = next_fast_len(out_height + 2 * halo, real=True)
        ry = _reflect_indices(start=y0 - halo, length=padded_height, size=height)
        y_in_bounds = (y0 - halo >= 0) and (y0 - halo + padded_height <= height)

        row_tiles: list[mx.array] = []
        for x0 in range(0, width, core_step):
            x1 = min(x0 + core_step, width)
            out_width = x1 - x0
            padded_width = next_fast_len(out_width + 2 * halo, real=True)
            x_in_bounds = (x0 - halo >= 0) and (x0 - halo + padded_width <= width)

            if y_in_bounds and x_in_bounds:
                padded_tile = actinic_exposure[
                    y0 - halo : y0 - halo + padded_height,
                    x0 - halo : x0 - halo + padded_width,
                    :,
                ]
                extra_tile = (
                    extra_red[
                        y0 - halo : y0 - halo + padded_height,
                        x0 - halo : x0 - halo + padded_width,
                    ]
                    if extra_red is not None
                    else None
                )
            else:
                rx = _reflect_indices(start=x0 - halo, length=padded_width, size=width)
                y_min, y_max = int(ry.min()), int(ry.max()) + 1
                x_min, x_max = int(rx.min()), int(rx.max()) + 1
                sub = actinic_exposure[y_min:y_max, x_min:x_max, :]
                padded_tile = sub[mx.array(ry - y_min)][:, mx.array(rx - x_min), :]
                if extra_red is not None:
                    extra_sub = extra_red[y_min:y_max, x_min:x_max]
                    extra_tile = extra_sub[mx.array(ry - y_min)][:, mx.array(rx - x_min)]
                else:
                    extra_tile = None

            otf_key = (padded_height, padded_width)
            if otf_key not in otf_cache:
                otf_cache[otf_key] = _build_otf(
                    padded_height=padded_height,
                    padded_width=padded_width,
                    optics=optics,
                    pixel_pitch_um=pixel_pitch_um,
                    n_channels=n_channels,
                )
            otf_all, red_hal_otf = otf_cache[otf_key]

            spectrum = mx.fft.rfft2(padded_tile, axes=(0, 1))
            filtered = mx.fft.irfft2(
                spectrum * otf_all,
                s=(padded_height, padded_width),
                axes=(0, 1),
            )
            tile_out = mx.maximum(
                filtered[halo : halo + out_height, halo : halo + out_width, :], 0.0
            )
            if extra_tile is not None:
                extra_spec = mx.fft.rfft2(extra_tile, axes=(0, 1))
                extra_blur = mx.fft.irfft2(
                    extra_spec * red_hal_otf,
                    s=(padded_height, padded_width),
                    axes=(0, 1),
                )
                extra_crop = mx.maximum(
                    extra_blur[halo : halo + out_height, halo : halo + out_width], 0.0
                )
                red_boosted = tile_out[:, :, 0:1] + extra_crop[:, :, None]
                tile_out = mx.concatenate([red_boosted, tile_out[:, :, 1:]], axis=-1)
            mx.eval(tile_out)
            row_tiles.append(tile_out)

        row_out = mx.concatenate(row_tiles, axis=1) if len(row_tiles) > 1 else row_tiles[0]
        mx.eval(row_out)
        out_rows.append(row_out)

    result = mx.concatenate(out_rows, axis=0) if len(out_rows) > 1 else out_rows[0]
    mx.eval(result)
    return result
