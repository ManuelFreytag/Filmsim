"""Stage 2 intra-emulsion optical transport (Mie turbidity MTF and halation) on MLX GPU."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from filmsim.stocks import OpticsSpec


def apply_emulsion_optics(
    actinic_exposure: mx.array,
    optics: OpticsSpec,
    pixel_pitch_um: float,
) -> mx.array:
    """Convolve 3-layer actinic exposure with MTF scatter and film-base halation via 2D FFT.

    In Fourier space (cycles/um), narrow-angle Mie turbidity inside gelatin follows a Gaussian
    OTF `exp(-2 * pi^2 * sigma_um^2 * f^2)`, while wide-angle diffuse reflection from the film
    base (exponential radial decay `exp(-r / r_hal)` in 2D space) has the exact analytical 2D
    Hankel/Fourier transform `(1 + (2 * pi * r_hal * f)^2)^(-3/2)`. Reflect-padding prevents
    wrap-around artifacts from bright highlights near image borders.
    """
    h, w, _ = actinic_exposure.shape

    max_hal_px = max(optics.halation_radius_um) / max(pixel_pitch_um, 1e-3)
    pad = int(min(max(32, round(max_hal_px * 1.5)), min(h, w) - 1))

    # Reflect-pad spatial borders before 2D FFT: [H, W, 3] -> [H + 2*pad, W + 2*pad, 3]
    top = actinic_exposure[1 : pad + 1, :, :][::-1, :, :]
    bottom = actinic_exposure[h - pad - 1 : h - 1, :, :][::-1, :, :]
    padded_y = mx.concatenate([top, actinic_exposure, bottom], axis=0)

    left = padded_y[:, 1 : pad + 1, :][:, ::-1, :]
    right = padded_y[:, w - pad - 1 : w - 1, :][:, ::-1, :]
    padded = mx.concatenate([left, padded_y, right], axis=1)

    ph, pw, _ = padded.shape

    # Spatial frequencies in cycles per micrometer
    fy = np.fft.fftfreq(ph, d=pixel_pitch_um).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(pw, d=pixel_pitch_um).astype(np.float32)[None, :]
    f2 = fx * fx + fy * fy  # (ph, pw//2 + 1)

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

    otf = mx.array(np.stack(otf_channels, axis=-1))  # (ph, pw//2 + 1, 3)

    spectrum = mx.fft.rfft2(padded, axes=(0, 1))
    filtered = mx.fft.irfft2(spectrum * otf, s=(ph, pw), axes=(0, 1))
    cropped = filtered[pad : pad + h, pad : pad + w, :]
    return mx.maximum(cropped, 0.0)
