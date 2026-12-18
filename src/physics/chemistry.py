"""Stage 3 E-6 First-Developer 2D reaction-diffusion and iodide inter-image inhibition on MLX."""

from __future__ import annotations

import math
from typing import Literal

import mlx.core as mx
import numpy as np

from src.utils.stocks import FilmStock

AgitationMode = Literal["rotary", "intermittent", "stand"]
VALID_AGITATION_MODES: tuple[AgitationMode, ...] = ("rotary", "intermittent", "stand")
MIN_PUSH_STOPS = -1.0
MAX_PUSH_STOPS = 2.0

# Physical E-6 First-Developer agitation regime multipliers:
# (agitation_rate_scale, exhaustion_strength_scale, diffusion_radius_scale)
_AGITATION_PROFILES: dict[AgitationMode, tuple[float, float, float]] = {
    "rotary": (1.00, 1.00, 1.00),
    "intermittent": (0.45, 1.35, 1.10),
    "stand": (0.06, 2.15, 1.25),
}


def validate_agitation_mode(agitation: str) -> AgitationMode:
    """Validate and return a canonical E-6 First-Developer agitation mode."""
    if agitation not in _AGITATION_PROFILES:
        valid = ", ".join(VALID_AGITATION_MODES)
        raise ValueError(f"Unknown agitation mode '{agitation}'. Choose from: {valid}")
    return agitation  # type: ignore[return-value]


def validate_push_stops(push_stops: float) -> float:
    """Validate E-6 First-Developer push/pull stops within [-1.0, +2.0]."""
    val = float(push_stops)
    if not math.isfinite(val) or val < MIN_PUSH_STOPS or val > MAX_PUSH_STOPS:
        raise ValueError(
            f"push_stops must lie in [{MIN_PUSH_STOPS:+.1f}, {MAX_PUSH_STOPS:+.1f}], got {val}"
        )
    return val


def _poisson_tail_cutoff(threshold: int) -> float:
    """Compute saturation cutoff mu above which P(N >= threshold) == 1 in float32."""
    t = max(1, int(threshold))
    return max(18.0, float(t) + 6.0 * math.sqrt(float(t)) + 6.0)


def _poisson_tail_mx(mu: mx.array, threshold: int) -> mx.array:
    """Evaluate exact T-photon latent-image probability P(N >= threshold) on MLX arrays."""
    t = max(1, int(threshold))
    mu_pos = mx.maximum(mu, 0.0)
    mu_cap = _poisson_tail_cutoff(t)
    mu_safe = mx.minimum(mu_pos, mu_cap)
    term = mx.ones_like(mu_safe)
    poly = mx.ones_like(mu_safe)
    for j in range(1, t):
        term = term * (mu_safe / float(j))
        poly = poly + term
    prob = mx.clip(1.0 - mx.exp(-mu_safe) * poly, 0.0, 1.0)
    return mx.where(mu_pos >= mu_cap, 1.0, prob)


def _poisson_tail_np(mu: np.ndarray, threshold: int) -> np.ndarray:
    """Evaluate exact T-photon latent-image probability P(N >= threshold) on NumPy arrays."""
    t = max(1, int(threshold))
    mu_pos = np.maximum(mu, 0.0)
    mu_cap = _poisson_tail_cutoff(t)
    mu_safe = np.minimum(mu_pos, mu_cap)
    term = np.ones_like(mu_safe, dtype=np.float64)
    poly = np.ones_like(mu_safe, dtype=np.float64)
    for j in range(1, t):
        term = term * (mu_safe / float(j))
        poly = poly + term
    prob = np.clip(1.0 - np.exp(-mu_safe) * poly, 0.0, 1.0)
    return np.where(mu_pos >= mu_cap, 1.0, prob)


def _expected_first_dev_fraction(
    actinic_exposure: mx.array,
    stock: FilmStock,
    base_sensitivities_rgb: tuple[float, float, float],
) -> mx.array:
    """Compute smooth analytical expected crystal reduction fraction in E-6 First Developer.

    Evaluates the T-photon Poisson latent-image threshold `P(N >= photon_threshold)` across the
    3 speed sub-layers (Slow, Medium, Fast) using each sub-layer's median crystal area.
    """
    sens_vec = mx.array(np.array(base_sensitivities_rgb, dtype=np.float32))[None, None, :]
    mean_areas = np.array(
        [np.pi * (layer.mean_radius_um**2) for layer in stock.crystals.layers_rgb],
        dtype=np.float32,
    )
    area_vec = mx.array(mean_areas)[None, None, :]
    threshold = stock.crystals.photon_threshold

    total_fraction = mx.zeros_like(actinic_exposure)
    for sub in stock.crystals.sublayers:
        sub_area = area_vec * float(sub.radius_factor**2)
        mu = mx.maximum(
            actinic_exposure * sens_vec * sub_area * float(sub.sensitivity_factor),
            0.0,
        )
        p_sub = _poisson_tail_mx(mu, threshold)
        total_fraction = total_fraction + float(sub.weight) * p_sub

    return total_fraction


def _downsample_2x(field: mx.array) -> mx.array:
    """Area-downsample a 2D/3D field by 2x for fast continuum PDE solving."""
    height, width = field.shape[0], field.shape[1]
    height_even, width_even = (height // 2) * 2, (width // 2) * 2
    if height_even < 8 or width_even < 8:
        return field
    trimmed = field[:height_even, :width_even]
    return 0.25 * (
        trimmed[0::2, 0::2] + trimmed[1::2, 0::2] + trimmed[0::2, 1::2] + trimmed[1::2, 1::2]
    )


def _upsample_bilinear(
    field: mx.array, target_height: int, target_width: int, strip_rows: int = 1024
) -> mx.array:
    """Smoothly upsample a continuum chemical field back to full image resolution in row strips."""
    src_height, src_width = field.shape[0], field.shape[1]
    if src_height == target_height and src_width == target_width:
        return field

    y_coords = np.linspace(0.0, src_height - 1.0, target_height, dtype=np.float32)
    x_coords = np.linspace(0.0, src_width - 1.0, target_width, dtype=np.float32)
    y0 = np.floor(y_coords).astype(np.int32)
    x0 = np.floor(x_coords).astype(np.int32)
    y1 = np.minimum(y0 + 1, src_height - 1)
    x1 = np.minimum(x0 + 1, src_width - 1)

    wy_all = y_coords - y0
    wx_np = (x_coords - x0).reshape(1, -1, 1) if field.ndim == 3 else (x_coords - x0)[None, :]
    wx = mx.array(wx_np)
    ix0, ix1 = mx.array(x0), mx.array(x1)

    strips: list[mx.array] = []
    for row_start in range(0, target_height, strip_rows):
        row_end = min(row_start + strip_rows, target_height)
        wy_slice = wy_all[row_start:row_end]
        wy = mx.array(wy_slice.reshape(-1, 1, 1) if field.ndim == 3 else wy_slice[:, None])
        row0 = field[mx.array(y0[row_start:row_end])]
        row1 = field[mx.array(y1[row_start:row_end])]
        top = (1.0 - wx) * row0[:, ix0] + wx * row0[:, ix1]
        bot = (1.0 - wx) * row1[:, ix0] + wx * row1[:, ix1]
        strip = (1.0 - wy) * top + wy * bot
        mx.eval(strip)
        strips.append(strip)

    out = mx.concatenate(strips, axis=0) if len(strips) > 1 else strips[0]
    mx.eval(out)
    return out


def _laplacian_reflect(grid: mx.array) -> mx.array:
    """Compute 5-point discrete 2D Laplacian with zero-flux Neumann (reflect) boundaries."""
    up = mx.concatenate([grid[0:1], grid[:-1]], axis=0)
    down = mx.concatenate([grid[1:], grid[-1:]], axis=0)
    left = mx.concatenate([grid[:, 0:1], grid[:, :-1]], axis=1)
    right = mx.concatenate([grid[:, 1:], grid[:, -1:]], axis=1)
    return (up + down + left + right) - 4.0 * grid


def _uniform_midgray_equilibrium(
    stock: FilmStock,
    base_sensitivities_rgb: tuple[float, float, float],
    midgray_exposure: float = 0.18,
    *,
    dev_time_factor: float = 1.0,
    exhaustion_scale: float = 1.0,
    agitation_scale: float = 1.0,
) -> tuple[float, np.ndarray, float]:
    """Integrate the 0D First-Developer ODE at uniform 18% gray for finite-time normalization.

    Matches the exact `diffusion_steps` and First-Dev bath horizon (`dev_time_factor`) of the 2D
    PDE so a spatially uniform 18% neutral gray patch (at pushed mid-gray) produces
    `dev_normalized == 1.0` and zero net inter-image inhibition, preserving crystal calibration
    and achromatic neutrality across all agitation and push/pull regimes.
    """
    chem = stock.chemistry
    mean_areas = np.array(
        [np.pi * (layer.mean_radius_um**2) for layer in stock.crystals.layers_rgb],
        dtype=np.float64,
    )
    sens_vec = np.array(base_sensitivities_rgb, dtype=np.float64)
    threshold = stock.crystals.photon_threshold
    demand = np.zeros(3, dtype=np.float64)
    for sub in stock.crystals.sublayers:
        mu = np.maximum(
            midgray_exposure
            * sens_vec
            * (mean_areas * (sub.radius_factor**2))
            * float(sub.sensitivity_factor),
            0.0,
        )
        demand += float(sub.weight) * _poisson_tail_np(mu, threshold)

    mean_demand_mid = float(np.mean(demand))
    if chem.diffusion_steps <= 0:
        return 1.0, np.zeros(3, dtype=np.float64), mean_demand_mid

    dt = float(dev_time_factor) / float(chem.diffusion_steps)
    exhaustion = float(chem.exhaustion_strength) * float(exhaustion_scale)
    agitation = float(chem.agitation_rate) * float(agitation_scale)
    iie_mat = np.array(chem.inter_image_matrix, dtype=np.float64).T

    dev = 1.0
    inh = np.zeros(3, dtype=np.float64)
    for _ in range(chem.diffusion_steps):
        active_rate = demand * (dev / (1.0 + inh))
        mean_rate = float(np.mean(active_rate))
        dev = float(
            np.clip(
                dev + dt * (-exhaustion * mean_rate + agitation * (1.0 - dev)),
                0.35,
                1.15,
            )
        )
        cross_release = active_rate @ iie_mat
        inh = np.maximum(inh + dt * (cross_release - 0.55 * inh), 0.0)

    return max(dev, 0.35), inh, mean_demand_mid


def solve_e6_first_developer_chemistry(
    actinic_exposure: mx.array,
    stock: FilmStock,
    base_sensitivities_rgb: tuple[float, float, float],
    pixel_pitch_um: float,
    push_stops: float = 0.0,
    agitation: AgitationMode = "rotary",
) -> tuple[mx.array, mx.array]:
    """Solve 2D E-6 First-Developer exhaustion and inter-layer iodide inhibition fields.

    Supports physical E-6 darkroom controls:
    - `push_stops` in `[-1.0, +2.0]`: modulates First-Developer immersion time, effective speed
      (`2**push_stops`), exhaustion horizon, and induction-period contrast steepening.
    - `agitation` in `{"rotary", "intermittent", "stand"}`: modulates bulk developer replenishment
      and boundary-layer exhaustion for subtle vs. pronounced Mackie-line border acutance while
      keeping uniform 18% neutral gray anchored at unity.

    Returns `(dev_activity, iodide_inhibition)` at full `(H, W)` resolution.
    """
    push = validate_push_stops(push_stops)
    agitation_mode = validate_agitation_mode(agitation)
    agitation_scale, exhaustion_scale, diffusion_scale = _AGITATION_PROFILES[agitation_mode]

    speed_mult = float(2.0**push)
    dev_time_factor = 1.0 + 0.38 * push

    height, width, _ = actinic_exposure.shape
    chem = stock.chemistry
    if chem.diffusion_steps <= 0:
        return (
            mx.full((height, width), speed_mult, dtype=mx.float32),
            mx.zeros((height, width, 3), dtype=mx.float32),
        )

    coarse_exp = _downsample_2x(actinic_exposure)
    coarse_height, coarse_width, _ = coarse_exp.shape
    coarse_pitch_um = pixel_pitch_um * (float(width) / float(coarse_width))

    effective_exp = coarse_exp * speed_mult if push != 0.0 else coarse_exp
    demand_rgb = _expected_first_dev_fraction(effective_exp, stock, base_sensitivities_rgb)
    mx.eval(demand_rgb)
    del coarse_exp, effective_exp

    # Dimensionless explicit diffusion coefficient (clamped <= 0.20 for strict 2D CFL stability)
    eff_diffusion_um = chem.developer_diffusion_um * diffusion_scale * math.sqrt(dev_time_factor)
    total_var_um2 = eff_diffusion_um**2
    kappa_per_step = min(
        0.20, total_var_um2 / max(chem.diffusion_steps * (coarse_pitch_um**2), 1.0)
    )
    dt = dev_time_factor / float(chem.diffusion_steps)

    dev = mx.ones((coarse_height, coarse_width), dtype=mx.float32)
    inh = mx.zeros((coarse_height, coarse_width, 3), dtype=mx.float32)
    iie_mat = mx.array(np.array(chem.inter_image_matrix, dtype=np.float32).T)  # (3_src, 3_dst)

    exhaustion = float(chem.exhaustion_strength) * exhaustion_scale
    agitation_rate = float(chem.agitation_rate) * agitation_scale

    for step in range(chem.diffusion_steps):
        # Active silver reduction rate in First Developer
        active_rate = demand_rgb * (dev[:, :, None] / (1.0 + inh))
        mean_rate = mx.mean(active_rate, axis=-1)

        lap_dev = _laplacian_reflect(dev)
        dev = (
            dev
            + kappa_per_step * lap_dev
            + dt * (-exhaustion * mean_rate + agitation_rate * (1.0 - dev))
        )
        dev = mx.clip(dev, 0.35, 1.15)

        # Cross-layer iodide release & diffusion
        cross_release = active_rate @ iie_mat
        lap_inh = _laplacian_reflect(inh)
        inh = inh + (0.8 * kappa_per_step) * lap_inh + dt * (cross_release - 0.55 * inh)
        inh = mx.maximum(inh, 0.0)
        if (step + 1) % 8 == 0:
            mx.eval(dev, inh)

    # Normalize developer activity against the exact finite-time 18% mid-gray ODE equilibrium so
    # calibrated mid-gray density stays invariant while preserving local Mackie-line contrast.
    mid_eq, inh_eq, mean_demand_mid = _uniform_midgray_equilibrium(
        stock,
        base_sensitivities_rgb,
        dev_time_factor=dev_time_factor,
        exhaustion_scale=exhaustion_scale,
        agitation_scale=agitation_scale,
    )
    dev_normalized = mx.clip(dev / mid_eq, 0.45, 1.35)

    # Push/pull First-Developer speed and induction-period contrast steepening (anchored at unity
    # at pushed 18% mid-gray so neutral gray speed tracks exact push_stops with zero color cast).
    if push != 0.0:
        mean_demand = mx.mean(demand_rgb, axis=-1)
        kinetics_gain = mx.exp((0.45 * push) * (mean_demand - mean_demand_mid))
        dev_out = dev_normalized * speed_mult * kinetics_gain
    else:
        dev_out = dev_normalized

    # Subtract neutral-balanced inter-image inhibition weighted by the 0D mid-gray inhibitor
    # profile so achromatic grays experience zero net color cast while saturated colors trigger IIE.
    mean_inh_eq = float(np.mean(inh_eq))
    if mean_inh_eq > 1e-6:
        neutral_profile = mx.array((inh_eq / mean_inh_eq).astype(np.float32)[None, None, :])
    else:
        neutral_profile = mx.ones((1, 1, 3), dtype=mx.float32)
    mean_inh = mx.mean(inh, axis=-1, keepdims=True)
    differential_inh = mx.maximum(inh - mean_inh * neutral_profile, 0.0)
    mx.eval(dev_out, differential_inh)
    del demand_rgb, dev, inh, dev_normalized

    full_dev = _upsample_bilinear(dev_out, height, width)
    del dev_out
    full_inh = _upsample_bilinear(differential_inh, height, width)
    del differential_inh
    return full_dev, full_inh
