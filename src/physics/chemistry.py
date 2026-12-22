"""Stage 3 E-6 First-Developer 2D reaction-diffusion and iodide inter-image inhibition on MLX."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal

import mlx.core as mx
import numpy as np
from scipy.special import ive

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
    """Area-downsample a 2D/3D field by 2x, edge-padding odd dimensions to keep pitch isotropic."""
    height, width = field.shape[0], field.shape[1]
    if height % 2 == 1:
        field = mx.concatenate([field, field[-1:]], axis=0)
    if width % 2 == 1:
        field = mx.concatenate([field, field[:, -1:]], axis=1)
    return 0.25 * (field[0::2, 0::2] + field[1::2, 0::2] + field[0::2, 1::2] + field[1::2, 1::2])


def _downsample_for_diffusion(
    field: mx.array, pixel_pitch_um: float, eff_diffusion_um: float
) -> tuple[mx.array, float, int]:
    """Adaptively power-of-2 downsample a field for continuum PDE solving.

    Targets `coarse_pitch_um <= eff_diffusion_um / 4.0` while keeping `min(H, W) >= 32` so
    diffusion stays resolved without unnecessary fine-grid cost. Returns `(coarse, pitch, stride)`.
    """
    if eff_diffusion_um <= 0.0:
        return field, pixel_pitch_um, 1

    max_coarse_pitch_um = eff_diffusion_um / 4.0
    coarse = field
    coarse_pitch_um = float(pixel_pitch_um)
    stride = 1
    while (
        min(coarse.shape[0], coarse.shape[1]) >= 32
        and (2.0 * coarse_pitch_um) <= max_coarse_pitch_um
    ):
        coarse = _downsample_2x(coarse)
        coarse_pitch_um *= 2.0
        stride *= 2
    return coarse, coarse_pitch_um, stride


def _upsample_bilinear(
    field: mx.array,
    target_height: int,
    target_width: int,
    *,
    stride: int = 1,
    strip_rows: int = 1024,
) -> mx.array:
    """Smoothly upsample a continuum chemical field back to full image resolution in row strips."""
    src_height, src_width = field.shape[0], field.shape[1]
    if src_height == target_height and src_width == target_width:
        return field

    scale = float(max(1, stride))
    y_coords = np.clip(
        (np.arange(target_height, dtype=np.float32) + 0.5) / scale - 0.5,
        0.0,
        float(src_height - 1),
    )
    x_coords = np.clip(
        (np.arange(target_width, dtype=np.float32) + 0.5) / scale - 0.5,
        0.0,
        float(src_width - 1),
    )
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


def _discrete_gaussian_kernel_1d(sigma_px: float) -> np.ndarray:
    """Build Lindeberg's exact 1D discrete Gaussian kernel `exp(-t) * I_|k|(t)` with `t = sigma^2`.

    Preserves exact discrete variance `sigma_px**2`, strict positivity, and the semigroup property
    across all pixel scales without any CFL stability limit or small-sigma sampling bias.
    """
    if sigma_px <= 1e-6:
        return np.array([1.0], dtype=np.float32)
    radius = max(1, int(math.ceil(3.5 * sigma_px + 0.5)))
    offsets = np.arange(-radius, radius + 1, dtype=np.int64)
    weights = ive(np.abs(offsets), sigma_px * sigma_px)
    return (weights / np.sum(weights)).astype(np.float32)


def _neumann_pad_indices(size: int, pad: int) -> np.ndarray:
    """Compute half-sample symmetric (zero-flux Neumann) reflection indices for arbitrary pad."""
    idx = np.arange(-pad, size + pad, dtype=np.int32)
    period = 2 * size
    folded = np.mod(idx, period)
    return np.where(folded < size, folded, period - 1 - folded).astype(np.int32)


def _convolve_1d_neumann(
    grid: mx.array,
    weights: mx.array,
    radius: int,
    axis: int,
    take_indices: mx.array | None = None,
) -> mx.array:
    """Apply a symmetric 1D kernel along `axis` (0 or 1) with zero-flux Neumann boundaries."""
    if radius == 0:
        return grid

    size = grid.shape[axis]
    if take_indices is not None:
        padded = mx.take(grid, take_indices, axis=axis)
    elif axis == 0:
        padded = mx.concatenate([grid[:radius][::-1], grid, grid[-radius:][::-1]], axis=0)
    else:
        padded = mx.concatenate(
            [grid[:, :radius][:, ::-1], grid, grid[:, -radius:][:, ::-1]],
            axis=1,
        )

    if axis == 0:
        acc = weights[radius] * padded[radius : radius + size]
        for k in range(1, radius + 1):
            acc = acc + weights[radius - k] * (
                padded[radius - k : radius - k + size] + padded[radius + k : radius + k + size]
            )
        return acc

    acc = weights[radius] * padded[:, radius : radius + size]
    for k in range(1, radius + 1):
        acc = acc + weights[radius - k] * (
            padded[:, radius - k : radius - k + size] + padded[:, radius + k : radius + k + size]
        )
    return acc


def _diffuse_field_2d(
    grid: mx.array,
    weights: mx.array,
    radius: int,
    n_passes: int = 1,
    idx_y: mx.array | None = None,
    idx_x: mx.array | None = None,
    collapse_to_mean: bool = False,
) -> mx.array:
    """Apply isotropic 2D separable discrete-Gaussian diffusion with Neumann boundaries."""
    if collapse_to_mean:
        return mx.broadcast_to(mx.mean(grid, axis=(0, 1), keepdims=True), grid.shape)
    if radius == 0:
        return grid
    out = grid
    for _ in range(n_passes):
        out = _convolve_1d_neumann(out, weights, radius, axis=1, take_indices=idx_x)
        out = _convolve_1d_neumann(out, weights, radius, axis=0, take_indices=idx_y)
    return out


_StepCacheKey = tuple[int, int, bool, int, int, bool, bool, bool, bool, bool]
_COMPILED_STEP_CACHE: dict[_StepCacheKey, Callable[..., tuple[mx.array, mx.array]]] = {}


def _get_compiled_pde_step(key: _StepCacheKey) -> Callable[..., tuple[mx.array, mx.array]]:
    """Return a cached `@mx.compile` reaction-diffusion step for a fixed kernel-radius signature."""
    if key in _COMPILED_STEP_CACHE:
        return _COMPILED_STEP_CACHE[key]

    (
        r_dev,
        n_pass_dev,
        collapse_dev,
        r_inh,
        n_pass_inh,
        collapse_inh,
        use_take_y_dev,
        use_take_x_dev,
        use_take_y_inh,
        use_take_x_inh,
    ) = key

    @mx.compile
    def _step(
        dev: mx.array,
        inh: mx.array,
        demand_rgb: mx.array,
        iie_mat: mx.array,
        w_dev: mx.array,
        w_inh: mx.array,
        dt_arr: mx.array,
        exh_arr: mx.array,
        agit_arr: mx.array,
        idx_y_dev: mx.array,
        idx_x_dev: mx.array,
        idx_y_inh: mx.array,
        idx_x_inh: mx.array,
    ) -> tuple[mx.array, mx.array]:
        active_rate = demand_rgb * (dev[:, :, None] / (1.0 + inh))
        mean_rate = mx.mean(active_rate, axis=-1)

        dev_next = mx.clip(
            dev + dt_arr * (-exh_arr * mean_rate + agit_arr * (1.0 - dev)),
            0.35,
            1.15,
        )
        cross_release = active_rate @ iie_mat
        inh_next = mx.maximum(inh + dt_arr * (cross_release - 0.55 * inh), 0.0)

        dev_diff = _diffuse_field_2d(
            dev_next,
            w_dev,
            r_dev,
            n_passes=n_pass_dev,
            idx_y=idx_y_dev if use_take_y_dev else None,
            idx_x=idx_x_dev if use_take_x_dev else None,
            collapse_to_mean=collapse_dev,
        )
        inh_diff = _diffuse_field_2d(
            inh_next,
            w_inh,
            r_inh,
            n_passes=n_pass_inh,
            idx_y=idx_y_inh if use_take_y_inh else None,
            idx_x=idx_x_inh if use_take_x_inh else None,
            collapse_to_mean=collapse_inh,
        )
        return dev_diff, inh_diff

    _COMPILED_STEP_CACHE[key] = _step
    return _step


def _prepare_diffusion_kernel(
    sigma_step_px: float,
    coarse_height: int,
    coarse_width: int,
) -> tuple[mx.array, int, int, bool, mx.array, mx.array, bool, bool]:
    """Configure discrete-Gaussian kernel, semigroup pass count, and Neumann pad indices."""
    dummy_idx = mx.zeros((1,), dtype=mx.int32)
    if sigma_step_px <= 1e-6:
        return mx.array([1.0], dtype=mx.float32), 0, 1, False, dummy_idx, dummy_idx, False, False

    if sigma_step_px > 2.5 * float(max(coarse_height, coarse_width)):
        return mx.array([1.0], dtype=mx.float32), 0, 1, True, dummy_idx, dummy_idx, False, False

    n_passes = 1 if sigma_step_px <= 3.5 else max(1, int(math.ceil((sigma_step_px / 3.0) ** 2)))
    kernel_np = _discrete_gaussian_kernel_1d(sigma_step_px / math.sqrt(float(n_passes)))
    radius = (kernel_np.size - 1) // 2

    use_take_y = radius > coarse_height
    use_take_x = radius > coarse_width
    idx_y = mx.array(_neumann_pad_indices(coarse_height, radius)) if use_take_y else dummy_idx
    idx_x = mx.array(_neumann_pad_indices(coarse_width, radius)) if use_take_x else dummy_idx
    return mx.array(kernel_np), radius, n_passes, False, idx_y, idx_x, use_take_y, use_take_x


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

    eff_diffusion_um = (
        max(0.0, float(chem.developer_diffusion_um)) * diffusion_scale * math.sqrt(dev_time_factor)
    )
    coarse_exp, coarse_pitch_um, stride = _downsample_for_diffusion(
        actinic_exposure, pixel_pitch_um, eff_diffusion_um
    )
    coarse_height, coarse_width, _ = coarse_exp.shape

    effective_exp = coarse_exp * speed_mult if push != 0.0 else coarse_exp
    demand_rgb = _expected_first_dev_fraction(effective_exp, stock, base_sensitivities_rgb)
    mx.eval(demand_rgb)
    del coarse_exp, effective_exp

    # Exact per-step diffusion radius: N * sigma_step^2 = eff_diffusion_um^2 = 2 * D * T
    sigma_step_dev_px = (eff_diffusion_um / math.sqrt(float(chem.diffusion_steps))) / max(
        coarse_pitch_um, 1e-6
    )
    sigma_step_inh_px = math.sqrt(0.8) * sigma_step_dev_px

    (
        w_dev,
        r_dev,
        n_pass_dev,
        collapse_dev,
        idx_y_dev,
        idx_x_dev,
        use_take_y_dev,
        use_take_x_dev,
    ) = _prepare_diffusion_kernel(sigma_step_dev_px, coarse_height, coarse_width)
    (
        w_inh,
        r_inh,
        n_pass_inh,
        collapse_inh,
        idx_y_inh,
        idx_x_inh,
        use_take_y_inh,
        use_take_x_inh,
    ) = _prepare_diffusion_kernel(sigma_step_inh_px, coarse_height, coarse_width)

    step_fn = _get_compiled_pde_step(
        (
            r_dev,
            n_pass_dev,
            collapse_dev,
            r_inh,
            n_pass_inh,
            collapse_inh,
            use_take_y_dev,
            use_take_x_dev,
            use_take_y_inh,
            use_take_x_inh,
        )
    )

    dt_arr = mx.array(dev_time_factor / float(chem.diffusion_steps), dtype=mx.float32)
    exh_arr = mx.array(float(chem.exhaustion_strength) * exhaustion_scale, dtype=mx.float32)
    agit_arr = mx.array(float(chem.agitation_rate) * agitation_scale, dtype=mx.float32)

    dev = mx.ones((coarse_height, coarse_width), dtype=mx.float32)
    inh = mx.zeros((coarse_height, coarse_width, 3), dtype=mx.float32)
    iie_mat = mx.array(np.array(chem.inter_image_matrix, dtype=np.float32).T)  # (3_src, 3_dst)

    for step in range(chem.diffusion_steps):
        dev, inh = step_fn(
            dev,
            inh,
            demand_rgb,
            iie_mat,
            w_dev,
            w_inh,
            dt_arr,
            exh_arr,
            agit_arr,
            idx_y_dev,
            idx_x_dev,
            idx_y_inh,
            idx_x_inh,
        )
        if (step + 1) % 4 == 0:
            mx.eval(dev, inh)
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

    full_dev = _upsample_bilinear(dev_out, height, width, stride=stride)
    del dev_out
    full_inh = _upsample_bilinear(differential_inh, height, width, stride=stride)
    del differential_inh
    return full_dev, full_inh
