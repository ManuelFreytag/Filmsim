"""Stage 3 E-6 First-Developer 2D reaction-diffusion and iodide inter-image inhibition on MLX."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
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


@dataclass(frozen=True)
class _DiffusionSignature:
    """Hashable static kernel layout used to cache compiled MLX diffusion steps."""

    radius: int
    passes: int
    collapse_to_mean: bool
    use_row_index_pad: bool
    use_col_index_pad: bool


@dataclass(frozen=True)
class _DiffusionKernelConfig:
    """Prepared 1D separable discrete-Gaussian weights and Neumann padding metadata."""

    weights: mx.array
    signature: _DiffusionSignature
    row_pad_indices: mx.array
    col_pad_indices: mx.array


def validate_agitation_mode(agitation: str) -> AgitationMode:
    """Validate and return a canonical E-6 First-Developer agitation mode."""
    if agitation not in _AGITATION_PROFILES:
        valid = ", ".join(VALID_AGITATION_MODES)
        raise ValueError(f"Unknown agitation mode '{agitation}'. Choose from: {valid}")
    return agitation  # type: ignore[return-value]


def validate_push_stops(push_stops: float) -> float:
    """Validate E-6 First-Developer push/pull stops within [-1.0, +2.0]."""
    value = float(push_stops)
    if not math.isfinite(value) or value < MIN_PUSH_STOPS or value > MAX_PUSH_STOPS:
        raise ValueError(
            f"push_stops must lie in [{MIN_PUSH_STOPS:+.1f}, {MAX_PUSH_STOPS:+.1f}], got {value}"
        )
    return value


def _poisson_tail_cutoff(threshold: int) -> float:
    """Compute saturation cutoff above which P(N >= threshold) == 1 in float32."""
    min_photons = max(1, int(threshold))
    return max(18.0, float(min_photons) + 6.0 * math.sqrt(float(min_photons)) + 6.0)


def _poisson_tail_mx(expected_photons: mx.array, threshold: int) -> mx.array:
    """Evaluate exact T-photon latent-image probability P(N >= threshold) on MLX arrays."""
    min_photons = max(1, int(threshold))
    nonnegative_photons = mx.maximum(expected_photons, 0.0)
    saturation_cutoff = _poisson_tail_cutoff(min_photons)
    clamped_photons = mx.minimum(nonnegative_photons, saturation_cutoff)
    term = mx.ones_like(clamped_photons)
    cumulative_series = mx.ones_like(clamped_photons)
    for photon_count in range(1, min_photons):
        term = term * (clamped_photons / float(photon_count))
        cumulative_series = cumulative_series + term
    developed_probability = mx.clip(1.0 - mx.exp(-clamped_photons) * cumulative_series, 0.0, 1.0)
    return mx.where(nonnegative_photons >= saturation_cutoff, 1.0, developed_probability)


def _poisson_tail_np(expected_photons: np.ndarray, threshold: int) -> np.ndarray:
    """Evaluate exact T-photon latent-image probability P(N >= threshold) on NumPy arrays."""
    min_photons = max(1, int(threshold))
    nonnegative_photons = np.maximum(expected_photons, 0.0)
    saturation_cutoff = _poisson_tail_cutoff(min_photons)
    clamped_photons = np.minimum(nonnegative_photons, saturation_cutoff)
    term = np.ones_like(clamped_photons, dtype=np.float64)
    cumulative_series = np.ones_like(clamped_photons, dtype=np.float64)
    for photon_count in range(1, min_photons):
        term = term * (clamped_photons / float(photon_count))
        cumulative_series = cumulative_series + term
    developed_probability = np.clip(1.0 - np.exp(-clamped_photons) * cumulative_series, 0.0, 1.0)
    return np.where(nonnegative_photons >= saturation_cutoff, 1.0, developed_probability)


def _expected_first_dev_fraction(
    actinic_exposure: mx.array,
    stock: FilmStock,
    base_sensitivities_rgb: tuple[float, float, float],
) -> mx.array:
    """Compute smooth analytical expected crystal reduction fraction in E-6 First Developer.

    Evaluates the T-photon Poisson latent-image threshold `P(N >= photon_threshold)` across the
    3 speed sub-layers (Slow, Medium, Fast) using each sub-layer's median crystal area.
    """
    sensitivity_vector = mx.array(np.array(base_sensitivities_rgb, dtype=np.float32))[None, None, :]
    mean_areas = np.array(
        [np.pi * (layer.mean_radius_um**2) for layer in stock.crystals.layers_rgb],
        dtype=np.float32,
    )
    crystal_area_vector = mx.array(mean_areas)[None, None, :]
    threshold = stock.crystals.photon_threshold

    total_fraction = mx.zeros_like(actinic_exposure)
    for sublayer in stock.crystals.sublayers:
        sublayer_area = crystal_area_vector * float(sublayer.radius_factor**2)
        expected_photons = mx.maximum(
            actinic_exposure
            * sensitivity_vector
            * sublayer_area
            * float(sublayer.sensitivity_factor),
            0.0,
        )
        developed_fraction = _poisson_tail_mx(expected_photons, threshold)
        total_fraction = total_fraction + float(sublayer.weight) * developed_fraction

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
    row_coords = np.clip(
        (np.arange(target_height, dtype=np.float32) + 0.5) / scale - 0.5,
        0.0,
        float(src_height - 1),
    )
    col_coords = np.clip(
        (np.arange(target_width, dtype=np.float32) + 0.5) / scale - 0.5,
        0.0,
        float(src_width - 1),
    )
    row_floor = np.floor(row_coords).astype(np.int32)
    col_floor = np.floor(col_coords).astype(np.int32)
    row_ceil = np.minimum(row_floor + 1, src_height - 1)
    col_ceil = np.minimum(col_floor + 1, src_width - 1)

    row_weights_all = row_coords - row_floor
    col_weights_np = (
        (col_coords - col_floor).reshape(1, -1, 1)
        if field.ndim == 3
        else (col_coords - col_floor)[None, :]
    )
    col_weights = mx.array(col_weights_np)
    col_floor_mx = mx.array(col_floor)
    col_ceil_mx = mx.array(col_ceil)

    strips: list[mx.array] = []
    for row_start in range(0, target_height, strip_rows):
        row_end = min(row_start + strip_rows, target_height)
        row_weights_slice = row_weights_all[row_start:row_end]
        row_weights = mx.array(
            row_weights_slice.reshape(-1, 1, 1) if field.ndim == 3 else row_weights_slice[:, None]
        )
        top_row = field[mx.array(row_floor[row_start:row_end])]
        bottom_row = field[mx.array(row_ceil[row_start:row_end])]
        top_interp = (1.0 - col_weights) * top_row[:, col_floor_mx] + col_weights * top_row[
            :, col_ceil_mx
        ]
        bottom_interp = (1.0 - col_weights) * bottom_row[
            :, col_floor_mx
        ] + col_weights * bottom_row[:, col_ceil_mx]
        strip = (1.0 - row_weights) * top_interp + row_weights * bottom_interp
        mx.eval(strip)
        strips.append(strip)

    upsampled = mx.concatenate(strips, axis=0) if len(strips) > 1 else strips[0]
    mx.eval(upsampled)
    return upsampled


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
    padded_positions = np.arange(-pad, size + pad, dtype=np.int32)
    period = 2 * size
    wrapped_positions = np.mod(padded_positions, period)
    return np.where(
        wrapped_positions < size, wrapped_positions, period - 1 - wrapped_positions
    ).astype(np.int32)


def _convolve_1d_neumann(
    grid: mx.array,
    weights: mx.array,
    radius: int,
    axis: int,
    pad_indices: mx.array | None = None,
) -> mx.array:
    """Apply a symmetric 1D kernel along `axis` (0 or 1) with zero-flux Neumann boundaries."""
    if radius == 0:
        return grid

    size = grid.shape[axis]
    if pad_indices is not None:
        padded = mx.take(grid, pad_indices, axis=axis)
    elif axis == 0:
        padded = mx.concatenate([grid[:radius][::-1], grid, grid[-radius:][::-1]], axis=0)
    else:
        padded = mx.concatenate(
            [grid[:, :radius][:, ::-1], grid, grid[:, -radius:][:, ::-1]],
            axis=1,
        )

    if axis == 0:
        weighted_sum = weights[radius] * padded[radius : radius + size]
        for offset in range(1, radius + 1):
            weighted_sum = weighted_sum + weights[radius - offset] * (
                padded[radius - offset : radius - offset + size]
                + padded[radius + offset : radius + offset + size]
            )
        return weighted_sum

    weighted_sum = weights[radius] * padded[:, radius : radius + size]
    for offset in range(1, radius + 1):
        weighted_sum = weighted_sum + weights[radius - offset] * (
            padded[:, radius - offset : radius - offset + size]
            + padded[:, radius + offset : radius + offset + size]
        )
    return weighted_sum


def _diffuse_field_2d(
    grid: mx.array,
    weights: mx.array,
    radius: int,
    passes: int = 1,
    row_pad_indices: mx.array | None = None,
    col_pad_indices: mx.array | None = None,
    collapse_to_mean: bool = False,
) -> mx.array:
    """Apply isotropic 2D separable discrete-Gaussian diffusion with Neumann boundaries."""
    if collapse_to_mean:
        return mx.broadcast_to(mx.mean(grid, axis=(0, 1), keepdims=True), grid.shape)
    if radius == 0:
        return grid
    diffused = grid
    for _ in range(passes):
        diffused = _convolve_1d_neumann(
            diffused, weights, radius, axis=1, pad_indices=col_pad_indices
        )
        diffused = _convolve_1d_neumann(
            diffused, weights, radius, axis=0, pad_indices=row_pad_indices
        )
    return diffused


_StepCacheKey = tuple[_DiffusionSignature, _DiffusionSignature]
_COMPILED_STEP_CACHE: dict[_StepCacheKey, Callable[..., tuple[mx.array, mx.array]]] = {}


def _get_compiled_pde_step(
    developer_signature: _DiffusionSignature,
    inhibitor_signature: _DiffusionSignature,
) -> Callable[..., tuple[mx.array, mx.array]]:
    """Return a cached `@mx.compile` reaction-diffusion step for a fixed kernel signature pair."""
    cache_key = (developer_signature, inhibitor_signature)
    if cache_key in _COMPILED_STEP_CACHE:
        return _COMPILED_STEP_CACHE[cache_key]

    @mx.compile
    def _step(
        developer_activity: mx.array,
        iodide_inhibition: mx.array,
        silver_demand_rgb: mx.array,
        inter_image_matrix: mx.array,
        developer_weights: mx.array,
        inhibitor_weights: mx.array,
        time_step: mx.array,
        exhaustion_rate: mx.array,
        agitation_rate: mx.array,
        developer_row_pad_indices: mx.array,
        developer_col_pad_indices: mx.array,
        inhibitor_row_pad_indices: mx.array,
        inhibitor_col_pad_indices: mx.array,
    ) -> tuple[mx.array, mx.array]:
        active_rate = silver_demand_rgb * (
            developer_activity[:, :, None] / (1.0 + iodide_inhibition)
        )
        mean_rate = mx.mean(active_rate, axis=-1)

        next_developer = mx.clip(
            developer_activity
            + time_step
            * (-exhaustion_rate * mean_rate + agitation_rate * (1.0 - developer_activity)),
            0.35,
            1.15,
        )
        cross_release = active_rate @ inter_image_matrix
        next_inhibitor = mx.maximum(
            iodide_inhibition + time_step * (cross_release - 0.55 * iodide_inhibition),
            0.0,
        )

        diffused_developer = _diffuse_field_2d(
            next_developer,
            developer_weights,
            developer_signature.radius,
            passes=developer_signature.passes,
            row_pad_indices=(
                developer_row_pad_indices if developer_signature.use_row_index_pad else None
            ),
            col_pad_indices=(
                developer_col_pad_indices if developer_signature.use_col_index_pad else None
            ),
            collapse_to_mean=developer_signature.collapse_to_mean,
        )
        diffused_inhibitor = _diffuse_field_2d(
            next_inhibitor,
            inhibitor_weights,
            inhibitor_signature.radius,
            passes=inhibitor_signature.passes,
            row_pad_indices=(
                inhibitor_row_pad_indices if inhibitor_signature.use_row_index_pad else None
            ),
            col_pad_indices=(
                inhibitor_col_pad_indices if inhibitor_signature.use_col_index_pad else None
            ),
            collapse_to_mean=inhibitor_signature.collapse_to_mean,
        )
        return diffused_developer, diffused_inhibitor

    _COMPILED_STEP_CACHE[cache_key] = _step
    return _step


def _prepare_diffusion_kernel(
    sigma_step_px: float,
    coarse_height: int,
    coarse_width: int,
) -> _DiffusionKernelConfig:
    """Configure discrete-Gaussian kernel, semigroup pass count, and Neumann pad indices."""
    dummy_indices = mx.zeros((1,), dtype=mx.int32)
    identity_weights = mx.array([1.0], dtype=mx.float32)

    if sigma_step_px <= 1e-6:
        return _DiffusionKernelConfig(
            weights=identity_weights,
            signature=_DiffusionSignature(
                radius=0,
                passes=1,
                collapse_to_mean=False,
                use_row_index_pad=False,
                use_col_index_pad=False,
            ),
            row_pad_indices=dummy_indices,
            col_pad_indices=dummy_indices,
        )

    if sigma_step_px > 2.5 * float(max(coarse_height, coarse_width)):
        return _DiffusionKernelConfig(
            weights=identity_weights,
            signature=_DiffusionSignature(
                radius=0,
                passes=1,
                collapse_to_mean=True,
                use_row_index_pad=False,
                use_col_index_pad=False,
            ),
            row_pad_indices=dummy_indices,
            col_pad_indices=dummy_indices,
        )

    passes = 1 if sigma_step_px <= 3.5 else max(1, int(math.ceil((sigma_step_px / 3.0) ** 2)))
    kernel_np = _discrete_gaussian_kernel_1d(sigma_step_px / math.sqrt(float(passes)))
    radius = (kernel_np.size - 1) // 2

    use_row_index_pad = radius > coarse_height
    use_col_index_pad = radius > coarse_width
    row_pad_indices = (
        mx.array(_neumann_pad_indices(coarse_height, radius))
        if use_row_index_pad
        else dummy_indices
    )
    col_pad_indices = (
        mx.array(_neumann_pad_indices(coarse_width, radius)) if use_col_index_pad else dummy_indices
    )
    return _DiffusionKernelConfig(
        weights=mx.array(kernel_np),
        signature=_DiffusionSignature(
            radius=radius,
            passes=passes,
            collapse_to_mean=False,
            use_row_index_pad=use_row_index_pad,
            use_col_index_pad=use_col_index_pad,
        ),
        row_pad_indices=row_pad_indices,
        col_pad_indices=col_pad_indices,
    )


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
    chemistry = stock.chemistry
    mean_areas = np.array(
        [np.pi * (layer.mean_radius_um**2) for layer in stock.crystals.layers_rgb],
        dtype=np.float64,
    )
    sensitivity_vector = np.array(base_sensitivities_rgb, dtype=np.float64)
    threshold = stock.crystals.photon_threshold
    demand = np.zeros(3, dtype=np.float64)
    for sublayer in stock.crystals.sublayers:
        expected_photons = np.maximum(
            midgray_exposure
            * sensitivity_vector
            * (mean_areas * (sublayer.radius_factor**2))
            * float(sublayer.sensitivity_factor),
            0.0,
        )
        demand += float(sublayer.weight) * _poisson_tail_np(expected_photons, threshold)

    mean_demand_midgray = float(np.mean(demand))
    if chemistry.diffusion_steps <= 0:
        return 1.0, np.zeros(3, dtype=np.float64), mean_demand_midgray

    time_step = float(dev_time_factor) / float(chemistry.diffusion_steps)
    exhaustion = float(chemistry.exhaustion_strength) * float(exhaustion_scale)
    agitation = float(chemistry.agitation_rate) * float(agitation_scale)
    inter_image_matrix = np.array(chemistry.inter_image_matrix, dtype=np.float64).T

    developer_activity = 1.0
    iodide_inhibition = np.zeros(3, dtype=np.float64)
    for _ in range(chemistry.diffusion_steps):
        active_rate = demand * (developer_activity / (1.0 + iodide_inhibition))
        mean_rate = float(np.mean(active_rate))
        developer_activity = float(
            np.clip(
                developer_activity
                + time_step * (-exhaustion * mean_rate + agitation * (1.0 - developer_activity)),
                0.35,
                1.15,
            )
        )
        cross_release = active_rate @ inter_image_matrix
        iodide_inhibition = np.maximum(
            iodide_inhibition + time_step * (cross_release - 0.55 * iodide_inhibition),
            0.0,
        )

    return max(developer_activity, 0.35), iodide_inhibition, mean_demand_midgray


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
    chemistry = stock.chemistry
    if chemistry.diffusion_steps <= 0:
        return (
            mx.full((height, width), speed_mult, dtype=mx.float32),
            mx.zeros((height, width, 3), dtype=mx.float32),
        )

    eff_diffusion_um = (
        max(0.0, float(chemistry.developer_diffusion_um))
        * diffusion_scale
        * math.sqrt(dev_time_factor)
    )
    coarse_exposure, coarse_pitch_um, stride = _downsample_for_diffusion(
        actinic_exposure, pixel_pitch_um, eff_diffusion_um
    )
    coarse_height, coarse_width, _ = coarse_exposure.shape

    effective_exposure = coarse_exposure * speed_mult if push != 0.0 else coarse_exposure
    silver_demand_rgb = _expected_first_dev_fraction(
        effective_exposure, stock, base_sensitivities_rgb
    )
    mx.eval(silver_demand_rgb)
    del coarse_exposure, effective_exposure

    # Exact per-step diffusion radius: N * sigma_step^2 = eff_diffusion_um^2 = 2 * D * T
    sigma_step_developer_px = (
        eff_diffusion_um / math.sqrt(float(chemistry.diffusion_steps))
    ) / max(coarse_pitch_um, 1e-6)
    sigma_step_inhibitor_px = math.sqrt(0.8) * sigma_step_developer_px

    developer_kernel = _prepare_diffusion_kernel(
        sigma_step_developer_px, coarse_height, coarse_width
    )
    inhibitor_kernel = _prepare_diffusion_kernel(
        sigma_step_inhibitor_px, coarse_height, coarse_width
    )
    step_fn = _get_compiled_pde_step(developer_kernel.signature, inhibitor_kernel.signature)

    time_step = mx.array(dev_time_factor / float(chemistry.diffusion_steps), dtype=mx.float32)
    exhaustion_rate = mx.array(
        float(chemistry.exhaustion_strength) * exhaustion_scale, dtype=mx.float32
    )
    agitation_rate = mx.array(float(chemistry.agitation_rate) * agitation_scale, dtype=mx.float32)

    developer_activity = mx.ones((coarse_height, coarse_width), dtype=mx.float32)
    iodide_inhibition = mx.zeros((coarse_height, coarse_width, 3), dtype=mx.float32)
    inter_image_matrix = mx.array(
        np.array(chemistry.inter_image_matrix, dtype=np.float32).T
    )  # (3_src, 3_dst)

    for step in range(chemistry.diffusion_steps):
        developer_activity, iodide_inhibition = step_fn(
            developer_activity,
            iodide_inhibition,
            silver_demand_rgb,
            inter_image_matrix,
            developer_kernel.weights,
            inhibitor_kernel.weights,
            time_step,
            exhaustion_rate,
            agitation_rate,
            developer_kernel.row_pad_indices,
            developer_kernel.col_pad_indices,
            inhibitor_kernel.row_pad_indices,
            inhibitor_kernel.col_pad_indices,
        )
        if (step + 1) % 4 == 0:
            mx.eval(developer_activity, iodide_inhibition)
    mx.eval(developer_activity, iodide_inhibition)

    # Normalize developer activity against the exact finite-time 18% mid-gray ODE equilibrium so
    # calibrated mid-gray density stays invariant while preserving local Mackie-line contrast.
    midgray_dev_equilibrium, midgray_inh_equilibrium, mean_demand_midgray = (
        _uniform_midgray_equilibrium(
            stock,
            base_sensitivities_rgb,
            dev_time_factor=dev_time_factor,
            exhaustion_scale=exhaustion_scale,
            agitation_scale=agitation_scale,
        )
    )
    developer_normalized = mx.clip(developer_activity / midgray_dev_equilibrium, 0.45, 1.35)

    # Push/pull First-Developer speed and induction-period contrast steepening (anchored at unity
    # at pushed 18% mid-gray so neutral gray speed tracks exact push_stops with zero color cast).
    if push != 0.0:
        mean_demand = mx.mean(silver_demand_rgb, axis=-1)
        kinetics_gain = mx.exp((0.45 * push) * (mean_demand - mean_demand_midgray))
        developer_output = developer_normalized * speed_mult * kinetics_gain
    else:
        developer_output = developer_normalized

    # Subtract neutral-balanced inter-image inhibition weighted by the 0D mid-gray inhibitor
    # profile so achromatic grays experience zero net color cast while saturated colors trigger IIE.
    mean_inhibitor_equilibrium = float(np.mean(midgray_inh_equilibrium))
    if mean_inhibitor_equilibrium > 1e-6:
        neutral_profile = mx.array(
            (midgray_inh_equilibrium / mean_inhibitor_equilibrium).astype(np.float32)[None, None, :]
        )
    else:
        neutral_profile = mx.ones((1, 1, 3), dtype=mx.float32)
    mean_inhibition = mx.mean(iodide_inhibition, axis=-1, keepdims=True)
    differential_inhibition = mx.maximum(iodide_inhibition - mean_inhibition * neutral_profile, 0.0)
    mx.eval(developer_output, differential_inhibition)
    del silver_demand_rgb, developer_activity, iodide_inhibition, developer_normalized

    full_developer_activity = _upsample_bilinear(developer_output, height, width, stride=stride)
    del developer_output
    full_iodide_inhibition = _upsample_bilinear(
        differential_inhibition, height, width, stride=stride
    )
    del differential_inhibition
    return full_developer_activity, full_iodide_inhibition
