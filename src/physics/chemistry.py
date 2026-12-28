"""Stage 3 2D developer reaction-diffusion and iodide/DIR inter-image inhibition on MLX."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import yaml
from scipy.special import ive, pdtr

from src.utils.stocks import FilmStock

AgitationMode = Literal["rotary", "intermittent", "stand"]
VALID_AGITATION_MODES: tuple[AgitationMode, ...] = ("rotary", "intermittent", "stand")
MIN_PUSH_STOPS = -1.0
MAX_PUSH_STOPS = 2.0

_DEFAULT_CHEMISTRY_CONFIG_PATH = (
    Path(__file__).resolve().parent / "config" / "chemistry_config.yaml"
)


@dataclass(frozen=True)
class ChemistryConfig:
    """Declarative First-Developer agitation multipliers and reaction-diffusion bounds."""

    agitation_profiles: dict[AgitationMode, tuple[float, float, float]]
    dev_activity_min: float
    dev_activity_max: float
    dev_norm_min: float
    dev_norm_max: float
    inhibitor_decay_rate: float
    max_abs_delta_inh: float


@lru_cache(maxsize=2)
def load_chemistry_config(path: Path | None = None) -> ChemistryConfig:
    """Load and cache First-Developer agitation profiles and numerical bounds from YAML."""
    cfg_path = path if path is not None else _DEFAULT_CHEMISTRY_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    agitation_profiles: dict[AgitationMode, tuple[float, float, float]] = {}
    for mode_key, entry in raw["agitation_profiles"].items():
        if mode_key not in VALID_AGITATION_MODES:
            raise ValueError(f"Unknown agitation mode '{mode_key}' in chemistry config")
        agitation_profiles[mode_key] = (
            float(entry["agitation_rate_scale"]),
            float(entry["exhaustion_strength_scale"]),
            float(entry["diffusion_radius_scale"]),
        )

    bounds = raw["bounds"]
    return ChemistryConfig(
        agitation_profiles=agitation_profiles,
        dev_activity_min=float(bounds["dev_activity_min"]),
        dev_activity_max=float(bounds["dev_activity_max"]),
        dev_norm_min=float(bounds["dev_norm_min"]),
        dev_norm_max=float(bounds["dev_norm_max"]),
        inhibitor_decay_rate=float(bounds["inhibitor_decay_rate"]),
        max_abs_delta_inh=float(bounds["max_abs_delta_inh"]),
    )


def validate_agitation_mode(agitation: str) -> AgitationMode:
    """Validate and return a canonical E-6 First-Developer agitation mode."""
    if agitation not in VALID_AGITATION_MODES:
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


def _poisson_tail(expected_photons: mx.array, threshold: int) -> mx.array:
    """Evaluate exact T-photon latent-image probability P(N >= threshold) on MLX arrays."""
    min_photons = max(1, int(threshold))
    saturation_cutoff = max(18.0, float(min_photons) + 6.0 * math.sqrt(float(min_photons)) + 6.0)
    nonnegative_photons = mx.maximum(expected_photons, 0.0)
    clamped_photons = mx.minimum(nonnegative_photons, saturation_cutoff)

    term = mx.ones_like(clamped_photons)
    cumulative_series = mx.ones_like(clamped_photons)
    for photon_count in range(1, min_photons):
        term = term * (clamped_photons / float(photon_count))
        cumulative_series = cumulative_series + term

    developed_probability = mx.clip(1.0 - mx.exp(-clamped_photons) * cumulative_series, 0.0, 1.0)
    return mx.where(nonnegative_photons >= saturation_cutoff, 1.0, developed_probability)


def _layer_silver_demand(
    channel_exposure: mx.array,
    *,
    stock: FilmStock,
    base_sensitivities_rgb: tuple[float, float, float],
    channel_index: int,
) -> mx.array:
    """Compute smooth expected crystal reduction fraction for one sensing layer."""
    threshold = stock.crystals.photon_threshold
    ref_channel = channel_index if channel_index < 3 else 1
    speed_scales = stock.sensing_relative_speed
    speed_scale = float(speed_scales[channel_index]) if channel_index < len(speed_scales) else 1.0
    layer = stock.crystals.layers_rgb[ref_channel]
    mean_area = float(math.pi * (layer.mean_radius_um**2))
    base_sensitivity = float(base_sensitivities_rgb[ref_channel])
    channel_total = mx.zeros_like(channel_exposure)
    for sublayer in stock.crystals.sublayers_rgb[ref_channel]:
        sub_scale = (
            base_sensitivity
            * mean_area
            * speed_scale
            * float(sublayer.radius_factor**2)
            * float(sublayer.sensitivity_factor)
        )
        expected_photons = mx.maximum(channel_exposure * sub_scale, 0.0)
        channel_total = channel_total + float(sublayer.weight) * _poisson_tail(
            expected_photons, threshold
        )
    return channel_total


def _expected_silver_demand(
    actinic_exposure: mx.array,
    *,
    stock: FilmStock,
    base_sensitivities_rgb: tuple[float, float, float],
) -> mx.array:
    """Compute smooth analytical expected crystal reduction fraction across `N_sense` layers.

    Evaluates the T-photon Poisson latent-image threshold `P(N >= photon_threshold)` across
    per-channel speed sub-layers (Slow, Medium, Fast). Auxiliary sensing layers (e.g., Fujifilm's
    4th cyan layer) preserve their datasheet peak `log10_sensitivity` speed offset relative to
    Green via `stock.sensing_relative_speed`.
    """
    n_channels = int(actinic_exposure.shape[-1])
    channel_fractions = [
        _layer_silver_demand(
            actinic_exposure[:, :, channel],
            stock=stock,
            base_sensitivities_rgb=base_sensitivities_rgb,
            channel_index=channel,
        )
        for channel in range(n_channels)
    ]
    return mx.stack(channel_fractions, axis=-1)


def _downsample_for_diffusion(
    field: mx.array,
    *,
    pixel_pitch_um: float,
    eff_diffusion_um: float,
) -> tuple[mx.array, float, int]:
    """Adaptively power-of-2 downsample a field for continuum PDE solving.

    Targets `coarse_pitch_um <= eff_diffusion_um / 3.0` while keeping `min(H, W) >= 32` so
    Lindeberg discrete-Gaussian diffusion preserves variance within `< 1%` at 4x lower cost.
    Returns `(coarse, pitch, stride)`.
    """
    if eff_diffusion_um <= 0.0:
        return field, pixel_pitch_um, 1

    max_coarse_pitch_um = eff_diffusion_um / 3.0
    coarse = field
    coarse_pitch_um = float(pixel_pitch_um)
    stride = 1
    while (
        min(coarse.shape[0], coarse.shape[1]) >= 32
        and (2.0 * coarse_pitch_um) <= max_coarse_pitch_um
    ):
        if coarse.shape[0] % 2 == 1:
            coarse = mx.concatenate([coarse, coarse[-1:]], axis=0)
        if coarse.shape[1] % 2 == 1:
            coarse = mx.concatenate([coarse, coarse[:, -1:]], axis=1)
        coarse = 0.25 * (
            coarse[0::2, 0::2] + coarse[1::2, 0::2] + coarse[0::2, 1::2] + coarse[1::2, 1::2]
        )
        coarse_pitch_um *= 2.0
        stride *= 2
    return coarse, coarse_pitch_um, stride


def _upsample_bilinear(
    field: mx.array,
    target_height: int,
    target_width: int,
    *,
    stride: int = 1,
) -> mx.array:
    """Bilinearly upsample a 2D or 3D coarse field back to `(target_height, target_width)`."""
    if stride <= 1 and field.shape[:2] == (target_height, target_width):
        return field
    is_2d = field.ndim == 2
    batched = field[None, :, :, None] if is_2d else field[None, ...]
    upsampled = nn.Upsample(scale_factor=float(stride), mode="linear")(batched)
    cropped = upsampled[0, :target_height, :target_width, 0 if is_2d else slice(None)]
    mx.eval(cropped)
    return cropped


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


def _convolve_1d_neumann(grid: mx.array, weights: mx.array, axis: int) -> mx.array:
    """Apply a symmetric 1D (or per-channel `(K, C)`) kernel along `axis` with Neumann edges."""
    radius = weights.shape[0] // 2
    if radius == 0:
        return grid

    pad_width = [(0, 0)] * grid.ndim
    pad_width[axis] = (radius, radius)
    padded = mx.pad(grid, pad_width, mode="symmetric")
    size = grid.shape[axis]
    per_channel = weights.ndim == 2

    def _slice(start: int) -> mx.array:
        indices = [slice(None)] * grid.ndim
        indices[axis] = slice(start, start + size)
        return padded[tuple(indices)]

    def _weight(index: int) -> mx.array:
        return weights[index][None, None, :] if per_channel else weights[index]

    weighted_sum = _weight(radius) * _slice(radius)
    for offset in range(1, radius + 1):
        weighted_sum = weighted_sum + _weight(radius - offset) * (
            _slice(radius - offset) + _slice(radius + offset)
        )
    return weighted_sum


def _pack_fused_diffusion_weights(dev_weights: mx.array, inh_weights: mx.array) -> mx.array:
    """Pad and pack 1D developer and inhibitor kernels into a `(2*R+1, 4)` weight tensor."""
    dev_np = np.asarray(dev_weights, dtype=np.float32)
    inh_np = np.asarray(inh_weights, dtype=np.float32)
    max_len = max(dev_np.size, inh_np.size)
    if dev_np.size < max_len:
        pad = (max_len - dev_np.size) // 2
        dev_np = np.pad(dev_np, (pad, pad))
    if inh_np.size < max_len:
        pad = (max_len - inh_np.size) // 2
        inh_np = np.pad(inh_np, (pad, pad))
    packed = np.column_stack([dev_np, inh_np, inh_np, inh_np]).astype(np.float32)
    return mx.array(packed)


def _diffuse_field_2d(
    grid: mx.array,
    weights: mx.array,
    passes: int = 1,
    collapse_to_mean: bool = False,
) -> mx.array:
    """Apply isotropic 2D separable discrete-Gaussian diffusion with Neumann boundaries."""
    if collapse_to_mean:
        return mx.broadcast_to(mx.mean(grid, axis=(0, 1), keepdims=True), grid.shape)
    if passes <= 0 or weights.shape[0] <= 1:
        return grid
    diffused = grid
    for _ in range(passes):
        diffused = _convolve_1d_neumann(diffused, weights, axis=1)
        diffused = _convolve_1d_neumann(diffused, weights, axis=0)
    return diffused


def _prepare_diffusion_kernel(
    sigma_step_px: float, max_grid_dim: int
) -> tuple[mx.array, int, bool]:
    """Build 1D discrete-Gaussian weights, semigroup pass count, and mean-collapse flag."""
    if sigma_step_px <= 1e-6:
        return mx.array([1.0], dtype=mx.float32), 0, False
    if sigma_step_px > 2.5 * float(max_grid_dim):
        return mx.array([1.0], dtype=mx.float32), 0, True

    passes = 1 if sigma_step_px <= 3.5 else max(1, int(math.ceil((sigma_step_px / 3.0) ** 2)))
    kernel_np = _discrete_gaussian_kernel_1d(sigma_step_px / math.sqrt(float(passes)))
    return mx.array(kernel_np), passes, False


@lru_cache(maxsize=64)
def _compile_pde_step(
    *,
    dev_passes: int,
    dev_collapse: bool,
    inh_passes: int,
    inh_collapse: bool,
    has_aux: bool,
    fused_4ch: bool,
) -> Callable[..., tuple[mx.array, mx.array]]:
    """Return a cached `@mx.compile` reaction-diffusion step for fixed diffusion pass counts."""
    chem_cfg = load_chemistry_config()
    dev_activity_min = chem_cfg.dev_activity_min
    dev_activity_max = chem_cfg.dev_activity_max
    inhibitor_decay_rate = chem_cfg.inhibitor_decay_rate

    @mx.compile
    def _step(
        developer_activity: mx.array,
        iodide_inhibition: mx.array,
        silver_demand_rgb: mx.array,
        delta_aux_demand: mx.array,
        inter_image_rgb: mx.array,
        inter_image_aux: mx.array,
        neutral_profile_3x3: mx.array,
        developer_weights: mx.array,
        inhibitor_weights: mx.array,
        fused_weights: mx.array,
        time_step: mx.array,
        exhaustion_rate: mx.array,
        agitation_rate: mx.array,
    ) -> tuple[mx.array, mx.array]:
        active_rate_rgb = silver_demand_rgb * developer_activity[:, :, None]
        mean_rate = mx.mean(active_rate_rgb, axis=-1)

        next_developer = mx.clip(
            developer_activity
            + time_step
            * (-exhaustion_rate * mean_rate + agitation_rate * (1.0 - developer_activity)),
            dev_activity_min,
            dev_activity_max,
        )
        raw_rgb_inhibition = active_rate_rgb @ inter_image_rgb
        mean_rgb_inhibition = mx.mean(raw_rgb_inhibition, axis=-1, keepdims=True)
        cross_release = raw_rgb_inhibition - mean_rgb_inhibition * neutral_profile_3x3
        if has_aux:
            aux_release = (delta_aux_demand * developer_activity[:, :, None]) @ inter_image_aux
            cross_release = cross_release + aux_release

        next_inhibitor = iodide_inhibition + time_step * (
            cross_release - inhibitor_decay_rate * iodide_inhibition
        )

        if fused_4ch:
            packed = mx.concatenate([next_developer[:, :, None], next_inhibitor], axis=-1)
            diffused = _diffuse_field_2d(
                packed, fused_weights, passes=dev_passes, collapse_to_mean=dev_collapse
            )
            return diffused[:, :, 0], diffused[:, :, 1:]

        diffused_developer = _diffuse_field_2d(
            next_developer, developer_weights, passes=dev_passes, collapse_to_mean=dev_collapse
        )
        diffused_inhibitor = _diffuse_field_2d(
            next_inhibitor, inhibitor_weights, passes=inh_passes, collapse_to_mean=inh_collapse
        )
        return diffused_developer, diffused_inhibitor

    return _step


def _build_inter_image_matrix_t(stock: FilmStock, n_channels: int) -> np.ndarray:
    """Build `(N_sense, 3)` transpose of the inter-image / DIR inhibition coupling matrix."""
    return np.array(stock.chemistry.coupling_rows(n_channels), dtype=np.float64)


def _solve_uniform_ode(
    exposures: np.ndarray,
    *,
    stock: FilmStock,
    base_sensitivities_rgb: tuple[float, float, float],
    dev_time_factor: float = 1.0,
    exhaustion_scale: float = 1.0,
    agitation_scale: float = 1.0,
    n_channels: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the 0D uniform-field developer ODE over 1D neutral exposures."""
    exp_arr = np.asarray(exposures, dtype=np.float64).reshape(-1)
    threshold = max(1, stock.crystals.photon_threshold)
    speed_scales = stock.sensing_relative_speed
    demand = np.zeros((exp_arr.size, n_channels), dtype=np.float64)
    for channel in range(n_channels):
        ref_channel = channel if channel < 3 else 1
        speed_scale = float(speed_scales[channel]) if channel < len(speed_scales) else 1.0
        layer = stock.crystals.layers_rgb[ref_channel]
        mean_area = math.pi * (layer.mean_radius_um**2)
        base_s = float(base_sensitivities_rgb[ref_channel])
        for sub in stock.crystals.sublayers_rgb[ref_channel]:
            expected_photons = (
                exp_arr
                * base_s
                * mean_area
                * speed_scale
                * (sub.radius_factor**2)
                * sub.sensitivity_factor
            )
            demand[:, channel] += sub.weight * np.clip(
                1.0 - pdtr(threshold - 1, np.maximum(expected_photons, 0.0)), 0.0, 1.0
            )

    steps = stock.chemistry.diffusion_steps
    if steps <= 0:
        return (
            np.ones(exp_arr.size, dtype=np.float64),
            np.zeros((exp_arr.size, 3), dtype=np.float64),
            demand,
        )

    chem_cfg = load_chemistry_config()
    time_step = float(dev_time_factor) / float(steps)
    exhaustion = float(stock.chemistry.exhaustion_strength) * float(exhaustion_scale)
    agitation = float(stock.chemistry.agitation_rate) * float(agitation_scale)
    iie_t = _build_inter_image_matrix_t(stock, n_channels)

    dev = np.ones(exp_arr.size, dtype=np.float64)
    inh = np.zeros((exp_arr.size, 3), dtype=np.float64)
    for _ in range(steps):
        active_rate = demand * dev[:, None]
        mean_rate = np.mean(active_rate[:, :3], axis=-1)
        dev = np.clip(
            dev + time_step * (-exhaustion * mean_rate + agitation * (1.0 - dev)),
            chem_cfg.dev_activity_min,
            chem_cfg.dev_activity_max,
        )
        inh = np.maximum(
            inh + time_step * (active_rate @ iie_t - chem_cfg.inhibitor_decay_rate * inh), 0.0
        )
    return dev, inh, demand


def uniform_first_developer_activity(
    exposures: np.ndarray,
    stock: FilmStock,
    base_sensitivities_rgb: tuple[float, float, float],
) -> np.ndarray:
    """Evaluate normalized 0D uniform-field developer activity for neutral exposures."""
    exp_arr = np.asarray(exposures, dtype=np.float64)
    if stock.chemistry.diffusion_steps <= 0:
        return np.ones(exp_arr.shape, dtype=np.float64)
    chem_cfg = load_chemistry_config()
    exp_all = np.concatenate([exp_arr.reshape(-1), np.array([0.18], dtype=np.float64)])
    n_ch = 4 if stock.has_fourth_layer else 3
    dev, _, _ = _solve_uniform_ode(
        exp_all,
        stock=stock,
        base_sensitivities_rgb=base_sensitivities_rgb,
        n_channels=n_ch,
    )
    d_eq = max(float(dev[-1]), chem_cfg.dev_activity_min)
    return np.clip(dev[:-1] / d_eq, chem_cfg.dev_norm_min, chem_cfg.dev_norm_max).reshape(
        exp_arr.shape
    )


def solve_developer_chemistry(
    actinic_exposure: mx.array,
    *,
    stock: FilmStock,
    base_sensitivities_rgb: tuple[float, float, float],
    pixel_pitch_um: float,
    push_stops: float = 0.0,
    agitation: AgitationMode = "rotary",
    spatial_diffusion: bool = True,
) -> tuple[mx.array, mx.array]:
    """Solve 2D developer exhaustion and cross-layer iodide/DIR inhibition fields (E-6 & C-41).

    Accepts 3-channel `(H, W, 3)` or 4-channel `(H, W, 4)` (Fujifilm 4th cyan layer) actinic
    exposure and always returns `(dev_activity: (H, W), inhibition: (H, W, 3))` targeting the
    three dye-forming layers.
    """
    chem_cfg = load_chemistry_config()
    push = validate_push_stops(push_stops)
    agitation_mode = validate_agitation_mode(agitation)
    agitation_scale, exhaustion_scale, diffusion_scale = chem_cfg.agitation_profiles[agitation_mode]

    speed_mult = float(2.0**push)
    dev_time_factor = 1.0 + 0.38 * push

    height, width, n_channels = actinic_exposure.shape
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
        if spatial_diffusion
        else 0.0
    )
    coarse_exposure, coarse_pitch_um, stride = _downsample_for_diffusion(
        actinic_exposure,
        pixel_pitch_um=pixel_pitch_um,
        eff_diffusion_um=eff_diffusion_um,
    )
    coarse_height, coarse_width, _ = coarse_exposure.shape

    effective_exposure = coarse_exposure * speed_mult if push != 0.0 else coarse_exposure
    silver_demand = _expected_silver_demand(
        effective_exposure,
        stock=stock,
        base_sensitivities_rgb=base_sensitivities_rgb,
    )
    silver_demand_rgb = silver_demand[:, :, :3]
    has_aux = n_channels > 3
    if has_aux:
        rgb_exposure = effective_exposure[:, :, :3]
        min_rgb = mx.min(rgb_exposure, axis=-1)
        geom_rgb_exposure = mx.where(
            min_rgb <= 0.0,
            0.0,
            mx.exp(mx.mean(mx.log(mx.maximum(rgb_exposure, 1e-12)), axis=-1)),
        )
        aux_neutral_demand = mx.stack(
            [
                _layer_silver_demand(
                    geom_rgb_exposure,
                    stock=stock,
                    base_sensitivities_rgb=base_sensitivities_rgb,
                    channel_index=channel,
                )
                for channel in range(3, n_channels)
            ],
            axis=-1,
        )
        delta_aux_demand = silver_demand[:, :, 3:] - aux_neutral_demand
        mx.eval(silver_demand_rgb, delta_aux_demand)
    else:
        delta_aux_demand = mx.zeros((1, 1, 1), dtype=mx.float32)
        mx.eval(silver_demand_rgb)
    del coarse_exposure, effective_exposure, silver_demand

    # Exact per-step diffusion radius: N * sigma_step^2 = eff_diffusion_um^2 = 2 * D * T
    sigma_step_developer_px = (
        eff_diffusion_um / math.sqrt(float(chemistry.diffusion_steps))
    ) / max(coarse_pitch_um, 1e-6)
    sigma_step_inhibitor_px = math.sqrt(0.8) * sigma_step_developer_px
    max_coarse_dim = max(coarse_height, coarse_width)

    dev_weights, dev_passes, dev_collapse = _prepare_diffusion_kernel(
        sigma_step_developer_px, max_coarse_dim
    )
    inh_weights, inh_passes, inh_collapse = _prepare_diffusion_kernel(
        sigma_step_inhibitor_px, max_coarse_dim
    )
    fused_4ch = (dev_passes == inh_passes) and (dev_collapse == inh_collapse)
    fused_weights = (
        _pack_fused_diffusion_weights(dev_weights, inh_weights)
        if fused_4ch
        else mx.ones((1, 4), dtype=mx.float32)
    )
    step_fn = _compile_pde_step(
        dev_passes=dev_passes,
        dev_collapse=dev_collapse,
        inh_passes=inh_passes,
        inh_collapse=inh_collapse,
        has_aux=has_aux,
        fused_4ch=fused_4ch,
    )

    # 0D 3x3 RGB mid-gray equilibrium anchors developer activity and RGB neutral IIE balance
    # independently of auxiliary sensing layers (preventing 4th-layer DIR cancellation/skin shift).
    dev_eq_arr, inh_eq_3x3_arr, demand_eq_arr = _solve_uniform_ode(
        np.array([0.18], dtype=np.float64),
        stock=stock,
        base_sensitivities_rgb=base_sensitivities_rgb,
        dev_time_factor=dev_time_factor,
        exhaustion_scale=exhaustion_scale,
        agitation_scale=agitation_scale,
        n_channels=3,
    )
    midgray_dev_equilibrium = max(float(dev_eq_arr[0]), chem_cfg.dev_activity_min)
    midgray_inh_3x3 = inh_eq_3x3_arr[0]
    mean_demand_midgray = float(np.mean(demand_eq_arr[0, :3]))
    mean_inh_3x3 = float(np.mean(midgray_inh_3x3))
    if mean_inh_3x3 > 1e-6:
        neutral_profile_3x3 = mx.array(
            (midgray_inh_3x3 / mean_inh_3x3).astype(np.float32)[None, None, :]
        )
    else:
        neutral_profile_3x3 = mx.ones((1, 1, 3), dtype=mx.float32)

    time_step = mx.array(dev_time_factor / float(chemistry.diffusion_steps), dtype=mx.float32)
    exhaustion_rate = mx.array(
        float(chemistry.exhaustion_strength) * exhaustion_scale, dtype=mx.float32
    )
    agitation_rate = mx.array(float(chemistry.agitation_rate) * agitation_scale, dtype=mx.float32)

    developer_activity = mx.ones((coarse_height, coarse_width), dtype=mx.float32)
    iodide_inhibition = mx.zeros((coarse_height, coarse_width, 3), dtype=mx.float32)
    coupling_t = _build_inter_image_matrix_t(stock, n_channels).astype(np.float32)
    inter_image_rgb = mx.array(coupling_t[:3, :])
    inter_image_aux = mx.array(coupling_t[3:, :]) if has_aux else mx.zeros((1, 3), dtype=mx.float32)

    for step in range(chemistry.diffusion_steps):
        developer_activity, iodide_inhibition = step_fn(
            developer_activity,
            iodide_inhibition,
            silver_demand_rgb,
            delta_aux_demand,
            inter_image_rgb,
            inter_image_aux,
            neutral_profile_3x3,
            dev_weights,
            inh_weights,
            fused_weights,
            time_step,
            exhaustion_rate,
            agitation_rate,
        )
        if (step + 1) % 4 == 0:
            mx.eval(developer_activity, iodide_inhibition)
    mx.eval(developer_activity, iodide_inhibition)

    developer_normalized = mx.clip(
        developer_activity / midgray_dev_equilibrium, chem_cfg.dev_norm_min, chem_cfg.dev_norm_max
    )

    # Push/pull speed and induction-period contrast steepening (anchored at unity at pushed
    # 18% mid-gray so neutral gray speed tracks exact push_stops with zero color cast).
    if push != 0.0:
        push_slope = (
            float(chemistry.push_contrast_slope)
            if chemistry.push_contrast_slope is not None
            else stock.process_profile.push_contrast_slope
        )
        mean_demand = mx.mean(silver_demand_rgb, axis=-1)
        kinetics_gain = mx.exp((push_slope * push) * (mean_demand - mean_demand_midgray))
        developer_output = developer_normalized * speed_mult * kinetics_gain
    else:
        developer_output = developer_normalized

    # Encode signed differential inhibition as `exp(clip(delta, -1.6, 1.6)) - 1` so Stage 4's
    # `E * dev / (1 + inh)` applies `E * dev * exp(-delta)` strictly positively (>= 0.20x) and
    # equals 0 identically on neutral grays.
    differential_inhibition = (
        mx.exp(mx.clip(iodide_inhibition, -chem_cfg.max_abs_delta_inh, chem_cfg.max_abs_delta_inh))
        - 1.0
    )
    mx.eval(developer_output, differential_inhibition)
    del (
        silver_demand_rgb,
        delta_aux_demand,
        developer_activity,
        iodide_inhibition,
        developer_normalized,
    )

    full_developer_activity = _upsample_bilinear(developer_output, height, width, stride=stride)
    del developer_output
    full_iodide_inhibition = _upsample_bilinear(
        differential_inhibition, height, width, stride=stride
    )
    del differential_inhibition
    return full_developer_activity, full_iodide_inhibition
