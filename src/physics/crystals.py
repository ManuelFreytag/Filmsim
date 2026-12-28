"""Stage 4: Procedural multi-billion AgBrI crystal & E-6 CMY dye-cloud Metal engine."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Literal

import mlx.core as mx
import numpy as np
from scipy.optimize import brentq
from scipy.special import exp1, pdtr

from src.physics.chemistry import uniform_first_developer_activity
from src.utils.stocks import CrystalSpec, CrystalSublayer, FilmStock, LayerCrystalSpec

_LN10 = math.log(10.0)
_LOG2E = 1.0 / math.log(2.0)
_EULER_GAMMA = 0.5772156649015328606
_K_CUT = 8.0
_U_MIN = math.exp(-0.5 * _K_CUT)
_SIGMA_SUB_COEFF = 0.35
_MAX_SIGMA_SUB_UM = 1.10
_POISSON_CDF_BINS = 128
_EIN_INV_LUT_BINS = 128
_MAX_SPLAT_SUBSAMPLES = 1600
_MAX_SRAM_E_PIXELS = 484
_MAX_SPLAT_AREA_UM2 = 9_000_000.0
_MAX_GATHER_CELL_OPS = 55_000_000.0
_CAMPBELL_LUT_BINS = 256
_CAMPBELL_LOG10_E_MIN = -6.0
_CAMPBELL_LOG10_E_MAX = 4.0

GrainEngine = Literal["exact", "campbell"]
VALID_GRAIN_ENGINES: tuple[GrainEngine, ...] = ("exact", "campbell")
DEFAULT_GRAIN_ENGINE: GrainEngine = "exact"


def validate_grain_engine(engine: GrainEngine | str) -> GrainEngine:
    """Validate and normalize a Stage 4 grain engine (`'exact'` or `'campbell'`)."""
    normalized = str(engine).strip().lower()
    if normalized not in VALID_GRAIN_ENGINES:
        valid = ", ".join(VALID_GRAIN_ENGINES)
        raise ValueError(f"Unknown grain engine '{engine}'. Choose from: {valid}")
    return normalized  # type: ignore[return-value]


_SHADERS_DIR = Path(__file__).resolve().parent / "shaders"
_KERNEL_INPUT_NAMES: tuple[str, ...] = (
    "exposure",
    "dev_map",
    "inh_map",
    "roi_params",
    "layer_params",
    "tier_params",
    "sublayer_cdf",
    "poisson_cdf",
    "ein_inv_lut",
    "int_params",
)


@lru_cache(maxsize=4)
def _get_crystal_kernel(mode: Literal["splat", "gather"], *, is_negative: bool = False):
    """Load, compile, and cache a Metal crystal kernel specialized for E-6 or C-41 polarity."""
    polarity_macro = "#define FILM_NEGATIVE 1\n" if is_negative else "#define FILM_NEGATIVE 0\n"
    header = polarity_macro + (_SHADERS_DIR / "crystals_common.metal").read_text(encoding="utf-8")
    source = (_SHADERS_DIR / f"crystals_{mode}.metal").read_text(encoding="utf-8")
    tag = "neg" if is_negative else "rev"
    return mx.fast.metal_kernel(
        name=f"agx_crystal_{mode}_{tag}_kernel",
        input_names=list(_KERNEL_INPUT_NAMES),
        output_names=["out_cmy"],
        header=header,
        source=source,
        compile_options={"math_mode": "fast"},
    )


_CAMPBELL_HEADER = """\
#include <metal_stdlib>
using namespace metal;

constant float kCampLn10 = 2.30258509f;
constant float kCampLn10Inv = 1.0f / 2.30258509f;

inline uint4 camp_pcg4d(uint4 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    v ^= v >> 16u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    return v;
}

inline float camp_norm_inv(float u) {
    float p = clamp(u, 1e-5f, 1.0f - 1e-5f) - 0.5f;
    float r = p * p;
    return p * (((-25.44106f * r + 41.39119f) * r - 18.61500f) * r + 2.506628f) /
               ((((3.130829f * r - 21.06224f) * r + 23.08337f) * r - 8.473511f) * r + 1.0f);
}
"""


@lru_cache(maxsize=1)
def _get_campbell_kernel():
    """Load, compile, and cache the O(1) Campbell macro-pitch shot-noise Metal kernel."""
    source = (_SHADERS_DIR / "crystals_campbell.metal").read_text(encoding="utf-8")
    return mx.fast.metal_kernel(
        name="agx_crystal_campbell_macro_kernel",
        input_names=[
            "exposure",
            "dev_map",
            "inh_map",
            "mean_od_lut",
            "var_area_lut",
            "float_params",
            "int_params",
        ],
        output_names=["out_cmy"],
        header=_CAMPBELL_HEADER,
        source=source,
        compile_options={"math_mode": "fast"},
    )


@dataclass(frozen=True)
class CalibratedCrystalParams:
    """Factory-calibrated per-layer dye coupler weights, quantum sensitivities, and GPU tables."""

    dye_weights_rgb: tuple[float, float, float]
    base_sensitivities_rgb: tuple[float, float, float]
    layer_params_mx: mx.array
    tier_params_mx: mx.array
    sublayer_cdf_mx: mx.array
    poisson_cdf_mx: mx.array
    ein_inv_lut_mx: mx.array
    ein_inv_y_max: float
    estimated_crystals_35mm: int
    campbell_mean_od_lut_mx: mx.array | None = None
    campbell_var_area_lut_mx: mx.array | None = None


@dataclass(frozen=True)
class _DispatchPlan:
    """Resolved Metal execution plan (kernel mode, threadgroup, halo, and watchdog-safe tile)."""

    use_splat: bool
    effective_samples: int
    grid_x: int
    grid_y: int
    tg_x: int
    tg_y: int
    halo_px: int
    tile_px: int
    inv_y_step: float


def _ein(x: float) -> float:
    """Evaluate the entire exponential integral Ein(x) = int_0^x (1 - exp(-t)) / t dt."""
    if x <= 0.0:
        return 0.0
    if x <= 1.0:
        total = 0.0
        term = x
        for m in range(1, 17):
            if m > 1:
                term *= -x / float(m)
            total += term / float(m)
        return total
    return _EULER_GAMMA + math.log(x) + float(exp1(x))


def _ein_cut(x: float) -> float:
    """Evaluate the radially truncated Campbell Beer-Lambert integral over [exp(-K_CUT/2), 1]."""
    return _ein(x) - _ein(x * _U_MIN)


def _solve_monotone_root(
    func: Callable[[float], float],
    target: float,
    *,
    low: float,
    high: float,
    decreasing: bool = False,
) -> float:
    """Solve `func(x) == target` for a monotone scalar via bracket expansion and `brentq`."""
    sign = -1.0 if decreasing else 1.0

    def _residual(x: float) -> float:
        return sign * (func(x) - target)

    span = max(high - low, 1.0)
    for _ in range(32):
        if _residual(low) > 0.0:
            low -= span
            span *= 2.0
            continue
        if _residual(high) < 0.0:
            high += span
            span *= 2.0
            continue
        break
    return float(brentq(_residual, low, high, xtol=1e-12, rtol=1e-12))


def _ein_cut_inv(y: float) -> float:
    """Invert `_ein_cut(x) == y` on `y >= 0`."""
    if y <= 0.0:
        return 0.0
    return _solve_monotone_root(_ein_cut, y, low=0.0, high=max(1.0, y / (1.0 - _U_MIN)))


def _build_ein_inv_lut(y_max: float) -> tuple[mx.array, float]:
    """Precompute a 128-bin float32 lookup table for Ein_cut^-1(y) / ln(10) on [0, y_max]."""
    safe_y_max = max(float(y_max), 1e-6)
    ys = np.linspace(0.0, safe_y_max, _EIN_INV_LUT_BINS, dtype=np.float64)
    lut = np.array([_ein_cut_inv(float(y_val)) / _LN10 for y_val in ys], dtype=np.float32)
    return mx.array(lut), safe_y_max


def _fast_norm_inv_np(u: np.ndarray) -> np.ndarray:
    """Exact NumPy twin of Metal `fast_norm_inv(u)` clamped to [-2.4, 2.4] for calibration."""
    p = np.clip(u, 1e-4, 1.0 - 1e-4) - 0.5
    r = p * p
    num = (((-25.44106 * r + 41.39119) * r - 18.61500) * r + 2.506628) * p
    den = (((3.130829 * r - 21.06224) * r + 23.08337) * r - 8.473511) * r + 1.0
    return np.clip(num / den, -2.4, 2.4)


_CALIBRATION_Z_VALS = _fast_norm_inv_np((np.arange(512, dtype=np.float64) + 0.5) / 512.0)


def _build_poisson_cdf_tables(
    lambdas: tuple[float, float, float],
) -> tuple[tuple[int, int, int], mx.array]:
    """Precompute exact float32 Poisson CDF lookup tables (128 bins/channel) for O(1) GPU draws."""
    offsets: list[int] = []
    cdfs = np.ones((3, _POISSON_CDF_BINS), dtype=np.float32)

    for ch, lam in enumerate(lambdas):
        if lam <= 0.0:
            offsets.append(0)
            continue
        k_offset = max(0, int(math.floor(lam - 6.0 * math.sqrt(lam) - 4.0)))
        max_k = k_offset + _POISSON_CDF_BINS - 1
        if max_k > 1023 or float(pdtr(max_k - 1, lam)) < 1.0 - 1e-6:
            raise ValueError(
                f"crystals_per_cell={lam:g} exceeds the {_POISSON_CDF_BINS}-bin Poisson CDF "
                "table range (~100 max per cell)"
            )
        offsets.append(k_offset)
        ks = np.arange(k_offset, k_offset + _POISSON_CDF_BINS - 1, dtype=np.float64)
        cdfs[ch, :-1] = np.clip(pdtr(ks, lam), 0.0, 1.0).astype(np.float32)

    return (offsets[0], offsets[1], offsets[2]), mx.array(cdfs.reshape(-1))


def _pack_kernel_tables(
    stock: FilmStock,
    dye_weights: tuple[float, float, float],
    base_sens: tuple[float, float, float],
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, float]:
    """Pack calibrated crystal parameters and Ein_cut inverse LUT into flat float32 GPU arrays."""
    cryst = stock.crystals
    layer_list: list[float] = []
    tier_list: list[float] = []
    cdf_list: list[float] = []
    ein_values: list[float] = []

    lambdas = (
        float(cryst.layers_rgb[0].crystals_per_cell),
        float(cryst.layers_rgb[1].crystals_per_cell),
        float(cryst.layers_rgb[2].crystals_per_cell),
    )
    k_offsets, poisson_cdf_mx = _build_poisson_cdf_tables(lambdas)

    for ch in range(3):
        layer = cryst.layers_rgb[ch]
        subs = cryst.sublayers_rgb[ch]
        r_factors = [sub.radius_factor for sub in subs]
        s_factors = [sub.sensitivity_factor for sub in subs]
        layer_list.extend(
            [
                float(k_offsets[ch]),
                float(layer.mean_radius_um),
                float(layer.lognormal_sigma * _LOG2E),
                float(dye_weights[ch]),
            ]
        )
        ch_eins = [_ein_cut(_LN10 * dye_weights[ch] * radius_factor) for radius_factor in r_factors]
        ein_values.extend(ch_eins)
        tier_list.extend([float(radius_factor) for radius_factor in r_factors])
        tier_list.extend(
            [float(math.pi * base_sens[ch] * sens_factor) for sens_factor in s_factors]
        )
        tier_list.extend([float(ein_val) for ein_val in ch_eins])
        slow_weight = subs[0].weight
        cdf_list.extend([float(slow_weight), float(slow_weight + subs[1].weight)])

    ein_inv_lut_mx, y_max = _build_ein_inv_lut(max(ein_values))
    cdf = mx.array(np.array(cdf_list, dtype=np.float32))
    return (
        mx.array(np.array(layer_list, dtype=np.float32)),
        mx.array(np.array(tier_list, dtype=np.float32)),
        cdf,
        poisson_cdf_mx,
        ein_inv_lut_mx,
        y_max,
    )


def _layer_campbell_areas(
    layer: LayerCrystalSpec, cryst: CrystalSpec
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute areal crystal density and base log-normal crystal/dye-cloud area quadrature grids."""
    rho_c = layer.crystals_per_cell / (cryst.cell_size_um**2)
    base_r_z = layer.mean_radius_um * np.exp(layer.lognormal_sigma * _CALIBRATION_Z_VALS)
    base_crystal_area = math.pi * (base_r_z**2)
    base_cloud_area = 2.0 * (cryst.dye_cloud_sigma_multiplier**2) * base_crystal_area
    return rho_c, base_crystal_area, base_cloud_area


def _layer_campbell_density(
    exposures: np.ndarray,
    *,
    layer: LayerCrystalSpec,
    sublayers: tuple[CrystalSublayer, ...],
    cryst: CrystalSpec,
    dye_w: float,
    base_sens: float,
    is_negative: bool = False,
) -> np.ndarray:
    """Evaluate exact Campbell transmittance-averaged net optical density for one RGB layer."""
    rho_c, base_crystal_area, base_cloud_area = _layer_campbell_areas(layer, cryst)
    threshold = max(1, cryst.photon_threshold)
    exp_col = np.asarray(exposures, dtype=np.float64)[:, None]
    total = np.zeros(exp_col.shape[0], dtype=np.float64)
    for sub in sublayers:
        rf2 = sub.radius_factor**2
        tier_ein = _ein_cut(_LN10 * dye_w * sub.radius_factor)
        mu = exp_col * (base_sens * sub.sensitivity_factor * rf2) * base_crystal_area[None, :]
        surv = pdtr(threshold - 1, np.maximum(mu, 0.0))
        prob = (1.0 - surv) if is_negative else surv
        total += sub.weight * rf2 * np.mean(prob * base_cloud_area[None, :], axis=1) * tier_ein
    return (rho_c / _LN10) * total


def _solve_channel_calibration(
    layer: LayerCrystalSpec,
    *,
    sublayers: tuple[CrystalSublayer, ...],
    cryst: CrystalSpec,
    net_dmax: float,
    midgray_target: float,
    is_negative: bool = False,
) -> tuple[float, float]:
    """Solve `(dye_weight, base_sensitivity)` for one RGB layer via Campbell's theorem."""
    rho_c, base_crystal_area, base_cloud_area = _layer_campbell_areas(layer, cryst)
    mean_base_cloud = float(np.mean(base_cloud_area))
    threshold = max(1, cryst.photon_threshold)

    def _dmax_density(weight: float) -> float:
        total = sum(
            sub.weight * (sub.radius_factor**2) * _ein_cut(_LN10 * weight * sub.radius_factor)
            for sub in sublayers
        )
        return (rho_c / _LN10) * mean_base_cloud * total

    dye_weight = _solve_monotone_root(_dmax_density, net_dmax, low=1e-4, high=10.0)
    tier_eins = tuple(_ein_cut(_LN10 * dye_weight * sub.radius_factor) for sub in sublayers)

    def _midgray_density(log_eta: float) -> float:
        eta = math.exp(log_eta)
        total = 0.0
        for idx, sub in enumerate(sublayers):
            rf2 = sub.radius_factor**2
            mu = eta * sub.sensitivity_factor * rf2 * base_crystal_area * 0.18
            surv = pdtr(threshold - 1, np.maximum(mu, 0.0))
            prob = (1.0 - surv) if is_negative else surv
            total += sub.weight * rf2 * float(np.mean(prob * base_cloud_area)) * tier_eins[idx]
        return (rho_c / _LN10) * total

    mean_area = max(math.pi * (layer.mean_radius_um**2), 1e-4)
    log_guess = math.log(max(float(threshold) / (0.18 * mean_area), 1.0))
    # E-6 reversal decreases density with sensitivity; C-41 negative increases density.
    log_eta = _solve_monotone_root(
        _midgray_density,
        midgray_target,
        low=log_guess - 3.0,
        high=log_guess + 3.0,
        decreasing=not is_negative,
    )
    return dye_weight, math.exp(log_eta)


def _build_campbell_macro_luts(
    stock: FilmStock,
    dye_weights: tuple[float, float, float],
    base_sens: tuple[float, float, float],
) -> tuple[mx.array, mx.array]:
    """Precompute `(3, N)` exact Campbell mean OD and variance-area (`OD^2 * um^2`) lookup LUTs."""
    cryst = stock.crystals
    threshold = max(1, cryst.photon_threshold)
    is_neg = stock.is_negative
    exposures = np.power(
        10.0, np.linspace(_CAMPBELL_LOG10_E_MIN, _CAMPBELL_LOG10_E_MAX, _CAMPBELL_LUT_BINS)
    )[:, None]
    mean_luts = np.zeros((3, _CAMPBELL_LUT_BINS), dtype=np.float32)
    var_luts = np.zeros((3, _CAMPBELL_LUT_BINS), dtype=np.float32)

    for ch in range(3):
        rho_c, base_crystal_area, base_cloud_area = _layer_campbell_areas(
            cryst.layers_rgb[ch], cryst
        )
        mean_acc = np.zeros(_CAMPBELL_LUT_BINS, dtype=np.float64)
        var_acc = np.zeros(_CAMPBELL_LUT_BINS, dtype=np.float64)
        for sub in cryst.sublayers_rgb[ch]:
            rf2 = sub.radius_factor**2
            tier_ein = _ein_cut(_LN10 * dye_weights[ch] * sub.radius_factor)
            cloud_mass_z = (rf2 * base_cloud_area * tier_ein) / _LN10  # OD * um^2
            mu = (
                exposures
                * (base_sens[ch] * sub.sensitivity_factor * rf2)
                * base_crystal_area[None, :]
            )
            surv = pdtr(threshold - 1, np.maximum(mu, 0.0))
            prob = (1.0 - surv) if is_neg else surv
            mean_acc += sub.weight * np.mean(prob * cloud_mass_z[None, :], axis=1)
            var_acc += sub.weight * np.mean(prob * (cloud_mass_z[None, :] ** 2), axis=1)
        mean_luts[ch] = (rho_c * mean_acc).astype(np.float32)
        var_luts[ch] = (rho_c * var_acc).astype(np.float32)

    mean_mx = mx.array(mean_luts.reshape(-1))
    var_mx = mx.array(var_luts.reshape(-1))
    mx.eval(mean_mx, var_mx)
    return mean_mx, var_mx


def calibrate_stock_crystals(stock: FilmStock) -> CalibratedCrystalParams:
    """Analytically calibrate per-crystal dye yield and quantum sensitivity via Campbell's theorem.

    Solves the exact infinite-emulsion transmittance-averaged optical density equations at peak
    dye (`E=0` for E-6, `E=inf` for C-41 -> `net_dmax_rgb`) and at `E=0.18`
    (`midgray_density_target_rgb`) in float64 quadrature, completely decoupled from
    `pixel_pitch_um`, `samples_per_pixel`, patch size, and random seed.
    """
    net_dmax_rgb = stock.net_dmax_rgb
    cryst = stock.crystals
    is_neg = stock.is_negative

    solved = [
        _solve_channel_calibration(
            cryst.layers_rgb[ch],
            sublayers=cryst.sublayers_rgb[ch],
            cryst=cryst,
            net_dmax=net_dmax_rgb[ch],
            midgray_target=cryst.midgray_density_target_rgb[ch],
            is_negative=is_neg,
        )
        for ch in range(3)
    ]
    final_dye_w = (float(solved[0][0]), float(solved[1][0]), float(solved[2][0]))
    final_sens = (float(solved[0][1]), float(solved[1][1]), float(solved[2][1]))
    (
        layer_params_mx,
        tier_params_mx,
        sublayer_cdf_mx,
        poisson_cdf_mx,
        ein_inv_lut_mx,
        y_max,
    ) = _pack_kernel_tables(stock, final_dye_w, final_sens)
    campbell_mean_mx, campbell_var_mx = _build_campbell_macro_luts(stock, final_dye_w, final_sens)

    area_35mm_um2 = 36_000.0 * 24_000.0
    crystals_per_cell_sum = sum(layer.crystals_per_cell for layer in cryst.layers_rgb)
    total_crystals = int(round(area_35mm_um2 / (cryst.cell_size_um**2) * crystals_per_cell_sum))

    return CalibratedCrystalParams(
        dye_weights_rgb=final_dye_w,
        base_sensitivities_rgb=final_sens,
        layer_params_mx=layer_params_mx,
        tier_params_mx=tier_params_mx,
        sublayer_cdf_mx=sublayer_cdf_mx,
        poisson_cdf_mx=poisson_cdf_mx,
        ein_inv_lut_mx=ein_inv_lut_mx,
        ein_inv_y_max=y_max,
        estimated_crystals_35mm=total_crystals,
        campbell_mean_od_lut_mx=campbell_mean_mx,
        campbell_var_area_lut_mx=campbell_var_mx,
    )


def predict_analytic_hd_cmy(
    exposures: np.ndarray,
    *,
    stock: FilmStock,
    sublayers_rgb: tuple[
        tuple[CrystalSublayer, ...],
        tuple[CrystalSublayer, ...],
        tuple[CrystalSublayer, ...],
    ],
    net_dmax_rgb: tuple[float, float, float],
) -> np.ndarray:
    """Predict infinite-emulsion net CMY densities across 1D neutral exposures with 0D chemistry."""
    exp_arr = np.asarray(exposures, dtype=np.float64).reshape(-1)
    active_cryst = replace(stock.crystals, sublayers=sublayers_rgb[1], sublayers_rgb=sublayers_rgb)
    active_stock = replace(stock, crystals=active_cryst)
    is_neg = stock.is_negative

    solved = [
        _solve_channel_calibration(
            active_cryst.layers_rgb[ch],
            sublayers=sublayers_rgb[ch],
            cryst=active_cryst,
            net_dmax=net_dmax_rgb[ch],
            midgray_target=active_cryst.midgray_density_target_rgb[ch],
            is_negative=is_neg,
        )
        for ch in range(3)
    ]
    base_sens_rgb = (float(solved[0][1]), float(solved[1][1]), float(solved[2][1]))
    eff_exposures = exp_arr * uniform_first_developer_activity(exp_arr, active_stock, base_sens_rgb)

    return np.column_stack(
        [
            _layer_campbell_density(
                eff_exposures,
                layer=active_cryst.layers_rgb[ch],
                sublayers=sublayers_rgb[ch],
                cryst=active_cryst,
                dye_w=solved[ch][0],
                base_sens=solved[ch][1],
                is_negative=is_neg,
            )
            for ch in range(3)
        ]
    )


def _factor_sample_grid(n_samples: int) -> tuple[int, int]:
    """Factor `n_samples <= 64` into `(grid_x, grid_y)` with aspect <= 2, or `(0, 0)`."""
    if n_samples < 1 or n_samples > 64:
        return 0, 0
    best: tuple[int, int] | None = None
    for grid_y in range(1, int(math.isqrt(n_samples)) + 1):
        if n_samples % grid_y == 0:
            grid_x = n_samples // grid_y
            if grid_x <= 2 * grid_y:
                best = (grid_x, grid_y)
    return best if best is not None else (0, 0)


def _snap_factorable_samples(target_samples: int, min_samples: int) -> int:
    """Snap an auto-scaled coarse-pitch sample count to the nearest clean rectangular product."""
    candidates = [c for c in range(min_samples, 65) if _factor_sample_grid(c) != (0, 0)]
    if not candidates:
        return min(64, max(1, target_samples))
    return min(candidates, key=lambda c: (abs(c - target_samples), -c))


def _choose_splat_threadgroup(n_samples: int) -> tuple[int, int]:
    """Select the largest power-of-2 `(tg_x, tg_y)` fitting within 256 threads and SRAM limits."""
    best = (1, 1)
    best_area = 1
    for tg_x in (1, 2, 4, 8, 16):
        for tg_y in (1, 2, 4, 8, 16):
            if tg_x < tg_y:
                continue
            area = tg_x * tg_y
            if area > 256 or area * n_samples > _MAX_SPLAT_SUBSAMPLES:
                continue
            better_aspect = area == best_area and abs(tg_x - tg_y) < abs(best[0] - best[1])
            if area > best_area or better_aspect:
                best = (tg_x, tg_y)
                best_area = area
    return best


def _plan_dispatch(
    stock: FilmStock,
    calibrated: CalibratedCrystalParams,
    *,
    pixel_pitch_um: float,
    samples_per_pixel: int,
    tile_size: int,
) -> _DispatchPlan:
    """Select splat vs. gather mode, threadgroup geometry, halo width, and watchdog-safe tiles."""
    base_samples = max(1, int(samples_per_pixel))
    if pixel_pitch_um > 6.0:
        area_ratio = (pixel_pitch_um / 6.0) ** 2
        raw_eff = min(64, max(base_samples, round(base_samples * area_ratio)))
        effective_samples = _snap_factorable_samples(raw_eff, base_samples)
    else:
        effective_samples = base_samples

    grid_x, grid_y = _factor_sample_grid(effective_samples)
    cryst = stock.crystals
    max_rf = max(sub.radius_factor for subs in cryst.sublayers_rgb for sub in subs)
    max_sigma_dye = max(
        cryst.dye_cloud_sigma_multiplier
        * layer.mean_radius_um
        * max_rf
        * math.exp(2.4 * layer.lognormal_sigma)
        for layer in cryst.layers_rgb
    )
    sub_pitch_um = pixel_pitch_um / math.sqrt(float(effective_samples))
    sigma_sub = min(_SIGMA_SUB_COEFF * sub_pitch_um, _MAX_SIGMA_SUB_UM)
    max_r_cut_um = math.sqrt(_K_CUT * (max_sigma_dye**2 + sigma_sub**2))

    cand_tg_x, cand_tg_y = _choose_splat_threadgroup(effective_samples)
    splat_halo_px = int(math.ceil(max_r_cut_um / max(pixel_pitch_um, 1e-3))) + 1
    sram_e_pixels = (cand_tg_x + 2 * splat_halo_px) * (cand_tg_y + 2 * splat_halo_px)
    use_splat = (
        grid_x > 0
        and (cand_tg_x * cand_tg_y) >= 32
        and sram_e_pixels <= _MAX_SRAM_E_PIXELS
        and sub_pitch_um <= 0.85 * max_r_cut_um
    )

    crystals_per_cell_sum = sum(layer.crystals_per_cell for layer in cryst.layers_rgb)
    total_rho_c = crystals_per_cell_sum / max(cryst.cell_size_um**2, 1e-6)
    if use_splat:
        tg_x, tg_y = cand_tg_x, cand_tg_y
        halo_px = splat_halo_px
        tg_align = max(tg_x, tg_y)
        splat_area_budget = _MAX_SPLAT_AREA_UM2 * min(1.0, 25.0 / max(total_rho_c, 1e-6))
        area_tile = int(math.sqrt(splat_area_budget) / max(pixel_pitch_um, 1e-3))
        area_tile = max(tg_align, (area_tile // tg_align) * tg_align)
        tile_px = max(64, min(tile_size, area_tile))
    else:
        tg_x, tg_y = 16, 16
        halo_px = 0
        batch_max = 4 if pixel_pitch_um <= 2.0 else 1
        eff_batches = (effective_samples + batch_max - 1) // batch_max
        cells_per_batch = (2.0 * max_r_cut_um / cryst.cell_size_um + 1.0) ** 2
        crystal_work_factor = max(1.0, crystals_per_cell_sum / 45.0)
        gather_tile = int(
            math.sqrt(
                _MAX_GATHER_CELL_OPS / max(eff_batches * cells_per_batch * crystal_work_factor, 1.0)
            )
        )
        gather_tile = max(16, (gather_tile // 16) * 16)
        tile_px = max(64, min(tile_size, gather_tile))

    inv_y_step = float(_EIN_INV_LUT_BINS - 1) / max(calibrated.ein_inv_y_max, 1e-6)
    return _DispatchPlan(
        use_splat=use_splat,
        effective_samples=effective_samples,
        grid_x=grid_x,
        grid_y=grid_y,
        tg_x=tg_x,
        tg_y=tg_y,
        halo_px=halo_px,
        tile_px=tile_px,
        inv_y_step=inv_y_step,
    )


def _dispatch_tile(
    kernel,
    *,
    exp_tile: mx.array,
    dev_tile: mx.array,
    inh_tile: mx.array,
    stock: FilmStock,
    calibrated: CalibratedCrystalParams,
    plan: _DispatchPlan,
    origin_x_um: float,
    origin_y_um: float,
    pixel_pitch_um: float,
    seed: int,
    x0: int,
    y0: int,
    tile_width: int,
    tile_height: int,
    halo_off_x: int,
    halo_off_y: int,
) -> mx.array:
    """Pack per-tile GPU buffers, execute one Metal dispatch, and return `(tile_h, tile_w, 3)`."""
    cryst = stock.crystals
    exp_h, exp_w = dev_tile.shape
    roi = mx.array(
        np.array(
            [
                origin_x_um,
                origin_y_um,
                pixel_pitch_um,
                cryst.cell_size_um,
                cryst.dye_cloud_sigma_multiplier,
                plan.inv_y_step,
            ],
            dtype=np.float32,
        )
    )
    int_params = mx.array(
        np.array(
            [
                tile_width,
                tile_height,
                plan.effective_samples,
                seed,
                max(1, cryst.photon_threshold),
                x0,
                y0,
                plan.grid_x,
                plan.grid_y,
                exp_w,
                exp_h,
                halo_off_x,
                halo_off_y,
            ],
            dtype=np.int32,
        )
    )
    launch_w = ((tile_width + plan.tg_x - 1) // plan.tg_x) * plan.tg_x
    launch_h = ((tile_height + plan.tg_y - 1) // plan.tg_y) * plan.tg_y

    (tile_flat,) = kernel(
        inputs=[
            exp_tile.reshape(-1),
            dev_tile.reshape(-1),
            inh_tile.reshape(-1),
            roi,
            calibrated.layer_params_mx,
            calibrated.tier_params_mx,
            calibrated.sublayer_cdf_mx,
            calibrated.poisson_cdf_mx,
            calibrated.ein_inv_lut_mx,
            int_params,
        ],
        grid=(launch_w, launch_h, 1),
        threadgroup=(plan.tg_x, plan.tg_y, 1),
        output_shapes=[(tile_height * tile_width * 3,)],
        output_dtypes=[mx.float32],
    )
    tile_3d = tile_flat.reshape((tile_height, tile_width, 3))
    return tile_3d


def _simulate_campbell_macro_field(
    actinic_exposure: mx.array,
    dev_activity: mx.array,
    iodide_inhibition: mx.array,
    *,
    stock: FilmStock,
    calibrated: CalibratedCrystalParams,
    pixel_pitch_um: float,
    seed: int,
    strip_rows: int = 2048,
) -> mx.array:
    """Synthesize O(1) macro-pitch CMY optical density via exact Campbell cumulant shot noise."""
    assert calibrated.campbell_mean_od_lut_mx is not None
    assert calibrated.campbell_var_area_lut_mx is not None
    kernel = _get_campbell_kernel()
    height, width, _ = actinic_exposure.shape
    inv_log_step = float(_CAMPBELL_LUT_BINS - 1) / (_CAMPBELL_LOG10_E_MAX - _CAMPBELL_LOG10_E_MIN)
    inv_pixel_area = 1.0 / max(float(pixel_pitch_um) ** 2, 1e-6)

    crystals = stock.crystals
    sub_pitch_um = float(pixel_pitch_um) / math.sqrt(12.0)
    sigma_sub = min(_SIGMA_SUB_COEFF * sub_pitch_um, _MAX_SIGMA_SUB_UM)
    two_sqrt_pi = 2.0 * math.sqrt(math.pi)
    overlap_weights: list[float] = []
    for layer in crystals.layers_rgb:
        sigma_cloud = (
            crystals.dye_cloud_sigma_multiplier
            * layer.mean_radius_um
            * math.exp(0.5 * (layer.lognormal_sigma**2))
        )
        sigma_eff = math.hypot(sigma_cloud, sigma_sub)
        ratio = float(pixel_pitch_um) / max(sigma_eff, 1e-4)
        w1 = (sigma_eff / (two_sqrt_pi * max(float(pixel_pitch_um), 1e-4))) * (
            1.0 - math.exp(-0.5 * ratio * ratio)
        )
        overlap_weights.append(min(0.25, max(0.0, w1)))

    float_params = mx.array(
        np.array(
            [
                _CAMPBELL_LOG10_E_MIN,
                inv_log_step,
                inv_pixel_area,
                overlap_weights[0],
                overlap_weights[1],
                overlap_weights[2],
            ],
            dtype=np.float32,
        )
    )

    strips: list[mx.array] = []
    for row_start in range(0, height, strip_rows):
        row_end = min(row_start + strip_rows, height)
        strip_h = row_end - row_start
        n_pixels = strip_h * width
        exp_chunk = (
            actinic_exposure
            if (row_start == 0 and row_end == height)
            else actinic_exposure[row_start:row_end]
        )
        dev_chunk = (
            dev_activity
            if (row_start == 0 and row_end == height)
            else dev_activity[row_start:row_end]
        )
        inh_chunk = (
            iodide_inhibition
            if (row_start == 0 and row_end == height)
            else iodide_inhibition[row_start:row_end]
        )
        int_params = mx.array(
            np.array([n_pixels, width, seed, _CAMPBELL_LUT_BINS, row_start], dtype=np.int32)
        )
        (flat_out,) = kernel(
            inputs=[
                mx.contiguous(exp_chunk).reshape(-1),
                mx.contiguous(dev_chunk).reshape(-1),
                mx.contiguous(inh_chunk).reshape(-1),
                calibrated.campbell_mean_od_lut_mx,
                calibrated.campbell_var_area_lut_mx,
                float_params,
                int_params,
            ],
            grid=(n_pixels, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_pixels * 3,)],
            output_dtypes=[mx.float32],
        )
        strip_3d = flat_out.reshape((strip_h, width, 3))
        mx.eval(strip_3d)
        strips.append(strip_3d)

    if len(strips) == 1:
        return strips[0]
    result = mx.concatenate(strips, axis=0)
    mx.eval(result)
    return result


def simulate_crystals_and_dye_clouds(
    actinic_exposure: mx.array,
    dev_activity: mx.array,
    iodide_inhibition: mx.array,
    *,
    stock: FilmStock,
    calibrated: CalibratedCrystalParams,
    origin_x_um: float,
    origin_y_um: float,
    pixel_pitch_um: float,
    samples_per_pixel: int = 12,
    seed: int = 20261215,
    tile_size: int = 1280,
    grain_engine: GrainEngine = DEFAULT_GRAIN_ENGINE,
) -> mx.array:
    """Run procedural AgBrI crystal exposure and CMY dye-cloud synthesis on Metal GPU.

    Dispatches strictly according to `grain_engine`:
    - `'exact'` (default): per-crystal simulation using cooperative threadgroup SRAM splatting
      for standard film pitches or batched gather for microscopy, previews, and prime spp.
    - `'campbell'`: O(1) per-pixel log-normal shot noise drawn from exact precomputed Campbell
      mean OD and variance-area tables (independent of crystal count and `samples_per_pixel`).
    """
    engine = validate_grain_engine(grain_engine)
    if engine == "campbell":
        return _simulate_campbell_macro_field(
            actinic_exposure,
            dev_activity,
            iodide_inhibition,
            stock=stock,
            calibrated=calibrated,
            pixel_pitch_um=pixel_pitch_um,
            seed=seed,
        )

    height, width, _ = actinic_exposure.shape
    plan = _plan_dispatch(
        stock,
        calibrated,
        pixel_pitch_um=pixel_pitch_um,
        samples_per_pixel=samples_per_pixel,
        tile_size=tile_size,
    )
    kernel = _get_crystal_kernel(
        "splat" if plan.use_splat else "gather", is_negative=stock.is_negative
    )
    out_tiles_y: list[mx.array] = []

    max_tiles_per_flush = 4 if plan.use_splat else 1
    for y0 in range(0, height, plan.tile_px):
        y1 = min(y0 + plan.tile_px, height)
        ey0 = max(0, y0 - plan.halo_px)
        ey1 = min(height, y1 + plan.halo_px)
        row_tiles: list[mx.array] = []
        pending_eval: list[mx.array] = []

        for x0 in range(0, width, plan.tile_px):
            x1 = min(x0 + plan.tile_px, width)
            ex0 = max(0, x0 - plan.halo_px)
            ex1 = min(width, x1 + plan.halo_px)
            tile_3d = _dispatch_tile(
                kernel,
                exp_tile=mx.contiguous(actinic_exposure[ey0:ey1, ex0:ex1, :]),
                dev_tile=mx.contiguous(dev_activity[ey0:ey1, ex0:ex1]),
                inh_tile=mx.contiguous(iodide_inhibition[ey0:ey1, ex0:ex1, :]),
                stock=stock,
                calibrated=calibrated,
                plan=plan,
                origin_x_um=origin_x_um,
                origin_y_um=origin_y_um,
                pixel_pitch_um=pixel_pitch_um,
                seed=seed,
                x0=x0,
                y0=y0,
                tile_width=x1 - x0,
                tile_height=y1 - y0,
                halo_off_x=x0 - ex0,
                halo_off_y=y0 - ey0,
            )
            row_tiles.append(tile_3d)
            pending_eval.append(tile_3d)
            if len(pending_eval) >= max_tiles_per_flush:
                mx.eval(*pending_eval)
                pending_eval.clear()

        if pending_eval:
            mx.eval(*pending_eval)
        row_out = mx.concatenate(row_tiles, axis=1) if len(row_tiles) > 1 else row_tiles[0]
        mx.eval(row_out)
        del row_tiles, pending_eval
        out_tiles_y.append(row_out)

    result = mx.concatenate(out_tiles_y, axis=0) if len(out_tiles_y) > 1 else out_tiles_y[0]
    mx.eval(result)
    return result
