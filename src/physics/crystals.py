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
from scipy.optimize import brentq, minimize
from scipy.special import exp1, pdtr

from src.physics.chemistry import uniform_first_developer_activity
from src.physics.readout import ReadoutTables, build_spectral_densitometer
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
    fn: Callable[[float], float],
    target: float,
    lo: float,
    hi: float,
    *,
    decreasing: bool = False,
) -> float:
    """Solve `fn(x) == target` for a monotone scalar function via bracket expansion and `brentq`."""
    sign = -1.0 if decreasing else 1.0

    def _residual(x: float) -> float:
        return sign * (fn(x) - target)

    span = max(hi - lo, 1.0)
    for _ in range(32):
        if _residual(lo) > 0.0:
            lo -= span
            span *= 2.0
            continue
        if _residual(hi) < 0.0:
            hi += span
            span *= 2.0
            continue
        break
    return float(brentq(_residual, lo, hi, xtol=1e-12, rtol=1e-12))


def _ein_cut_inv(y: float) -> float:
    """Invert `_ein_cut(x) == y` on `y >= 0`."""
    if y <= 0.0:
        return 0.0
    return _solve_monotone_root(_ein_cut, y, 0.0, max(1.0, y / (1.0 - _U_MIN)))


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
        ch_eins = [_ein_cut(_LN10 * dye_weights[ch] * rf) for rf in r_factors]
        ein_values.extend(ch_eins)
        tier_list.extend([float(rf) for rf in r_factors])
        tier_list.extend([float(math.pi * base_sens[ch] * sf) for sf in s_factors])
        tier_list.extend([float(ev) for ev in ch_eins])
        w0 = subs[0].weight
        cdf_list.extend([float(w0), float(w0 + subs[1].weight)])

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
    layer: LayerCrystalSpec,
    sublayers: tuple[CrystalSublayer, ...],
    cryst: CrystalSpec,
    dye_w: float,
    base_sens: float,
    *,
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
    sublayers: tuple[CrystalSublayer, ...],
    cryst: CrystalSpec,
    net_dmax: float,
    midgray_target: float,
    *,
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

    dye_weight = _solve_monotone_root(_dmax_density, net_dmax, 1e-4, 10.0)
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
        log_guess - 3.0,
        log_guess + 3.0,
        decreasing=not is_negative,
    )
    return dye_weight, math.exp(log_eta)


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
            cryst.sublayers_rgb[ch],
            cryst,
            net_dmax_rgb[ch],
            cryst.midgray_density_target_rgb[ch],
            is_negative=is_neg,
        )
        for ch in range(3)
    ]
    final_dye_w = (float(solved[0][0]), float(solved[1][0]), float(solved[2][0]))
    final_sens = (float(solved[0][1]), float(solved[1][1]), float(solved[2][1]))
    lp, tp, cdf, pcdf, ein_lut, y_max = _pack_kernel_tables(stock, final_dye_w, final_sens)

    area_35mm_um2 = 36_000.0 * 24_000.0
    crystals_per_cell_sum = sum(layer.crystals_per_cell for layer in cryst.layers_rgb)
    total_crystals = int(round(area_35mm_um2 / (cryst.cell_size_um**2) * crystals_per_cell_sum))

    return CalibratedCrystalParams(
        dye_weights_rgb=final_dye_w,
        base_sensitivities_rgb=final_sens,
        layer_params_mx=lp,
        tier_params_mx=tp,
        sublayer_cdf_mx=cdf,
        poisson_cdf_mx=pcdf,
        ein_inv_lut_mx=ein_lut,
        ein_inv_y_max=y_max,
        estimated_crystals_35mm=total_crystals,
    )


@dataclass(frozen=True)
class CrystalSublayerFitResult:
    """Result of fitting crystal speed sub-layers to digitized manufacturer H&D curves."""

    sublayers: tuple[CrystalSublayer, ...]
    d_max_target: float
    midgray_log10_h: float
    rms_od_rgb: tuple[float, float, float]
    max_abs_od_rgb: tuple[float, float, float]


def _predict_analytic_hd_cmy(
    exposures: np.ndarray,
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
    active_cryst = replace(
        stock.crystals, sublayers=sublayers_rgb[1], sublayers_rgb=sublayers_rgb
    )
    active_stock = replace(stock, crystals=active_cryst)
    is_neg = stock.is_negative

    solved = [
        _solve_channel_calibration(
            active_cryst.layers_rgb[ch],
            sublayers_rgb[ch],
            active_cryst,
            net_dmax_rgb[ch],
            active_cryst.midgray_density_target_rgb[ch],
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
                active_cryst.layers_rgb[ch],
                sublayers_rgb[ch],
                active_cryst,
                solved[ch][0],
                solved[ch][1],
                is_negative=is_neg,
            )
            for ch in range(3)
        ]
    )


def fit_stock_sublayers_to_datasheet(
    stock: FilmStock,
    readout_tables: ReadoutTables,
    *,
    maxiter: int = 800,
) -> CrystalSublayerFitResult:
    """Fit crystal speed sub-layer parameters to `stock.characteristic_curves` via Nelder-Mead.

    Optimizes sub-layer weights, relative speed sensitivities, physical `midgray_log10_h`, and
    `net_dmax` against ISO 5-3 spectral densitometry over the active dynamic range while keeping
    `midgray_density_target` and `radius_factor` anchored to preserve ISO 10508 granularity.
    """
    cc = stock.characteristic_curves
    if cc is None:
        raise ValueError(f"Stock '{stock.key}' has no digitized characteristic_curves to fit")
    if len(stock.crystals.sublayers) != 3:
        n_subs = len(stock.crystals.sublayers)
        raise ValueError(f"fit_stock_sublayers_to_datasheet expects 3 sublayers, got {n_subs}")

    densitometer = build_spectral_densitometer(stock, readout_tables)
    lh_ds = np.asarray(cc.log10_h, dtype=np.float64)
    d_ds = np.column_stack([np.asarray(ch, dtype=np.float64) for ch in cc.density_rgb])
    dmax_ref = np.max(d_ds, axis=0)
    dmin_ref = np.min(d_ds, axis=0)
    if stock.is_negative:
        active_mask = (d_ds >= dmin_ref[None, :] + 0.10) & (d_ds <= dmax_ref[None, :] - 0.10)
    else:
        active_mask = (d_ds >= 0.30) & (d_ds <= 3.00)
    mean_dmin = stock.mean_d_min
    dmax_floor = 0.6 if stock.is_negative else 1.8

    slow0, med0, fast0 = stock.crystals.sublayers
    x0 = np.array(
        [
            slow0.weight,
            fast0.weight,
            math.log(max(slow0.sensitivity_factor, 0.05)),
            math.log(max(fast0.sensitivity_factor, 1.10)),
            cc.midgray_log10_h,
            stock.net_dmax,
        ],
        dtype=np.float64,
    )

    def _unpack(
        params: np.ndarray,
    ) -> tuple[tuple[CrystalSublayer, ...], float, float] | None:
        w_slow, w_fast = float(params[0]), float(params[1])
        w_med = 1.0 - w_slow - w_fast
        sf_slow, sf_fast = math.exp(float(params[2])), math.exp(float(params[3]))
        midgray_lh, cand_net_dmax = float(params[4]), float(params[5])
        if not (
            w_slow >= 0.05
            and w_fast >= 0.05
            and w_med >= 0.05
            and 0.02 <= sf_slow <= 0.90
            and 1.10 <= sf_fast <= 25.0
            and (lh_ds[0] + 0.1) <= midgray_lh <= (lh_ds[-1] - 0.1)
            and dmax_floor <= cand_net_dmax <= 4.5
        ):
            return None
        cand_subs = (
            CrystalSublayer(slow0.name, w_slow, slow0.radius_factor, sf_slow),
            CrystalSublayer(med0.name, w_med, 1.0, 1.0),
            CrystalSublayer(fast0.name, w_fast, fast0.radius_factor, sf_fast),
        )
        return cand_subs, midgray_lh, cand_net_dmax

    def _predict_status_density(
        subs: tuple[CrystalSublayer, ...], midgray_lh: float, cand_net_dmax: float
    ) -> np.ndarray:
        exposures = 0.18 * np.power(10.0, lh_ds - midgray_lh)
        cmy_net = _predict_analytic_hd_cmy(
            exposures,
            stock,
            (subs, subs, subs),
            (cand_net_dmax, cand_net_dmax, cand_net_dmax),
        )
        return densitometer.status_density(cmy_net, status=cc.densitometry)

    def _objective(params: np.ndarray) -> float:
        unpacked = _unpack(params)
        if unpacked is None:
            return 1e6
        cand_subs, midgray_lh, cand_net_dmax = unpacked
        d_pred = _predict_status_density(cand_subs, midgray_lh, cand_net_dmax)
        curve_mse = float(np.mean((d_pred[active_mask] - d_ds[active_mask]) ** 2))
        dmax_pred = densitometer.status_density(
            np.full((1, 3), cand_net_dmax, dtype=np.float64), status=cc.densitometry
        )[0]
        dmax_mse = float(np.mean((dmax_pred - dmax_ref) ** 2))
        return curve_mse + 0.1 * dmax_mse

    res = minimize(
        _objective,
        x0,
        method="Nelder-Mead",
        options={"maxiter": int(maxiter), "xatol": 1e-4, "fatol": 1e-6},
    )
    unpacked = _unpack(res.x) or _unpack(x0)
    assert unpacked is not None
    best_subs, best_midgray_lh, best_net_dmax = unpacked
    d_pred = _predict_status_density(best_subs, best_midgray_lh, best_net_dmax)

    ch_diffs = [d_pred[active_mask[:, ch], ch] - d_ds[active_mask[:, ch], ch] for ch in range(3)]
    rms_rgb = tuple(float(np.sqrt(np.mean(d * d))) if d.size else 0.0 for d in ch_diffs)
    max_rgb = tuple(float(np.max(np.abs(d))) if d.size else 0.0 for d in ch_diffs)

    return CrystalSublayerFitResult(
        sublayers=best_subs,
        d_max_target=float(best_net_dmax + mean_dmin),
        midgray_log10_h=float(best_midgray_lh),
        rms_od_rgb=(rms_rgb[0], rms_rgb[1], rms_rgb[2]),
        max_abs_od_rgb=(max_rgb[0], max_rgb[1], max_rgb[2]),
    )


def _factor_sample_grid(n_samples: int) -> tuple[int, int]:
    """Factor `n_samples <= 64` into `(grid_x, grid_y)` with aspect <= 2, or `(0, 0)`."""
    if n_samples < 1 or n_samples > 64:
        return 0, 0
    best: tuple[int, int] | None = None
    for gy in range(1, int(math.isqrt(n_samples)) + 1):
        if n_samples % gy == 0:
            gx = n_samples // gy
            if gx <= 2 * gy:
                best = (gx, gy)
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

    if use_splat:
        tg_x, tg_y = cand_tg_x, cand_tg_y
        halo_px = splat_halo_px
        tg_align = max(tg_x, tg_y)
        area_tile = int(math.sqrt(_MAX_SPLAT_AREA_UM2) / max(pixel_pitch_um, 1e-3))
        area_tile = max(tg_align, (area_tile // tg_align) * tg_align)
        tile_px = max(64, min(tile_size, area_tile))
    else:
        tg_x, tg_y = 16, 16
        halo_px = 0
        batch_max = 4 if pixel_pitch_um <= 2.0 else 1
        eff_batches = (effective_samples + batch_max - 1) // batch_max
        cells_per_batch = (2.0 * max_r_cut_um / cryst.cell_size_um + 1.0) ** 2
        gather_tile = int(math.sqrt(_MAX_GATHER_CELL_OPS / max(eff_batches * cells_per_batch, 1.0)))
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
    exp_tile: mx.array,
    dev_tile: mx.array,
    inh_tile: mx.array,
    stock: FilmStock,
    calibrated: CalibratedCrystalParams,
    plan: _DispatchPlan,
    *,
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
    ip = mx.array(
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
            ip,
        ],
        grid=(launch_w, launch_h, 1),
        threadgroup=(plan.tg_x, plan.tg_y, 1),
        output_shapes=[(tile_height * tile_width * 3,)],
        output_dtypes=[mx.float32],
    )
    tile_3d = tile_flat.reshape((tile_height, tile_width, 3))
    mx.eval(tile_3d)
    return tile_3d


def simulate_crystals_and_dye_clouds(
    actinic_exposure: mx.array,
    dev_activity: mx.array,
    iodide_inhibition: mx.array,
    stock: FilmStock,
    calibrated: CalibratedCrystalParams,
    origin_x_um: float,
    origin_y_um: float,
    pixel_pitch_um: float,
    samples_per_pixel: int = 12,
    seed: int = 20261215,
    tile_size: int = 1280,
) -> mx.array:
    """Run tiled procedural AgBrI crystal exposure and E-6 CMY dye-cloud synthesis on Metal GPU.

    Uses cooperative threadgroup SRAM fixed-point atomic splatting for full-resolution film
    formats (`apsc`, `35mm`, `645`), and exact batched gather for sub-micron microscopy, coarse
    previews, sparse pitches, or non-factorable sample counts. Both paths share identical
    Campbell `Ein_cut` Beer-Lambert physics from `src/physics/shaders/crystals_common.metal`.
    """
    height, width, _ = actinic_exposure.shape
    plan = _plan_dispatch(stock, calibrated, pixel_pitch_um, samples_per_pixel, tile_size)
    kernel = _get_crystal_kernel(
        "splat" if plan.use_splat else "gather", is_negative=stock.is_negative
    )
    out_tiles_y: list[mx.array] = []

    for y0 in range(0, height, plan.tile_px):
        y1 = min(y0 + plan.tile_px, height)
        ey0 = max(0, y0 - plan.halo_px)
        ey1 = min(height, y1 + plan.halo_px)
        row_tiles: list[mx.array] = []

        for x0 in range(0, width, plan.tile_px):
            x1 = min(x0 + plan.tile_px, width)
            ex0 = max(0, x0 - plan.halo_px)
            ex1 = min(width, x1 + plan.halo_px)
            tile_3d = _dispatch_tile(
                kernel,
                mx.contiguous(actinic_exposure[ey0:ey1, ex0:ex1, :]),
                mx.contiguous(dev_activity[ey0:ey1, ex0:ex1]),
                mx.contiguous(iodide_inhibition[ey0:ey1, ex0:ex1, :]),
                stock,
                calibrated,
                plan,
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

        row_out = mx.concatenate(row_tiles, axis=1) if len(row_tiles) > 1 else row_tiles[0]
        mx.eval(row_out)
        del row_tiles
        out_tiles_y.append(row_out)

    result = mx.concatenate(out_tiles_y, axis=0) if len(out_tiles_y) > 1 else out_tiles_y[0]
    mx.eval(result)
    return result
