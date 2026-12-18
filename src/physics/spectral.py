"""Stage 1: 36-band (380-730 nm) spectral upsampling, sensitization LUTs, and shared colorimetry."""

from __future__ import annotations

import warnings
import weakref
from dataclasses import dataclass
from typing import Literal

import mlx.core as mx
import numpy as np

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import colour

from src.utils.stocks import FilmStock, SensitivityBand

WAVELENGTHS_NM = np.arange(380.0, 740.0, 10.0, dtype=np.float64)

InputColorSpace = Literal["rec2020", "srgb"]
VALID_INPUT_COLOR_SPACES: tuple[InputColorSpace, ...] = ("rec2020", "srgb")

# Reference CIE D65 2-degree white point shared across sRGB, Display P3, and Rec.2020 matrices
# so neutral grays (R == G == B) map identically across every RGB space to float64 precision.
D65_WHITE_XYZ = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)


def _rgb_to_xyz_matrix(
    primaries_xy: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    white_xyz: np.ndarray = D65_WHITE_XYZ,
) -> np.ndarray:
    """Compute the exact 3x3 linear RGB -> CIE XYZ matrix from primary xy coordinates and white."""
    xs = np.array([p[0] for p in primaries_xy], dtype=np.float64)
    ys = np.array([p[1] for p in primaries_xy], dtype=np.float64)
    prim_mat = np.stack([xs / ys, np.ones(3, dtype=np.float64), (1.0 - xs - ys) / ys], axis=0)
    scales = np.linalg.solve(prim_mat, white_xyz)
    return prim_mat * scales[None, :]


# Standard sRGB (IEC 61966-2-1, D65) <-> CIE XYZ matrices
SRGB_TO_XYZ_D65 = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
XYZ_D65_TO_SRGB = np.linalg.inv(SRGB_TO_XYZ_D65)

# Wide-gamut ITU-R BT.2020 (Rec.2020, D65) <-> CIE XYZ matrices
REC2020_TO_XYZ_D65 = _rgb_to_xyz_matrix(((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)))
XYZ_D65_TO_REC2020 = np.linalg.inv(REC2020_TO_XYZ_D65)

# Wide-gamut Display P3 (SMPTE RP 431-2 primaries, D65 white) <-> CIE XYZ matrices
DISPLAY_P3_TO_XYZ_D65 = _rgb_to_xyz_matrix(((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)))
XYZ_D65_TO_DISPLAY_P3 = np.linalg.inv(DISPLAY_P3_TO_XYZ_D65)

# Exact inter-space conversion matrices (row sums == 1.0 for exact neutral preservation)
SRGB_TO_REC2020 = XYZ_D65_TO_REC2020 @ SRGB_TO_XYZ_D65
REC2020_TO_SRGB = XYZ_D65_TO_SRGB @ REC2020_TO_XYZ_D65
SRGB_TO_DISPLAY_P3 = XYZ_D65_TO_DISPLAY_P3 @ SRGB_TO_XYZ_D65
DISPLAY_P3_TO_SRGB = XYZ_D65_TO_SRGB @ DISPLAY_P3_TO_XYZ_D65
REC2020_TO_DISPLAY_P3 = XYZ_D65_TO_DISPLAY_P3 @ REC2020_TO_XYZ_D65
DISPLAY_P3_TO_REC2020 = XYZ_D65_TO_REC2020 @ DISPLAY_P3_TO_XYZ_D65

# Process-wide cache of stock-independent Jakob & Hanika (2019) polynomial coefficients and
# MacAdam emissive amplitude scales keyed by `(color_space, lut_size)`.
_JAKOB2019_COEFFS_CACHE: dict[tuple[InputColorSpace, int], tuple[np.ndarray, np.ndarray]] = {}


def linear_srgb_to_rec2020(linear_srgb: np.ndarray) -> np.ndarray:
    """Convert linear D65 sRGB radiance to linear D65 Rec.2020 without gamut clipping."""
    arr = np.asarray(linear_srgb, dtype=np.float32)
    mat = SRGB_TO_REC2020.astype(np.float32).T
    return np.maximum(arr @ mat, 0.0).astype(np.float32)


@dataclass(frozen=True)
class SpectralTables:
    """Pre-integrated 36-band Stage 1 spectral sensitization lookup structures for GPU execution."""

    wavelengths_nm: np.ndarray
    sensitivity_curves_rgb: np.ndarray
    rgb_to_actinic_matrix: np.ndarray
    rgb_to_actinic_lut: np.ndarray
    input_color_space: InputColorSpace = "rec2020"


def _asymmetric_gaussian(
    wl: np.ndarray, peak_nm: float, sigma_short_nm: float, sigma_long_nm: float
) -> np.ndarray:
    """Evaluate a smooth two-sided Gaussian spectral lobe at wavelengths `wl`."""
    sigma = np.where(wl <= peak_nm, sigma_short_nm, sigma_long_nm)
    return np.exp(-0.5 * ((wl - peak_nm) / sigma) ** 2)


def build_sensitivity_curve(band: SensitivityBand, wl: np.ndarray = WAVELENGTHS_NM) -> np.ndarray:
    """Construct a layer's normalized spectral sensitivity curve S(lambda) across 380-730 nm.

    Uses digitized datasheet `log10_sensitivity` tables when provided (interpolating in log10
    space so steep spectral cutoffs remain exponential) and falls back to the dual-asymmetric
    Gaussian parameterization otherwise.
    """
    if band.log10_sensitivity is not None:
        src_wl = (
            np.asarray(band.wavelengths_nm, dtype=np.float64)
            if band.wavelengths_nm is not None
            else WAVELENGTHS_NM
        )
        log_vals = np.asarray(band.log10_sensitivity, dtype=np.float64)
        log_interp = np.interp(wl, src_wl, log_vals)
        return np.power(10.0, log_interp - np.max(log_interp))

    primary = _asymmetric_gaussian(wl, band.peak_nm, band.sigma_short_nm, band.sigma_long_nm)
    secondary = band.secondary_weight * np.exp(
        -0.5 * ((wl - band.secondary_peak_nm) / band.secondary_sigma_nm) ** 2
    )
    curve = primary + secondary
    return curve / np.max(curve)


def _cie_cmfs_and_illuminant(illuminant_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample CIE 1931 2-degree CMFs and D55/D65 spectral power distributions onto 380-730 nm."""
    shape = colour.SpectralShape(380, 730, 10)
    cmfs = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"].copy().align(shape)
    illum = colour.SDS_ILLUMINANTS[illuminant_name].copy().align(shape)
    d65 = colour.SDS_ILLUMINANTS["D65"].copy().align(shape)
    return cmfs.values, illum.values, d65.values


def _bradford_cat_matrix(src_white_xyz: np.ndarray, dst_white_xyz: np.ndarray) -> np.ndarray:
    """Compute the 3x3 Bradford chromatic adaptation matrix between two XYZ white points."""
    m_bradford = np.array(
        [
            [0.8951, 0.2664, -0.1614],
            [-0.7502, 1.7135, 0.0367],
            [0.0389, -0.0685, 1.0296],
        ],
        dtype=np.float64,
    )
    src_lms = m_bradford @ src_white_xyz
    dst_lms = m_bradford @ dst_white_xyz
    scale = np.diag(dst_lms / src_lms)
    return np.linalg.inv(m_bradford) @ scale @ m_bradford


def _smooth_rgb_basis_spectra(
    wl: np.ndarray,
    d65_spd: np.ndarray,
    cmfs: np.ndarray,
    rgb_to_xyz: np.ndarray = REC2020_TO_XYZ_D65,
) -> np.ndarray:
    """Build 3 smooth reflectance basis spectra matching `rgb_to_xyz` primary XYZ under D65.

    Retained as the linear 3x3 reference projection (`rgb_to_actinic_matrix`), while Stage 1
    execution uses the full 64^3 non-negative Jakob & Hanika (2019) sigmoid reflectance LUT.
    """
    raw_lobes = np.stack(
        [
            1.0 / (1.0 + np.exp(-(wl - 592.0) / 14.0)),
            np.exp(-0.5 * ((wl - 535.0) / 36.0) ** 2),
            1.0 / (1.0 + np.exp((wl - 492.0) / 14.0)),
        ],
        axis=0,
    )
    y_norm = float(np.sum(d65_spd * cmfs[:, 1]))
    lobe_xyz = (raw_lobes * d65_spd[None, :]) @ cmfs / y_norm
    target_xyz = rgb_to_xyz.T
    mix = target_xyz @ np.linalg.inv(lobe_xyz)
    basis_reflectance = mix @ raw_lobes

    sum_reflectance = np.sum(basis_reflectance, axis=0, keepdims=True)
    residual = (1.0 - sum_reflectance) / 3.0
    return basis_reflectance + residual


def _smooth_srgb_basis_spectra(wl: np.ndarray, d65_spd: np.ndarray, cmfs: np.ndarray) -> np.ndarray:
    """Build 3 smooth reflectance basis spectra matching sRGB primary XYZ under D65."""
    return _smooth_rgb_basis_spectra(wl, d65_spd, cmfs, rgb_to_xyz=SRGB_TO_XYZ_D65)


def _normalized_wavelength_basis(wl: np.ndarray = WAVELENGTHS_NM) -> np.ndarray:
    """Return centered quadratic polynomial basis `[t^2, t, 1]` on `[-1, 1]` across 380-730 nm."""
    t_norm = (wl - 555.0) / 175.0
    return np.stack([t_norm * t_norm, t_norm, np.ones_like(t_norm)], axis=0)


def jakob_hanika_sigmoid_reflectance(
    coeffs: np.ndarray, wl: np.ndarray = WAVELENGTHS_NM
) -> np.ndarray:
    """Evaluate Jakob & Hanika (2019) sigmoid reflectance `0.5 + 0.5 * p / sqrt(1 + p^2)`."""
    basis = _normalized_wavelength_basis(wl)
    poly = np.asarray(coeffs, dtype=np.float64) @ basis
    return 0.5 + 0.5 * poly / np.sqrt(1.0 + poly * poly)


def _upsample_3d_volume_linear(vol: np.ndarray, target_size: int) -> np.ndarray:
    """Separably trilinear-upsample a `(N, N, N, C)` volume to `(target_size, ..., C)`."""
    src_size = vol.shape[0]
    if src_size == target_size:
        return vol.copy()
    pos = np.linspace(0.0, src_size - 1.0, target_size, dtype=np.float64)
    i0 = np.floor(pos).astype(np.int32)
    i1 = np.minimum(i0 + 1, src_size - 1)
    weight = pos - i0
    vx = (1.0 - weight)[:, None, None, None] * vol[i0] + weight[:, None, None, None] * vol[i1]
    vy = (1.0 - weight)[None, :, None, None] * vx[:, i0] + weight[None, :, None, None] * vx[:, i1]
    return (1.0 - weight)[None, None, :, None] * vy[:, :, i0] + weight[None, None, :, None] * vy[
        :, :, i1
    ]


def _refine_jakob2019_active_nodes(
    target_xyz: np.ndarray,
    coeffs: np.ndarray,
    basis: np.ndarray,
    observer_weights: np.ndarray,
    max_iters: int,
    tol: float,
) -> np.ndarray:
    """Run batched Levenberg-Marquardt Newton steps on unconverged Jakob-Hanika grid nodes."""
    eye3 = np.eye(3, dtype=np.float64)[None, :, :]
    reg = np.diag([1e-8, 1e-8, 0.0])[None, :, :]
    active = np.arange(target_xyz.shape[0])

    for it in range(max_iters):
        if active.size == 0:
            break
        ca = coeffs[active]
        ta = target_xyz[active]
        poly = ca @ basis
        inv_s = 1.0 / np.sqrt(1.0 + poly * poly)
        refl = 0.5 + 0.5 * poly * inv_s
        err = (refl @ observer_weights) - ta

        still = np.max(np.abs(err), axis=1) > tol
        if not np.any(still):
            break

        active = active[still]
        ca = ca[still]
        err = err[still]
        f_prime = 0.5 * (inv_s[still] ** 3)

        jac = np.einsum("la,nl,bl->nab", observer_weights, f_prime, basis)
        lam = 1e-7 if it < 10 else 1e-5
        hess = np.swapaxes(jac, 1, 2) @ jac + lam * eye3 + reg
        rhs = np.einsum("nab,na->nb", jac, err)
        dc = np.linalg.solve(hess, rhs[..., None])[..., 0]
        step_norm = np.linalg.norm(dc, axis=1, keepdims=True)
        scale = np.minimum(1.0, 3.0 / np.maximum(step_norm, 1e-12))
        coeffs[active] = ca - scale * dc

    return coeffs


def _solve_jakob2019_homotopy(
    target_xyz: np.ndarray,
    basis: np.ndarray,
    observer_w: np.ndarray,
    white_xyz: np.ndarray,
    final_iters: int = 14,
) -> np.ndarray:
    """Solve Jakob-Hanika sigmoid coefficients via 3-step homotopy from flat neutral gray."""
    y_init = np.clip(target_xyz[:, 1], 1e-4, 1.0 - 1e-4)
    u_init = 2.0 * y_init - 1.0
    coeffs = np.zeros_like(target_xyz)
    coeffs[:, 2] = u_init / np.sqrt(1.0 - u_init * u_init)

    neutral_xyz = y_init[:, None] * white_xyz
    for alpha in (0.33, 0.67, 1.0):
        goal_xyz = (1.0 - alpha) * neutral_xyz + alpha * target_xyz
        coeffs = _refine_jakob2019_active_nodes(
            goal_xyz, coeffs, basis, observer_w, max_iters=10, tol=2e-5
        )
    return _refine_jakob2019_active_nodes(
        target_xyz, coeffs, basis, observer_w, max_iters=final_iters, tol=1e-6
    )


def _eval_jakob2019_macadam_stats(
    coeffs: np.ndarray,
    target_xyz: np.ndarray,
    basis: np.ndarray,
    observer_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(relative_xyz_err, max_reflectance)` for detecting Rösch-MacAdam ceiling hits."""
    poly = coeffs @ basis
    refl = 0.5 + 0.5 * poly / np.sqrt(1.0 + poly * poly)
    abs_err = np.max(np.abs((refl @ observer_w) - target_xyz), axis=1)
    rel_err = abs_err / np.maximum(np.max(target_xyz, axis=1), 0.05)
    return rel_err, np.max(refl, axis=1)


def _trilinear_sample_3d(vol: np.ndarray, coords_01: np.ndarray) -> np.ndarray:
    """Trilinearly sample a `(N, N, N, C)` volume at normalized `[0, 1]^3` coordinates."""
    size = vol.shape[0]
    pos = np.clip(coords_01, 0.0, 1.0) * float(size - 1)
    i0 = np.minimum(np.floor(pos).astype(np.int32), size - 2)
    d = pos - i0
    out = np.zeros((coords_01.shape[0], vol.shape[-1]), dtype=np.float64)
    for dr in (0, 1):
        wr = d[:, 0] if dr else (1.0 - d[:, 0])
        for dg in (0, 1):
            wg = d[:, 1] if dg else (1.0 - d[:, 1])
            for db in (0, 1):
                wb = d[:, 2] if db else (1.0 - d[:, 2])
                out += (wr * wg * wb)[:, None] * vol[i0[:, 0] + dr, i0[:, 1] + dg, i0[:, 2] + db]
    return out


def _get_jakob2019_coefficients(
    lut_size: int,
    d65_spd: np.ndarray,
    cmfs: np.ndarray,
    color_space: InputColorSpace = "rec2020",
) -> tuple[np.ndarray, np.ndarray]:
    """Solve and cache `(coeffs, radiance_scale)` for Jakob & Hanika (2019) spectral upsampling.

    Uses a 3-step homotopy continuation from flat neutral gray on a `17^3` coarse lattice followed
    by separable 3D warm-start interpolation and active-set Newton refinement at `lut_size^3`.

    For wide-gamut `rec2020`, two physical boundaries are handled explicitly via `radiance_scale`:
    - **Dark-shadow UV floor (`max(rgb) < 0.15`)**: deep-shadow blue colors have tiny CIE 1931
      tristimulus values where unconstrained Newton can fall into unphysical 380 nm UV metamers.
      Lifting dark targets to `max == 0.15` and scaling the recovered reflectance down by
      `max(rgb) / 0.15` preserves exact CIE XYZ, bounded `R(lambda) in [0, 1]`, and strict
      monotonicity to zero.
    - **Rösch-MacAdam ceiling (`max(R) > 0.94` with `>1.5%` rel. XYZ error)**: bright monochromatic
      Rec.2020 corners exceed physical diffuse reflectance `R <= 1`. Scaling down onto the optimal
      reflectance solid and recording emissive amplitude `A = 1 / s in (1, 4]` keeps the spectrum
      `L(lambda) = A * R_s(lambda) * I_D65(lambda)` strictly non-negative and UV-leak-free.
    """
    cache_key = (color_space, lut_size)
    if cache_key in _JAKOB2019_COEFFS_CACHE:
        return _JAKOB2019_COEFFS_CACHE[cache_key]

    rgb_to_xyz = REC2020_TO_XYZ_D65 if color_space == "rec2020" else SRGB_TO_XYZ_D65
    dark_floor = 0.15 if color_space == "rec2020" else 0.0
    basis = _normalized_wavelength_basis(WAVELENGTHS_NM)
    y_norm = float(np.sum(d65_spd * cmfs[:, 1]))
    observer_w = (d65_spd[:, None] * cmfs) / y_norm
    white_xyz = np.sum(observer_w, axis=0, keepdims=True)

    coarse_n = min(lut_size, 17)
    g_coarse = np.linspace(0.0, 1.0, coarse_n, dtype=np.float64)
    rgb_coarse = np.stack(
        np.meshgrid(g_coarse, g_coarse, g_coarse, indexing="ij"), axis=-1
    ).reshape(-1, 3)

    rgb_c_solve = rgb_coarse.copy()
    scale_coarse_flat = np.ones(rgb_coarse.shape[0], dtype=np.float64)
    if dark_floor > 0.0:
        max_c = np.max(rgb_coarse, axis=1)
        dark_c = (max_c > 0.0) & (max_c < dark_floor)
        zero_c = max_c == 0.0
        rgb_c_solve[dark_c] = rgb_coarse[dark_c] * (dark_floor / max_c[dark_c, None])
        scale_coarse_flat[dark_c] = max_c[dark_c] / dark_floor
        rgb_c_solve[zero_c] = dark_floor
        scale_coarse_flat[zero_c] = 0.0

    xyz_coarse = np.clip(rgb_c_solve, 1e-4, 1.0 - 1e-4) @ rgb_to_xyz.T
    c_coarse_flat = _solve_jakob2019_homotopy(
        xyz_coarse, basis, observer_w, white_xyz, final_iters=14
    )

    if color_space == "rec2020":
        rel_err, r_max = _eval_jakob2019_macadam_stats(c_coarse_flat, xyz_coarse, basis, observer_w)
        oog_idx = np.where((scale_coarse_flat >= 0.999) & (r_max > 0.94) & (rel_err > 0.015))[0]
        if oog_idx.size > 0:
            lo = np.full(oog_idx.size, 0.25, dtype=np.float64)
            hi = np.ones(oog_idx.size, dtype=np.float64)
            base_xyz = xyz_coarse[oog_idx]
            for _ in range(6):
                mid = 0.5 * (lo + hi)
                test_xyz = mid[:, None] * base_xyz
                c_trial = _solve_jakob2019_homotopy(
                    test_xyz, basis, observer_w, white_xyz, final_iters=10
                )
                re_t, rmax_t = _eval_jakob2019_macadam_stats(c_trial, test_xyz, basis, observer_w)
                fits = (re_t <= 0.02) | (rmax_t <= 0.92)
                lo = np.where(fits, mid, lo)
                hi = np.where(fits, hi, mid)
            c_coarse_flat[oog_idx] = _solve_jakob2019_homotopy(
                lo[:, None] * base_xyz, basis, observer_w, white_xyz, final_iters=14
            )
            scale_coarse_flat[oog_idx] = 1.0 / lo

    c_coarse = c_coarse_flat.reshape((coarse_n, coarse_n, coarse_n, 3))
    scale_coarse = scale_coarse_flat.reshape((coarse_n, coarse_n, coarse_n))

    if coarse_n == lut_size:
        _JAKOB2019_COEFFS_CACHE[cache_key] = (c_coarse, scale_coarse)
        return c_coarse, scale_coarse

    macadam_coarse = np.maximum(scale_coarse, 1.0)
    vol_coarse = np.concatenate([c_coarse, macadam_coarse[..., None]], axis=-1)
    vol_fine = _upsample_3d_volume_linear(vol_coarse, lut_size).reshape(-1, 4)
    c_fine_flat = vol_fine[:, :3].copy()
    scale_fine_flat = np.maximum(vol_fine[:, 3], 1.0)

    g_fine = np.linspace(0.0, 1.0, lut_size, dtype=np.float64)
    rgb_fine = np.stack(np.meshgrid(g_fine, g_fine, g_fine, indexing="ij"), axis=-1).reshape(-1, 3)
    rgb_f_solve = rgb_fine.copy()

    if dark_floor > 0.0:
        max_f = np.max(rgb_fine, axis=1)
        dark_f = (max_f > 0.0) & (max_f < dark_floor)
        zero_f = max_f == 0.0
        rgb_f_solve[dark_f] = rgb_fine[dark_f] * (dark_floor / max_f[dark_f, None])
        scale_fine_flat[dark_f] = max_f[dark_f] / dark_floor
        rgb_f_solve[zero_f] = dark_floor
        scale_fine_flat[zero_f] = 0.0
        if np.any(dark_f):
            c_fine_flat[dark_f] = _trilinear_sample_3d(c_coarse, rgb_f_solve[dark_f])

    xyz_fine_solve = np.clip(rgb_f_solve, 1e-4, 1.0 - 1e-4) @ rgb_to_xyz.T
    target_scaled = xyz_fine_solve / np.maximum(scale_fine_flat, 1.0)[:, None]
    c_fine_flat = _refine_jakob2019_active_nodes(
        target_scaled, c_fine_flat, basis, observer_w, max_iters=10, tol=2e-5
    )

    c_fine = c_fine_flat.reshape((lut_size, lut_size, lut_size, 3))
    scale_fine = scale_fine_flat.reshape((lut_size, lut_size, lut_size))
    _JAKOB2019_COEFFS_CACHE[cache_key] = (c_fine, scale_fine)
    return c_fine, scale_fine


def _get_jakob2019_srgb_coefficients(
    lut_size: int, d65_spd: np.ndarray, cmfs: np.ndarray
) -> np.ndarray:
    """Solve and cache `(lut_size, lut_size, lut_size, 3)` Jakob & Hanika (2019) sRGB coeffs."""
    coeffs, _ = _get_jakob2019_coefficients(lut_size, d65_spd, cmfs, color_space="srgb")
    return coeffs


def _get_jakob2019_rec2020_coefficients(
    lut_size: int, d65_spd: np.ndarray, cmfs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Solve and cache `(coeffs, emissive_scale)` for Jakob & Hanika (2019) Rec.2020 upsampling."""
    return _get_jakob2019_coefficients(lut_size, d65_spd, cmfs, color_space="rec2020")


def build_jakob2019_actinic_lut(
    sens_rgb: np.ndarray,
    d65_spd: np.ndarray,
    cmfs: np.ndarray,
    lut_size: int = 64,
    input_color_space: InputColorSpace = "rec2020",
) -> np.ndarray:
    """Bake the `(lut_size, lut_size, lut_size, 3)` Jakob & Hanika (2019) spectral exposure 3D LUT.

    Maps normalized linear D65 RGB (`rec2020` by default, or `srgb`) in `[0, 1]^3` -> smooth
    non-negative 36-band sigmoid spectrum `A * R_JH(lambda) * I_D65(lambda)` -> integrated actinic
    layer exposure `E_R, E_G, E_B`. Enforces exact flat reflectance on the neutral diagonal
    `R == G == B = g` so grays remain strictly achromatic (`E_R == E_G == E_B == g`).
    """
    coeffs_vol, scale_vol = _get_jakob2019_coefficients(
        lut_size, d65_spd, cmfs, color_space=input_color_space
    )
    coeffs = coeffs_vol.reshape(-1, 3)
    emissive_scale = scale_vol.reshape(-1, 1)
    basis = _normalized_wavelength_basis(WAVELENGTHS_NM)

    # Factory daylight normalization: flat 100% D65 diffuse white produces (1.0, 1.0, 1.0) exposure.
    sens_d65 = sens_rgb * d65_spd[None, :]
    sens_d65_norm = sens_d65 / np.sum(sens_d65, axis=1, keepdims=True)  # (3, 36)

    n_total = coeffs.shape[0]
    actinic_flat = np.empty((n_total, 3), dtype=np.float32)
    chunk = 16384
    for start in range(0, n_total, chunk):
        end = min(start + chunk, n_total)
        poly = coeffs[start:end] @ basis
        refl = 0.5 + 0.5 * poly / np.sqrt(1.0 + poly * poly)
        actinic_flat[start:end] = ((refl @ sens_d65_norm.T) * emissive_scale[start:end]).astype(
            np.float32
        )

    actinic_lut = actinic_flat.reshape((lut_size, lut_size, lut_size, 3))
    diag = np.arange(lut_size)
    grid_vals = np.linspace(0.0, 1.0, lut_size, dtype=np.float32)
    actinic_lut[diag, diag, diag, :] = grid_vals[:, None]
    return actinic_lut


def evaluate_actinic_lut_cpu(linear_srgb: np.ndarray, actinic_lut: np.ndarray) -> np.ndarray:
    """Evaluate the 64^3 spectral exposure LUT on CPU via unbounded HDR tetrahedral interpolation.

    Decomposes unbounded scene radiance `rgb >= 0` into `hdr_scale = max(1.0, max(R, G, B))` and
    normalized reflectance `rgb / hdr_scale in [0, 1]^3`, then applies 6-simplex tetrahedral
    interpolation (4 vertices per sample, sharing the `(0,0,0)->(1,1,1)` main diagonal) so neutral
    grays preserve `E_R == E_G == E_B` to float32 precision while HDR highlights never clip.
    """
    rgb = np.maximum(np.asarray(linear_srgb, dtype=np.float32), 0.0)
    orig_shape = rgb.shape
    flat = rgb.reshape(-1, 3)

    lut_size = actinic_lut.shape[0]
    scale = float(lut_size - 1)
    hdr_scale = np.maximum(1.0, np.max(flat, axis=1, keepdims=True))
    norm_rgb = np.clip(flat / hdr_scale, 0.0, 1.0) * scale

    i0 = np.minimum(np.floor(norm_rgb).astype(np.int32), lut_size - 2)
    i1 = i0 + 1
    d = norm_rgb - i0.astype(np.float32)

    r0, g0, b0 = i0[:, 0], i0[:, 1], i0[:, 2]
    r1, g1, b1 = i1[:, 0], i1[:, 1], i1[:, 2]
    dr, dg, db = d[:, 0:1], d[:, 1:2], d[:, 2:3]

    c000 = actinic_lut[r0, g0, b0]
    c111 = actinic_lut[r1, g1, b1]
    c100 = actinic_lut[r1, g0, b0]
    c010 = actinic_lut[r0, g1, b0]
    c001 = actinic_lut[r0, g0, b1]
    c110 = actinic_lut[r1, g1, b0]
    c101 = actinic_lut[r1, g0, b1]
    c011 = actinic_lut[r0, g1, b1]

    v1 = (1.0 - dr) * c000 + (dr - dg) * c100 + (dg - db) * c110 + db * c111
    v2 = (1.0 - dr) * c000 + (dr - db) * c100 + (db - dg) * c101 + dg * c111
    v3 = (1.0 - dg) * c000 + (dg - dr) * c010 + (dr - db) * c110 + db * c111
    v4 = (1.0 - dg) * c000 + (dg - db) * c010 + (db - dr) * c011 + dr * c111
    v5 = (1.0 - db) * c000 + (db - dr) * c001 + (dr - dg) * c101 + dg * c111
    v6 = (1.0 - db) * c000 + (db - dg) * c001 + (dg - dr) * c011 + dr * c111

    rg = dr >= dg
    gb = dg >= db
    rb = dr >= db

    out = np.where(
        rg & gb,
        v1,
        np.where(
            rg & ~gb & rb,
            v2,
            np.where(
                ~rg & rb,
                v3,
                np.where(~rg & gb & ~rb, v4, np.where(rg & ~rb, v5, v6)),
            ),
        ),
    )
    return np.maximum(out * hdr_scale, 0.0).astype(np.float32).reshape(orig_shape)


def build_spectral_tables(
    stock: FilmStock,
    lut_size: int = 64,
    input_color_space: InputColorSpace = "rec2020",
) -> SpectralTables:
    """Precompute the Stage 1 64^3 Rec.2020 Jakob-Hanika spectral sensitization 3D LUT.

    Collapses 36-wavelength integrals against `S_l(lambda)` into a prebaked `lut_size^3`
    lookup table over non-negative Jakob & Hanika (2019) sigmoid spectra under D65.
    """
    wavelengths = WAVELENGTHS_NM
    cmfs, _, d65_spd = _cie_cmfs_and_illuminant(stock.illuminant)
    sens_rgb = np.stack(
        [build_sensitivity_curve(band, wavelengths) for band in stock.sensitivity_rgb], axis=0
    )

    rgb_to_xyz = REC2020_TO_XYZ_D65 if input_color_space == "rec2020" else SRGB_TO_XYZ_D65
    basis_refl = _smooth_rgb_basis_spectra(wavelengths, d65_spd, cmfs, rgb_to_xyz=rgb_to_xyz)
    basis_radiance = basis_refl * d65_spd[None, :]
    raw_matrix = sens_rgb @ basis_radiance.T
    row_sums = np.sum(raw_matrix, axis=1, keepdims=True)
    rgb_to_actinic = (raw_matrix / row_sums).astype(np.float32)

    actinic_lut_3d = build_jakob2019_actinic_lut(
        sens_rgb,
        d65_spd,
        cmfs,
        lut_size=lut_size,
        input_color_space=input_color_space,
    )
    return SpectralTables(
        wavelengths_nm=wavelengths.astype(np.float32),
        sensitivity_curves_rgb=sens_rgb.astype(np.float32),
        rgb_to_actinic_matrix=rgb_to_actinic,
        rgb_to_actinic_lut=actinic_lut_3d,
        input_color_space=input_color_space,
    )


_ACTINIC_LUT3D_KERNEL_HEADER = """
inline float3 eval_tetrahedral_actinic(
    float r_raw,
    float g_raw,
    float b_raw,
    const device float* lut,
    uint L,
    float max_L,
    uint stride_r,
    uint stride_g
) {
    float r = max(r_raw, 0.0f);
    float g = max(g_raw, 0.0f);
    float b = max(b_raw, 0.0f);

    float hdr_scale = max(1.0f, max(r, max(g, b)));
    float scale = max_L / hdr_scale;

    float fr = clamp(r * scale, 0.0f, max_L);
    float fg = clamp(g * scale, 0.0f, max_L);
    float fb = clamp(b * scale, 0.0f, max_L);

    uint r0 = min(uint(fr), L - 2u);
    uint g0 = min(uint(fg), L - 2u);
    uint b0 = min(uint(fb), L - 2u);
    uint r1 = r0 + 1u;
    uint g1 = g0 + 1u;
    uint b1 = b0 + 1u;

    float dr = fr - float(r0);
    float dg = fg - float(g0);
    float db = fb - float(b0);

    auto fetch = [&](uint ir, uint ig, uint ib) -> float3 {
        uint off = ir * stride_r + ig * stride_g + ib * 3u;
        return float3(lut[off], lut[off + 1u], lut[off + 2u]);
    };

    float3 c000 = fetch(r0, g0, b0);
    float3 c111 = fetch(r1, g1, b1);
    float3 v;

    if (dr >= dg) {
        if (dg >= db) {
            v = (1.0f - dr) * c000 + (dr - dg) * fetch(r1, g0, b0)
              + (dg - db) * fetch(r1, g1, b0) + db * c111;
        } else if (dr >= db) {
            v = (1.0f - dr) * c000 + (dr - db) * fetch(r1, g0, b0)
              + (db - dg) * fetch(r1, g0, b1) + dg * c111;
        } else {
            v = (1.0f - db) * c000 + (db - dr) * fetch(r0, g0, b1)
              + (dr - dg) * fetch(r1, g0, b1) + dg * c111;
        }
    } else {
        if (dr >= db) {
            v = (1.0f - dg) * c000 + (dg - dr) * fetch(r0, g1, b0)
              + (dr - db) * fetch(r1, g1, b0) + db * c111;
        } else if (dg >= db) {
            v = (1.0f - dg) * c000 + (dg - db) * fetch(r0, g1, b0)
              + (db - dr) * fetch(r0, g1, b1) + dr * c111;
        } else {
            v = (1.0f - db) * c000 + (db - dg) * fetch(r0, g0, b1)
              + (dg - dr) * fetch(r0, g1, b1) + dr * c111;
        }
    }
    return max(v * hdr_scale, float3(0.0f));
}

inline void load_rgb4(
    const device float* rgb_in,
    uint idx4,
    thread float4& v0,
    thread float4& v1,
    thread float4& v2
) {
    const device float4* in4 = reinterpret_cast<const device float4*>(rgb_in);
    uint vec_base = idx4 * 3u;
    v0 = in4[vec_base + 0u];
    v1 = in4[vec_base + 1u];
    v2 = in4[vec_base + 2u];
}

inline void load_rgb4(
    const constant float* rgb_in,
    uint idx4,
    thread float4& v0,
    thread float4& v1,
    thread float4& v2
) {
    uint base = idx4 * 12u;
    v0 = float4(rgb_in[base + 0u], rgb_in[base + 1u], rgb_in[base + 2u], rgb_in[base + 3u]);
    v1 = float4(rgb_in[base + 4u], rgb_in[base + 5u], rgb_in[base + 6u], rgb_in[base + 7u]);
    v2 = float4(rgb_in[base + 8u], rgb_in[base + 9u], rgb_in[base + 10u], rgb_in[base + 11u]);
}
"""

_ACTINIC_LUT3D_KERNEL_BODY = """
uint idx4 = thread_position_in_grid.x;
uint n_pixels = uint(lut_params[0]);
uint L = uint(lut_params[1]);
uint n_quads = n_pixels >> 2u;

float max_L = float(L - 1u);
uint stride_g = L * 3u;
uint stride_r = L * stride_g;

if (idx4 < n_quads) {
    device float4* out4 = reinterpret_cast<device float4*>(actinic_out);
    uint vec_base = idx4 * 3u;

    float4 v0;
    float4 v1;
    float4 v2;
    load_rgb4(rgb_in, idx4, v0, v1, v2);

    float3 e0 = eval_tetrahedral_actinic(v0.x, v0.y, v0.z, lut, L, max_L, stride_r, stride_g);
    float3 e1 = eval_tetrahedral_actinic(v0.w, v1.x, v1.y, lut, L, max_L, stride_r, stride_g);
    float3 e2 = eval_tetrahedral_actinic(v1.z, v1.w, v2.x, lut, L, max_L, stride_r, stride_g);
    float3 e3 = eval_tetrahedral_actinic(v2.y, v2.z, v2.w, lut, L, max_L, stride_r, stride_g);

    out4[vec_base + 0u] = float4(e0.x, e0.y, e0.z, e1.x);
    out4[vec_base + 1u] = float4(e1.y, e1.z, e2.x, e2.y);
    out4[vec_base + 2u] = float4(e2.z, e3.x, e3.y, e3.z);
    return;
}

if (idx4 == n_quads) {
    for (uint p = n_quads * 4u; p < n_pixels; ++p) {
        uint base3 = p * 3u;
        float3 e = eval_tetrahedral_actinic(
            rgb_in[base3], rgb_in[base3 + 1u], rgb_in[base3 + 2u],
            lut, L, max_L, stride_r, stride_g
        );
        actinic_out[base3 + 0u] = e.x;
        actinic_out[base3 + 1u] = e.y;
        actinic_out[base3 + 2u] = e.z;
    }
}
"""

_COMPILED_ACTINIC_LUT3D_KERNEL = None
_ACTINIC_LUT_GPU_CACHE: dict[int, mx.array] = {}
_ACTINIC_PARAMS_CACHE: dict[tuple[int, int], mx.array] = {}


def _get_actinic_lut3d_kernel():
    """Compile and cache the inline Metal 64^3 Jakob-Hanika spectral upsampling LUT kernel."""
    global _COMPILED_ACTINIC_LUT3D_KERNEL
    if _COMPILED_ACTINIC_LUT3D_KERNEL is None:
        _COMPILED_ACTINIC_LUT3D_KERNEL = mx.fast.metal_kernel(
            name="jakob_hanika_actinic_lut3d_vec4_kernel",
            input_names=["rgb_in", "lut", "lut_params"],
            output_names=["actinic_out"],
            header=_ACTINIC_LUT3D_KERNEL_HEADER,
            source=_ACTINIC_LUT3D_KERNEL_BODY,
        )
    return _COMPILED_ACTINIC_LUT3D_KERNEL


def apply_actinic_spectral_lut(
    linear_rgb: mx.array | np.ndarray,
    tables: SpectralTables,
    *,
    input_color_space: InputColorSpace | None = None,
) -> mx.array:
    """Upsample linear D65 RGB to 3-layer actinic exposure via the 64^3 Jakob-Hanika Metal LUT.

    Executes unbounded HDR tetrahedral 3D LUT interpolation in a single Metal dispatch for frames
    up to 67 MP (`< 3 ms` on 26.1 MP X-S20 frames on Apple M2 Pro), preserving exact neutral grays
    while capturing non-negative narrowband spectral metamerism.

    When `input_color_space` is omitted, `linear_rgb` is assumed to already match
    `tables.input_color_space` (`"rec2020"` by default). Passing `input_color_space="srgb"`
    converts sRGB inputs into the table's Rec.2020 working space automatically.
    """
    kernel = _get_actinic_lut3d_kernel()
    src_space = input_color_space or tables.input_color_space
    if src_space != tables.input_color_space:
        mat_np = (
            SRGB_TO_REC2020
            if (src_space == "srgb" and tables.input_color_space == "rec2020")
            else REC2020_TO_SRGB
        ).astype(np.float32)
        if isinstance(linear_rgb, mx.array):
            rgb_mx = mx.contiguous(mx.maximum(linear_rgb @ mx.array(mat_np.T), 0.0))
        else:
            arr = np.asarray(linear_rgb, dtype=np.float32)
            rgb_mx = mx.array(np.maximum(arr @ mat_np.T, 0.0).astype(np.float32))
    else:
        rgb_mx = (
            mx.contiguous(linear_rgb)
            if isinstance(linear_rgb, mx.array)
            else mx.array(np.asarray(linear_rgb, dtype=np.float32))
        )
    height, width, _ = rgb_mx.shape
    lut_size = int(tables.rgb_to_actinic_lut.shape[0])

    cache_key = id(tables)
    if cache_key not in _ACTINIC_LUT_GPU_CACHE:
        lut_arr = mx.array(tables.rgb_to_actinic_lut.reshape(-1))
        mx.eval(lut_arr)
        _ACTINIC_LUT_GPU_CACHE[cache_key] = lut_arr
        weakref.finalize(tables, _ACTINIC_LUT_GPU_CACHE.pop, cache_key, None)
    lut_mx = _ACTINIC_LUT_GPU_CACHE[cache_key]

    n_pixels = height * width
    max_single_dispatch = 67_108_864
    if n_pixels <= max_single_dispatch:
        p_key = (n_pixels, lut_size)
        if p_key not in _ACTINIC_PARAMS_CACHE:
            p_arr = mx.array(np.array([n_pixels, lut_size], dtype=np.int32))
            mx.eval(p_arr)
            _ACTINIC_PARAMS_CACHE[p_key] = p_arr
        params = _ACTINIC_PARAMS_CACHE[p_key]
        n_threads = (n_pixels >> 2) + (1 if (n_pixels & 3) else 0)
        (actinic_flat,) = kernel(
            inputs=[rgb_mx.reshape(-1), lut_mx, params],
            grid=(max(1, n_threads), 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_pixels * 3,)],
            output_dtypes=[mx.float32],
        )
        out = actinic_flat.reshape((height, width, 3))
        mx.eval(out)
        return out

    strip_rows = max(1, (max_single_dispatch // max(width, 1)) & ~3)
    strips: list[mx.array] = []
    for row_start in range(0, height, strip_rows):
        row_end = min(row_start + strip_rows, height)
        strip_height = row_end - row_start
        spixels = strip_height * width
        params = mx.array(np.array([spixels, lut_size], dtype=np.int32))
        n_threads = (spixels >> 2) + (1 if (spixels & 3) else 0)
        (strip_flat,) = kernel(
            inputs=[mx.contiguous(rgb_mx[row_start:row_end]).reshape(-1), lut_mx, params],
            grid=(max(1, n_threads), 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(spixels * 3,)],
            output_dtypes=[mx.float32],
        )
        strip_out = strip_flat.reshape((strip_height, width, 3))
        mx.eval(strip_out)
        strips.append(strip_out)
    out = mx.concatenate(strips, axis=0)
    mx.eval(out)
    return out
