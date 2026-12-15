"""36-band (380-730 nm) spectral sensitization, Beer-Lambert CMY dye LUTs, and colorimetry."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import colour

from filmsim.stocks import DyeProfile, FilmStock, SensitivityBand

WAVELENGTHS_NM = np.arange(380.0, 740.0, 10.0, dtype=np.float64)

# Standard sRGB (D65) <-> CIE XYZ matrices (IEC 61966-2-1)
SRGB_TO_XYZ_D65 = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
XYZ_D65_TO_SRGB = np.linalg.inv(SRGB_TO_XYZ_D65)


@dataclass(frozen=True)
class SpectralTables:
    """Pre-integrated 36-band spectral lookup structures for fast GPU execution."""

    wavelengths_nm: np.ndarray
    sensitivity_curves_rgb: np.ndarray
    dye_extinction_cmy: np.ndarray
    d_min_spectrum: np.ndarray
    rgb_to_actinic_matrix: np.ndarray
    cmy_density_lut: np.ndarray
    cmy_lut_max_density: float


def _asymmetric_gaussian(
    wl: np.ndarray, peak_nm: float, sigma_short_nm: float, sigma_long_nm: float
) -> np.ndarray:
    """Evaluate a smooth two-sided Gaussian spectral lobe at wavelengths `wl`."""
    sigma = np.where(wl <= peak_nm, sigma_short_nm, sigma_long_nm)
    return np.exp(-0.5 * ((wl - peak_nm) / sigma) ** 2)


def build_sensitivity_curve(band: SensitivityBand, wl: np.ndarray = WAVELENGTHS_NM) -> np.ndarray:
    """Construct a layer's normalized spectral sensitivity curve S(lambda) across 380-730 nm."""
    primary = _asymmetric_gaussian(wl, band.peak_nm, band.sigma_short_nm, band.sigma_long_nm)
    secondary = band.secondary_weight * np.exp(
        -0.5 * ((wl - band.secondary_peak_nm) / band.secondary_sigma_nm) ** 2
    )
    curve = primary + secondary
    return curve / np.max(curve)


def build_dye_curve(dye: DyeProfile, wl: np.ndarray = WAVELENGTHS_NM) -> np.ndarray:
    """Construct a chromogenic dye's spectral optical density curve epsilon(lambda)."""
    curve = _asymmetric_gaussian(wl, dye.peak_nm, dye.sigma_short_nm, dye.sigma_long_nm)
    for side in dye.side_absorptions:
        curve = curve + side.weight * np.exp(-0.5 * ((wl - side.peak_nm) / side.sigma_nm) ** 2)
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


def _smooth_srgb_basis_spectra(wl: np.ndarray, d65_spd: np.ndarray, cmfs: np.ndarray) -> np.ndarray:
    """Build 3 smooth reflectance basis spectra matching sRGB primary XYZ under D65.

    Any linear sRGB triplet `(r, g, b)` lifts to `L(lambda) = d65(lambda) * (r*B_r + g*B_g + b*B_b)`
    such that `(1, 1, 1)` reconstructs an exact flat 100% D65 diffuse white spectrum while saturated
    primaries map to smooth physical reflectance lobes rather than spiky display LEDs.
    """
    raw_lobes = np.stack(
        [
            1.0 / (1.0 + np.exp(-(wl - 592.0) / 14.0)),  # Long-wave red reflectance step
            np.exp(-0.5 * ((wl - 535.0) / 36.0) ** 2),  # Mid-wave green reflectance dome
            1.0 / (1.0 + np.exp((wl - 492.0) / 14.0)),  # Short-wave blue reflectance step
        ],
        axis=0,
    )
    # Solve 3x3 mixing matrix A so that (A @ raw_lobes) has exact sRGB primary XYZ under D65
    # AND sums closely to flat unit reflectance for neutral gray (1, 1, 1).
    y_norm = float(np.sum(d65_spd * cmfs[:, 1]))
    lobe_xyz = (raw_lobes * d65_spd[None, :]) @ cmfs / y_norm  # shape (3, 3): [lobe, X/Y/Z]
    target_xyz = SRGB_TO_XYZ_D65.T  # shape (3, 3): [primary_R/G/B, X/Y/Z]
    mix = target_xyz @ np.linalg.inv(lobe_xyz)
    basis_reflectance = mix @ raw_lobes  # shape (3, 36)

    # Enforce exact neutral invariant: r=g=b=1 -> exact flat 1.0 reflectance across all wavelengths.
    sum_reflectance = np.sum(basis_reflectance, axis=0, keepdims=True)
    residual = (1.0 - sum_reflectance) / 3.0
    return basis_reflectance + residual


def _calibrate_neutral_dye_weights(
    dye_extinction_cmy: np.ndarray,
    d55_spd: np.ndarray,
    cmfs: np.ndarray,
    target_max_density: float,
) -> np.ndarray:
    """Solve factory coupler weights (w_C, w_M, w_Y) so unit dye yields neutral gray density.

    Real cyan and magenta couplers have unwanted blue/green side-absorptions. In manufacturing,
    peak coupler concentrations are balanced so equal relative development across R, G, and B
    produces a visually neutral achromatic gray at reference optical density D=1.0 above D_min.
    """
    white_xyz = np.sum(d55_spd[:, None] * cmfs, axis=0)
    target_gray_xyz = white_xyz * (10.0 ** (-1.0))  # Exact neutral D=1.0 transmittance = 0.10

    weights = np.ones(3, dtype=np.float64)
    # Gauss-Newton refinement (converges to <1e-12 in ~8 iterations)
    for _ in range(15):
        optical_density = weights @ dye_extinction_cmy
        trans = 10.0 ** (-optical_density)
        xyz = np.sum((d55_spd * trans)[:, None] * cmfs, axis=0)
        err = xyz - target_gray_xyz
        if float(np.max(np.abs(err))) < 1e-11:
            break

        # Jacobian d(XYZ)/d(weights_k) = -ln(10) * sum_lambda d55 * trans * eps_k * cmfs
        jac = np.zeros((3, 3), dtype=np.float64)
        ln10 = np.log(10.0)
        for k in range(3):
            d_trans = -ln10 * trans * dye_extinction_cmy[k]
            jac[:, k] = np.sum((d55_spd * d_trans)[:, None] * cmfs, axis=0)
        weights = weights - np.linalg.solve(jac, err)

    # Scale so max normalized unit dye [0..1] spans up to (target_max_density - D_min_mean)
    return weights * float(target_max_density)


def build_spectral_tables(stock: FilmStock, lut_size: int = 64) -> SpectralTables:
    """Precompute 36-band spectral exposure matrix and 64^3 Beer-Lambert CMY->sRGB 3D LUT.

    Collapses 36-wavelength integrals into an exact 3x3 spectral sensitization projection at input
    and a hardware-interpolated 64^3 3D LUT for Beer-Lambert CMY transmission + side-absorptions +
    D55 lightbox viewing at output.
    """
    wl = WAVELENGTHS_NM
    cmfs, illum_spd, d65_spd = _cie_cmfs_and_illuminant(stock.illuminant)

    sens_rgb = np.stack([build_sensitivity_curve(b, wl) for b in stock.sensitivity_rgb], axis=0)
    dyes_cmy = np.stack([build_dye_curve(d, wl) for d in stock.dyes_cmy], axis=0)

    # 1. Spectral Exposure Matrix: linear sRGB (D65) -> 36-band radiance -> layer actinic exposure.
    basis_refl = _smooth_srgb_basis_spectra(wl, d65_spd, cmfs)  # (3, 36)
    basis_radiance = basis_refl * d65_spd[None, :]  # (3, 36)
    raw_matrix = sens_rgb @ basis_radiance.T  # (3_layer, 3_srgb)
    # Factory daylight calibration: neutral gray (r=g=b=1) receives unit actinic exposure (1, 1, 1).
    row_sums = np.sum(raw_matrix, axis=1, keepdims=True)
    rgb_to_actinic = (raw_matrix / row_sums).astype(np.float32)

    # 2. Base + fog minimum density spectrum D_min(lambda) across Red/Green/Blue regions.
    d_min_r, d_min_g, d_min_b = stock.d_min_rgb
    w_b = np.clip((500.0 - wl) / 80.0, 0.0, 1.0)
    w_r = np.clip((wl - 580.0) / 80.0, 0.0, 1.0)
    w_g = np.clip(1.0 - w_b - w_r, 0.0, 1.0)
    d_min_spectrum = w_r * d_min_r + w_g * d_min_g + w_b * d_min_b

    # 3. Calibrate factory CMY coupler weights so equal development yields neutral gray across D,
    #    while preserving full non-linear Beer-Lambert spectral side-absorptions for chromatic hues.
    net_dmax = max(stock.d_max_target - float(np.mean(stock.d_min_rgb)), 1.5)
    coupler_weights = _calibrate_neutral_dye_weights(dyes_cmy, illum_spd, cmfs, net_dmax)
    weighted_dyes = coupler_weights[:, None] * dyes_cmy  # (3, 36), u in [0, 1] -> [0, net_dmax]

    # 4. Bake 64x64x64 Beer-Lambert Lightbox 3D LUT for normalized dye amounts u in [0, 1.25]
    #    -> T(lambda) = 10^-(D_min + sum u_k * weighted_dye_k) -> CIE XYZ -> D65 sRGB.
    #    Like mounting a slide on a lightbox or scanner, white balance references clear unexposed
    #    slide base (75% scanner base compensation, 25% natural slide base warmth).
    t_clear = 10.0 ** (-0.75 * d_min_spectrum)
    clear_white_xyz = np.sum((illum_spd * t_clear)[:, None] * cmfs, axis=0)
    clear_white_xyz = clear_white_xyz / clear_white_xyz[1]
    d65_white_xyz = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    cat_to_d65 = _bradford_cat_matrix(clear_white_xyz, d65_white_xyz)
    xyz_norm_scale = 1.0 / float(np.sum((illum_spd * t_clear) * cmfs[:, 1]))

    u_max = 1.25
    grid = np.linspace(0.0, u_max, lut_size, dtype=np.float64)
    uc, um, uy = np.meshgrid(grid, grid, grid, indexing="ij")
    flat_u = np.stack([uc.ravel(), um.ravel(), uy.ravel()], axis=1)  # (N, 3)

    # Evaluate in chunks to keep temporary memory tiny (<25 MB)
    n_total = flat_u.shape[0]
    out_rgb = np.empty((n_total, 3), dtype=np.float32)
    chunk = 8192
    illum_cmfs = (illum_spd[:, None] * cmfs) * xyz_norm_scale  # (36, 3)
    xyz_to_d65_srgb = (XYZ_D65_TO_SRGB @ cat_to_d65).T  # (3, 3) for right-multiply

    for start in range(0, n_total, chunk):
        end = min(start + chunk, n_total)
        u_batch = flat_u[start:end]  # (B, 3)
        d_spec = d_min_spectrum[None, :] + u_batch @ weighted_dyes  # (B, 36)
        trans = np.power(10.0, -d_spec) + stock.viewing_flare
        xyz = trans @ illum_cmfs  # (B, 3)
        srgb_lin = xyz @ xyz_to_d65_srgb
        out_rgb[start:end] = np.clip(srgb_lin, 0.0, 1.5).astype(np.float32)

    lut_3d = out_rgb.reshape((lut_size, lut_size, lut_size, 3))

    return SpectralTables(
        wavelengths_nm=wl.astype(np.float32),
        sensitivity_curves_rgb=sens_rgb.astype(np.float32),
        dye_extinction_cmy=weighted_dyes.astype(np.float32),
        d_min_spectrum=d_min_spectrum.astype(np.float32),
        rgb_to_actinic_matrix=rgb_to_actinic,
        cmy_density_lut=lut_3d,
        cmy_lut_max_density=float(u_max * net_dmax),
    )
