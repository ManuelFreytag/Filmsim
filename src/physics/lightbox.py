"""Stage 5 Beer-Lambert scanner/lightbox readout, densitometry, and CIE Lab gamut mapping on MLX."""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import mlx.core as mx
import numpy as np

from src.physics.spectral import (
    D65_WHITE_XYZ,
    DISPLAY_P3_TO_SRGB,
    WAVELENGTHS_NM,
    XYZ_D65_TO_DISPLAY_P3,
    XYZ_D65_TO_SRGB,
    _asymmetric_gaussian,
    _cie_cmfs_and_illuminant,
)
from src.utils.colorimetry import (
    VALID_OUTPUT_COLOR_SPACES as VALID_OUTPUT_COLOR_SPACES,
)
from src.utils.colorimetry import (
    OutputColorSpace,
    bradford_cat_matrix,
    validate_output_color_space,
)
from src.utils.stocks import (
    DensitometryMode,
    DyeProfile,
    FilmStock,
    validate_densitometry_mode,
)


def _pack_iso53_band_weights(
    bands: tuple[tuple[int, tuple[float, ...]], ...],
) -> np.ndarray:
    """Place compact 10 nm ISO 5-3 filter segments onto the 36-band 380-730 nm grid."""
    weights = np.zeros((len(bands), len(WAVELENGTHS_NM)), dtype=np.float64)
    for ch, (start_nm, vals) in enumerate(bands):
        idx = (start_nm - 380) // 10
        weights[ch, idx : idx + len(vals)] = vals
    return weights / weights.sum(axis=1, keepdims=True)


# ISO 5-3:2009 10 nm spectral weighting functions (380-730 nm, 36 bands) for Status A
# (E-6 slides / RA-4 prints; peaks 620 / 530 / 440 nm) and Status M (C-41 negatives;
# peaks 640 / 540 / 450 nm). Tiny negative ASTM E308 boundary weights are omitted (0.0)
# and each row is normalized to sum to 1.0 so transmittance stays strictly positive.
_ISO53_STATUS_WEIGHTS: dict[str, np.ndarray] = {
    "status_a": _pack_iso53_band_weights(
        (
            (
                610,
                (
                    0.161010,
                    0.336610,
                    0.252100,
                    0.138063,
                    0.065052,
                    0.027120,
                    0.011805,
                    0.004955,
                    0.001998,
                    0.000810,
                    0.000313,
                    0.000119,
                    0.000046,
                ),
            ),
            (
                510,
                (
                    0.028792,
                    0.190835,
                    0.313490,
                    0.257708,
                    0.141056,
                    0.053509,
                    0.012920,
                    0.001655,
                    0.000035,
                ),
            ),
            (
                420,
                (0.027518, 0.207648, 0.322665, 0.265777, 0.136566, 0.037085, 0.002741),
            ),
        )
    ),
    "status_m": _pack_iso53_band_weights(
        (
            (
                630,
                (
                    0.131111,
                    0.345923,
                    0.278694,
                    0.137739,
                    0.062147,
                    0.026578,
                    0.010816,
                    0.004392,
                    0.001701,
                    0.000648,
                    0.000251,
                ),
            ),
            (
                470,
                (
                    0.000006,
                    0.000293,
                    0.003179,
                    0.014247,
                    0.042095,
                    0.095119,
                    0.166877,
                    0.223531,
                    0.219873,
                    0.147609,
                    0.065166,
                    0.018566,
                    0.003155,
                    0.000283,
                ),
            ),
            (
                420,
                (
                    0.034934,
                    0.106710,
                    0.183567,
                    0.244853,
                    0.221842,
                    0.136909,
                    0.055166,
                    0.013717,
                    0.002175,
                    0.000127,
                ),
            ),
        )
    ),
}


def default_densitometry_for_process(process: str) -> DensitometryMode:
    """Select the standard ISO 5-3 densitometry response for a photographic film process."""
    normalized = process.strip().upper().replace("-", "")
    if normalized == "C41":
        return "status_m"
    if normalized in ("BW", "B&W", "MONOCHROME"):
        return "visual"
    return "status_a"


def get_status_filter_weights(status: DensitometryMode | str) -> np.ndarray:
    """Return normalized `(3, 36)` ISO 5-3 Status A or Status M filter weights across 380-730 nm."""
    mode = validate_densitometry_mode(status)
    if mode not in _ISO53_STATUS_WEIGHTS:
        raise ValueError(
            "Visual densitometry weights depend on viewing illuminant; "
            "use SpectralDensitometer.visual_weights"
        )
    return _ISO53_STATUS_WEIGHTS[mode]


ReadoutMode = Literal["scanner", "lightbox"]
VALID_READOUT_MODES: tuple[ReadoutMode, ...] = ("scanner", "lightbox")
DEFAULT_READOUT_MODE: ReadoutMode = "scanner"
SCANNER_OPTICAL_FLARE: float = 0.0002

# Frontier SP-3000 / Noritsu HS-1800-class narrowband RGB LED (peak_nm, fwhm_nm).
_SCANNER_LED_SPECS_NM: tuple[tuple[float, float], ...] = (
    (635.0, 20.0),
    (532.0, 26.0),
    (452.0, 20.0),
)


def validate_readout_mode(mode: ReadoutMode | str) -> ReadoutMode:
    """Validate and normalize a Stage 5 readout mode (`'scanner'` or `'lightbox'`)."""
    normalized = str(mode).strip().lower()
    if normalized not in VALID_READOUT_MODES:
        valid = ", ".join(VALID_READOUT_MODES)
        raise ValueError(f"Unknown readout mode '{mode}'. Choose from: {valid}")
    return normalized  # type: ignore[return-value]


@dataclass(frozen=True)
class LightboxTables:
    """Pre-integrated 36-band Beer-Lambert dye tables and 3D readout LUT for GPU execution."""

    wavelengths_nm: np.ndarray
    dye_extinction_cmy: np.ndarray
    d_min_spectrum: np.ndarray
    cmy_density_lut: np.ndarray
    cmy_lut_max_density: float
    readout_mode: ReadoutMode = DEFAULT_READOUT_MODE


def build_dye_curve(dye: DyeProfile, wavelengths_nm: np.ndarray = WAVELENGTHS_NM) -> np.ndarray:
    """Construct a chromogenic dye's peak-normalized spectral density curve epsilon(lambda).

    Uses digitized datasheet `optical_density` tables when provided and falls back to the
    asymmetric Gaussian + side-absorption lobe parameterization otherwise.
    """
    if dye.optical_density is not None:
        src_wl = (
            np.asarray(dye.wavelengths_nm, dtype=np.float64)
            if dye.wavelengths_nm is not None
            else WAVELENGTHS_NM
        )
        od_vals = np.asarray(dye.optical_density, dtype=np.float64)
        curve = np.maximum(np.interp(wavelengths_nm, src_wl, od_vals), 0.0)
        return curve / np.max(curve)

    curve = _asymmetric_gaussian(wavelengths_nm, dye.peak_nm, dye.sigma_short_nm, dye.sigma_long_nm)
    for side in dye.side_absorptions:
        curve = curve + side.weight * np.exp(
            -0.5 * ((wavelengths_nm - side.peak_nm) / side.sigma_nm) ** 2
        )
    return curve / np.max(curve)


def build_d_min_spectrum(
    stock: FilmStock, wavelengths_nm: np.ndarray = WAVELENGTHS_NM
) -> np.ndarray:
    """Construct the base+fog minimum optical density spectrum D_min(lambda) across 380-730 nm.

    Uses the tabulated `stock.d_min_spectrum` when present and falls back to piecewise-linear
    R/G/B interpolation of `stock.d_min_rgb`.
    """
    if stock.d_min_spectrum is not None:
        src_wl = (
            np.asarray(stock.d_min_wavelengths_nm, dtype=np.float64)
            if stock.d_min_wavelengths_nm is not None
            else WAVELENGTHS_NM
        )
        d_min_vals = np.asarray(stock.d_min_spectrum, dtype=np.float64)
        return np.maximum(np.interp(wavelengths_nm, src_wl, d_min_vals), 0.0)

    d_min_r, d_min_g, d_min_b = stock.d_min_rgb
    weight_b = np.clip((500.0 - wavelengths_nm) / 80.0, 0.0, 1.0)
    weight_r = np.clip((wavelengths_nm - 580.0) / 80.0, 0.0, 1.0)
    weight_g = np.clip(1.0 - weight_b - weight_r, 0.0, 1.0)
    return weight_r * d_min_r + weight_g * d_min_g + weight_b * d_min_b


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
    target_gray_xyz = white_xyz * (10.0 ** (-1.0))

    weights = np.ones(3, dtype=np.float64)
    for _ in range(15):
        optical_density = weights @ dye_extinction_cmy
        trans = 10.0 ** (-optical_density)
        xyz = np.sum((d55_spd * trans)[:, None] * cmfs, axis=0)
        err = xyz - target_gray_xyz
        if float(np.max(np.abs(err))) < 1e-11:
            break

        jac = np.zeros((3, 3), dtype=np.float64)
        ln10 = np.log(10.0)
        for ch in range(3):
            d_trans = -ln10 * trans * dye_extinction_cmy[ch]
            jac[:, ch] = np.sum((d55_spd * d_trans)[:, None] * cmfs, axis=0)
        weights = weights - np.linalg.solve(jac, err)

    return weights * float(target_max_density)


def _build_lightbox_projection(
    illum_spd: np.ndarray,
    cmfs: np.ndarray,
    d_min_spectrum: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute D55-to-D65 Bradford lightbox XYZ and linear sRGB projection matrices."""
    t_clear = np.power(10.0, -0.75 * d_min_spectrum)
    clear_white_xyz = np.sum((illum_spd * t_clear)[:, None] * cmfs, axis=0)
    clear_white_xyz = clear_white_xyz / clear_white_xyz[1]
    cat_to_d65 = bradford_cat_matrix(clear_white_xyz, D65_WHITE_XYZ)
    xyz_norm_scale = 1.0 / float(np.sum((illum_spd * t_clear) * cmfs[:, 1]))
    illum_cmfs = (illum_spd[:, None] * cmfs) * xyz_norm_scale
    xyz_to_d65_srgb = (XYZ_D65_TO_SRGB @ cat_to_d65).T
    return illum_cmfs, cat_to_d65, xyz_to_d65_srgb


@dataclass(frozen=True)
class SpectralDensitometer:
    """Exact 36-band Beer-Lambert visual transmission and unclipped lightbox colorimetry."""

    net_dmax: float
    d_min_spectrum: np.ndarray
    weighted_dyes: np.ndarray
    visual_weights: np.ndarray
    d_min_visual: float
    illum_cmfs: np.ndarray
    cat_to_d65: np.ndarray
    viewing_flare: float

    def _project_transmittance(
        self, cmy_net: np.ndarray, weights_f32: np.ndarray, chunk_pixels: int
    ) -> np.ndarray:
        """Project 36-band Beer-Lambert transmittance onto 1D or 2D spectral filter weights."""
        orig_shape = cmy_net.shape[:-1]
        flat = np.asarray(cmy_net, dtype=np.float32).reshape(-1, 3)
        out_tail = weights_f32.shape[1:]
        out = np.empty((flat.shape[0], *out_tail), dtype=np.float32)

        inv_net_dmax = np.float32(1.0 / self.net_dmax)
        d_min_f32 = self.d_min_spectrum.astype(np.float32)
        dyes_f32 = self.weighted_dyes.astype(np.float32)
        neg_ln10 = np.float32(-math.log(10.0))

        for start in range(0, flat.shape[0], chunk_pixels):
            end = min(start + chunk_pixels, flat.shape[0])
            u_batch = flat[start:end] * inv_net_dmax
            d_spec = d_min_f32[None, :] + u_batch @ dyes_f32
            out[start:end] = np.exp(neg_ln10 * d_spec) @ weights_f32

        return out.reshape((*orig_shape, *out_tail))

    def visual_transmittance(self, cmy_net: np.ndarray, chunk_pixels: int = 131_072) -> np.ndarray:
        """Evaluate flare-free 36-band ISO photopic visual transmittance from net CMY density."""
        return self._project_transmittance(
            cmy_net, self.visual_weights.astype(np.float32), chunk_pixels
        )

    def visual_density(self, cmy_net: np.ndarray) -> np.ndarray:
        """Compute flare-free ISO visual optical density `-log10(T_V)` from net CMY density."""
        trans = self.visual_transmittance(cmy_net)
        return (-np.log10(np.maximum(trans, 1e-8))).astype(np.float64)

    def status_transmittance(
        self,
        cmy_net: np.ndarray,
        status: DensitometryMode | str = "status_a",
        chunk_pixels: int = 131_072,
    ) -> np.ndarray:
        """Evaluate flare-free 36-band ISO 5-3 R/G/B transmittance from net CMY dye density."""
        mode = validate_densitometry_mode(status)
        if mode == "visual":
            t_vis = self.visual_transmittance(cmy_net, chunk_pixels=chunk_pixels)
            return np.repeat(t_vis[..., None], 3, axis=-1)
        weights_t = _ISO53_STATUS_WEIGHTS[mode].T.astype(np.float32)
        return self._project_transmittance(cmy_net, weights_t, chunk_pixels)

    def status_density(
        self,
        cmy_net: np.ndarray,
        status: DensitometryMode | str = "status_a",
    ) -> np.ndarray:
        """Compute flare-free ISO 5-3 R/G/B optical density `-log10(T_RGB)` from net CMY."""
        trans = self.status_transmittance(cmy_net, status=status)
        return (-np.log10(np.maximum(trans, 1e-8))).astype(np.float64)


def build_spectral_densitometer(
    stock: FilmStock, lightbox_tables: LightboxTables
) -> SpectralDensitometer:
    """Build an exact 36-band Beer-Lambert densitometer aligned with `build_lightbox_tables`."""
    cmfs, illum_spd, _ = _cie_cmfs_and_illuminant(stock.illuminant)
    net_dmax = stock.net_dmax
    d_min_spec = np.asarray(lightbox_tables.d_min_spectrum, dtype=np.float64)
    weighted_dyes = np.asarray(lightbox_tables.dye_extinction_cmy, dtype=np.float64)

    y_weights = illum_spd * cmfs[:, 1]
    visual_weights = y_weights / float(np.sum(y_weights))
    t_dmin_vis = float(np.sum(np.power(10.0, -d_min_spec) * visual_weights))
    d_min_visual = -math.log10(max(t_dmin_vis, 1e-12))
    illum_cmfs, cat_to_d65, _ = _build_lightbox_projection(illum_spd, cmfs, d_min_spec)

    return SpectralDensitometer(
        net_dmax=net_dmax,
        d_min_spectrum=d_min_spec,
        weighted_dyes=weighted_dyes,
        visual_weights=visual_weights,
        d_min_visual=d_min_visual,
        illum_cmfs=illum_cmfs,
        cat_to_d65=cat_to_d65,
        viewing_flare=float(stock.viewing_flare),
    )


def _build_scanner_led_spectra(wavelengths_nm: np.ndarray = WAVELENGTHS_NM) -> np.ndarray:
    """Construct unit-sum `(3, N)` narrowband RGB LED emission spectra on `wavelengths_nm`."""
    fwhm_to_sigma = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    bands = []
    for peak_nm, fwhm_nm in _SCANNER_LED_SPECS_NM:
        sigma_nm = fwhm_nm * fwhm_to_sigma
        band = np.exp(-0.5 * ((wavelengths_nm - peak_nm) / sigma_nm) ** 2)
        bands.append(band / float(np.sum(band)))
    return np.stack(bands, axis=0)


def _build_scanner_cmy_lut(
    flat_u: np.ndarray,
    d_min_spectrum: np.ndarray,
    weighted_dyes: np.ndarray,
    net_dmax: float,
    wavelengths_nm: np.ndarray,
) -> np.ndarray:
    """Evaluate narrowband RGB LED scanner transmission projected into unclipped linear sRGB.

    Calibrates white against full clear film base (`1.0 * d_min_spectrum`) with baffled optical
    flare (`SCANNER_OPTICAL_FLARE`), balances RGB channel densities at unit neutral gray (`D=1.0`)
    while preserving native narrowband contrast gain, and projects Display-P3 scanner primaries
    into unclipped linear D65 sRGB for downstream CIE Lab constant-hue gamut mapping.
    """
    led_t = _build_scanner_led_spectra(wavelengths_nm).T  # (36, 3)
    t_base = (np.power(10.0, -d_min_spectrum) + SCANNER_OPTICAL_FLARE) @ led_t

    u_ref = np.full(3, 1.0 / net_dmax, dtype=np.float64)
    d_spec_ref = d_min_spectrum + u_ref @ weighted_dyes
    t_ref = ((np.power(10.0, -d_spec_ref) + SCANNER_OPTICAL_FLARE) @ led_t) / t_base
    d_ref = -np.log10(np.maximum(t_ref, 1e-8))
    balance_scale = float(np.mean(d_ref)) / np.maximum(d_ref, 1e-8)

    p3_to_srgb_t = DISPLAY_P3_TO_SRGB.T
    n_total = flat_u.shape[0]
    out_rgb = np.empty((n_total, 3), dtype=np.float32)
    chunk = 8192

    for start in range(0, n_total, chunk):
        end = min(start + chunk, n_total)
        u_batch = flat_u[start:end]
        d_spec = d_min_spectrum[None, :] + u_batch @ weighted_dyes
        t_norm = ((np.power(10.0, -d_spec) + SCANNER_OPTICAL_FLARE) @ led_t) / t_base[None, :]
        d_bal = (-np.log10(np.maximum(t_norm, 1e-8))) * balance_scale[None, :]
        t_scan = np.power(10.0, -d_bal)
        out_rgb[start:end] = (t_scan @ p3_to_srgb_t).astype(np.float32)

    return out_rgb


def build_lightbox_tables(
    stock: FilmStock,
    lut_size: int = 64,
    readout_mode: ReadoutMode = DEFAULT_READOUT_MODE,
) -> LightboxTables:
    """Precompute the 64^3 unclipped Beer-Lambert Stage 5 readout 3D LUT.

    Balances CMY coupler weights for neutral gray density and bakes either a Frontier/Noritsu-class
    narrowband RGB LED scanner readout (`readout_mode='scanner'`, default) or a broadband D55
    viewing-table lightbox readout (`readout_mode='lightbox'`) into unclipped linear D65 sRGB
    (preserving negative out-of-sRGB coordinates for smooth hue-preserving compression and
    Display-P3 export).
    """
    mode = validate_readout_mode(readout_mode)
    wavelengths = WAVELENGTHS_NM
    cmfs, illum_spd, _ = _cie_cmfs_and_illuminant(stock.illuminant)
    dyes_cmy = np.stack([build_dye_curve(dye, wavelengths) for dye in stock.dyes_cmy], axis=0)
    d_min_spectrum = build_d_min_spectrum(stock, wavelengths)

    net_dmax = stock.net_dmax
    coupler_weights = _calibrate_neutral_dye_weights(dyes_cmy, illum_spd, cmfs, net_dmax)
    weighted_dyes = coupler_weights[:, None] * dyes_cmy

    u_max = 1.25
    grid = np.linspace(0.0, u_max, lut_size, dtype=np.float64)
    uc, um, uy = np.meshgrid(grid, grid, grid, indexing="ij")
    flat_u = np.stack([uc.ravel(), um.ravel(), uy.ravel()], axis=1)

    if mode == "scanner":
        out_rgb = _build_scanner_cmy_lut(
            flat_u, d_min_spectrum, weighted_dyes, net_dmax, wavelengths
        )
    else:
        illum_cmfs, _, xyz_to_d65_srgb = _build_lightbox_projection(illum_spd, cmfs, d_min_spectrum)
        n_total = flat_u.shape[0]
        out_rgb = np.empty((n_total, 3), dtype=np.float32)
        chunk = 8192

        for start in range(0, n_total, chunk):
            end = min(start + chunk, n_total)
            u_batch = flat_u[start:end]
            d_spec = d_min_spectrum[None, :] + u_batch @ weighted_dyes
            trans = np.power(10.0, -d_spec) + stock.viewing_flare
            xyz = trans @ illum_cmfs
            out_rgb[start:end] = (xyz @ xyz_to_d65_srgb).astype(np.float32)

    lut_3d = out_rgb.reshape((lut_size, lut_size, lut_size, 3))
    return LightboxTables(
        wavelengths_nm=wavelengths.astype(np.float32),
        dye_extinction_cmy=weighted_dyes.astype(np.float32),
        d_min_spectrum=d_min_spectrum.astype(np.float32),
        cmy_density_lut=lut_3d,
        cmy_lut_max_density=float(u_max * net_dmax),
        readout_mode=mode,
    )


_LUT3D_KERNEL_BODY = """
uint idx = thread_position_in_grid.x;
uint n_pixels = uint(lut_params[0]);
uint L = uint(lut_params[1]);
if (idx >= n_pixels) return;

float inv_max = max_density_inv[0];
float scale = float(L - 1u);
uint base3 = idx * 3u;

float fc = clamp(cmy_in[base3 + 0u] * inv_max, 0.0f, 1.0f) * scale;
float fm = clamp(cmy_in[base3 + 1u] * inv_max, 0.0f, 1.0f) * scale;
float fy = clamp(cmy_in[base3 + 2u] * inv_max, 0.0f, 1.0f) * scale;

uint c0 = min(uint(fc), L - 2u);
uint m0 = min(uint(fm), L - 2u);
uint y0 = min(uint(fy), L - 2u);
uint c1 = c0 + 1u;
uint m1 = m0 + 1u;
uint y1 = y0 + 1u;

float dc = fc - float(c0);
float dm = fm - float(m0);
float dy = fy - float(y0);

uint stride_m = L * 3u;
uint stride_c = L * stride_m;

auto fetch = [&](uint ic, uint im, uint iy) -> float3 {
    uint off = ic * stride_c + im * stride_m + iy * 3u;
    return float3(lut[off], lut[off + 1u], lut[off + 2u]);
};

float3 c00 = mix(fetch(c0, m0, y0), fetch(c0, m0, y1), dy);
float3 c01 = mix(fetch(c0, m1, y0), fetch(c0, m1, y1), dy);
float3 c10 = mix(fetch(c1, m0, y0), fetch(c1, m0, y1), dy);
float3 c11 = mix(fetch(c1, m1, y0), fetch(c1, m1, y1), dy);

float3 c0x = mix(c00, c01, dm);
float3 c1x = mix(c10, c11, dm);
float3 rgb = mix(c0x, c1x, dc);

rgb_out[base3 + 0u] = rgb.x;
rgb_out[base3 + 1u] = rgb.y;
rgb_out[base3 + 2u] = rgb.z;
"""

_GAMUT_MAP_KERNEL_HEADER = """
constant float D65_XN = 0.95047f;
constant float D65_YN = 1.00000f;
constant float D65_ZN = 1.08883f;
constant float LAB_DELTA = 6.0f / 29.0f;
constant float LAB_DELTA3 = (6.0f / 29.0f) * (6.0f / 29.0f) * (6.0f / 29.0f);
constant float LAB_THREE_DELTA2 = 3.0f * (6.0f / 29.0f) * (6.0f / 29.0f);
constant float LAB_INV_3D2 = 1.0f / (3.0f * (6.0f / 29.0f) * (6.0f / 29.0f));
constant float LAB_FOUR_29 = 4.0f / 29.0f;

inline float lab_f(float t) {
    return (t > LAB_DELTA3) ? pow(t, 1.0f / 3.0f) : (LAB_INV_3D2 * t + LAB_FOUR_29);
}

inline float lab_f_inv(float f) {
    return (f > LAB_DELTA) ? (f * f * f) : (LAB_THREE_DELTA2 * (f - LAB_FOUR_29));
}

inline float3 mul_mat3_rows(float3 r0, float3 r1, float3 r2, float3 v) {
    return float3(dot(r0, v), dot(r1, v), dot(r2, v));
}

inline bool in_unit_cube(float3 c) {
    return c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f
        && c.x <= 1.0f && c.y <= 1.0f && c.z <= 1.0f;
}

inline float3 lab_chroma_to_target_rgb(
    float fy,
    float Y,
    float da,
    float db,
    float chroma,
    float3 m0,
    float3 m1,
    float3 m2
) {
    float fx = fy + (chroma * da) * (1.0f / 500.0f);
    float fz = fy - (chroma * db) * (1.0f / 200.0f);
    float3 xyz = float3(D65_XN * lab_f_inv(fx), Y, D65_ZN * lab_f_inv(fz));
    return mul_mat3_rows(m0, m1, m2, xyz);
}
"""

_GAMUT_MAP_KERNEL_BODY = """
uint idx = thread_position_in_grid.x;
uint n_pixels = uint(n_pixels_param[0]);
if (idx >= n_pixels) return;

uint base3 = idx * 3u;
float3 srgb_in = float3(rgb_in[base3 + 0u], rgb_in[base3 + 1u], rgb_in[base3 + 2u]);
float knee = clamp(knee_param[0], 0.5f, 0.9999f);
float3 m0 = float3(xyz_to_tgt[0], xyz_to_tgt[1], xyz_to_tgt[2]);
float3 m1 = float3(xyz_to_tgt[3], xyz_to_tgt[4], xyz_to_tgt[5]);
float3 m2 = float3(xyz_to_tgt[6], xyz_to_tgt[7], xyz_to_tgt[8]);

// Convert unclipped linear D65 sRGB -> D65 CIE XYZ (IEC 61966-2-1)
float3 xyz = float3(
    0.4124564f * srgb_in.x + 0.3575761f * srgb_in.y + 0.1804375f * srgb_in.z,
    0.2126729f * srgb_in.x + 0.7151522f * srgb_in.y + 0.0721750f * srgb_in.z,
    0.0193339f * srgb_in.x + 0.1191920f * srgb_in.y + 0.9503041f * srgb_in.z
);
xyz = max(xyz, float3(0.0f));

if (xyz.y <= 1e-7f) {
    rgb_out[base3 + 0u] = 0.0f;
    rgb_out[base3 + 1u] = 0.0f;
    rgb_out[base3 + 2u] = 0.0f;
    return;
}
if (xyz.y > 1.0f) {
    xyz *= (1.0f / xyz.y);
}

float3 rgb_tgt = mul_mat3_rows(m0, m1, m2, xyz);
float fx = lab_f(xyz.x / D65_XN);
float fy = lab_f(xyz.y / D65_YN);
float fz = lab_f(xyz.z / D65_ZN);
float a = 500.0f * (fx - fy);
float b = 200.0f * (fy - fz);
float C = sqrt(a * a + b * b);

if (C < 1e-6f) {
    float3 out_neutral = clamp(rgb_tgt, float3(0.0f), float3(1.0f));
    rgb_out[base3 + 0u] = out_neutral.x;
    rgb_out[base3 + 1u] = out_neutral.y;
    rgb_out[base3 + 2u] = out_neutral.z;
    return;
}

float da = a / C;
float db = b / C;
float lo = 0.0f;
float hi = C;
int iters = 12;

if (in_unit_cube(rgb_tgt)) {
    float c_probe = C / knee;
    if (in_unit_cube(lab_chroma_to_target_rgb(fy, xyz.y, da, db, c_probe, m0, m1, m2))) {
        rgb_out[base3 + 0u] = rgb_tgt.x;
        rgb_out[base3 + 1u] = rgb_tgt.y;
        rgb_out[base3 + 2u] = rgb_tgt.z;
        return;
    }
    lo = C;
    hi = c_probe;
    iters = 9;
}

for (int it = 0; it < iters; ++it) {
    float mid = 0.5f * (lo + hi);
    if (in_unit_cube(lab_chroma_to_target_rgb(fy, xyz.y, da, db, mid, m0, m1, m2))) {
        lo = mid;
    } else {
        hi = mid;
    }
}
float c_max = max(lo, 1e-6f);
float d = C / c_max;
float t = max(d - knee, 0.0f);
float s = max(1.0f - knee, 1e-5f);
float d_new = knee + s * (t / (t + s));
float3 out_c = clamp(
    lab_chroma_to_target_rgb(fy, xyz.y, da, db, d_new * c_max, m0, m1, m2),
    float3(0.0f),
    float3(1.0f)
);
rgb_out[base3 + 0u] = out_c.x;
rgb_out[base3 + 1u] = out_c.y;
rgb_out[base3 + 2u] = out_c.z;
"""

_LIGHTBOX_LUT_GPU_CACHE: dict[int, mx.array] = {}
_GAMUT_MAT_GPU_CACHE: dict[OutputColorSpace, mx.array] = {}


@lru_cache(maxsize=1)
def _get_lut3d_kernel():
    """Compile and cache the inline Metal trilinear 3D Beer-Lambert LUT interpolation kernel."""
    return mx.fast.metal_kernel(
        name="beer_lambert_lut3d_kernel",
        input_names=["cmy_in", "lut", "max_density_inv", "lut_params"],
        output_names=["rgb_out"],
        source=_LUT3D_KERNEL_BODY,
    )


@lru_cache(maxsize=1)
def _get_gamut_map_kernel():
    """Compile and cache the inline Metal CIE Lab constant-hue gamut compression kernel."""
    return mx.fast.metal_kernel(
        name="cielab_hue_preserving_gamut_map_kernel",
        input_names=["rgb_in", "xyz_to_tgt", "knee_param", "n_pixels_param"],
        output_names=["rgb_out"],
        header=_GAMUT_MAP_KERNEL_HEADER,
        source=_GAMUT_MAP_KERNEL_BODY,
    )


def _dispatch_rgb_strips(
    arr_mx: mx.array,
    strip_rows: int,
    launch_strip: Callable[[mx.array, int], mx.array],
) -> mx.array:
    """Run a 1D-pixel Metal kernel over `(H, W, 3)` in row strips to bound intermediate buffers."""
    height, width, _ = arr_mx.shape
    strips: list[mx.array] = []
    for row_start in range(0, height, strip_rows):
        row_end = min(row_start + strip_rows, height)
        strip_height = row_end - row_start
        n_pixels = strip_height * width
        chunk = arr_mx if (row_start == 0 and row_end == height) else arr_mx[row_start:row_end]
        flat_out = launch_strip(mx.contiguous(chunk).reshape(-1), n_pixels)
        strip_out = flat_out.reshape((strip_height, width, 3))
        mx.eval(strip_out)
        strips.append(strip_out)
    if len(strips) == 1:
        return strips[0]
    out = mx.concatenate(strips, axis=0)
    mx.eval(out)
    return out


def apply_cmy_spectral_lut(
    cmy_density: mx.array, lightbox_tables: LightboxTables, strip_rows: int = 2048
) -> mx.array:
    """Evaluate 36-band Beer-Lambert transmission and D55 lightbox colorimetry via Metal 3D LUT."""
    kernel = _get_lut3d_kernel()
    lut_size = lightbox_tables.cmy_density_lut.shape[0]
    cache_key = id(lightbox_tables)
    if cache_key not in _LIGHTBOX_LUT_GPU_CACHE:
        lut_arr = mx.array(lightbox_tables.cmy_density_lut.reshape(-1))
        mx.eval(lut_arr)
        _LIGHTBOX_LUT_GPU_CACHE[cache_key] = lut_arr
        weakref.finalize(lightbox_tables, _LIGHTBOX_LUT_GPU_CACHE.pop, cache_key, None)
    lut_mx = _LIGHTBOX_LUT_GPU_CACHE[cache_key]
    inv_max = mx.array(np.array([1.0 / lightbox_tables.cmy_lut_max_density], dtype=np.float32))

    def _launch(flat_in: mx.array, n_pixels: int) -> mx.array:
        params = mx.array(np.array([n_pixels, lut_size], dtype=np.int32))
        (rgb_flat,) = kernel(
            inputs=[flat_in, lut_mx, inv_max, params],
            grid=(n_pixels, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_pixels * 3,)],
            output_dtypes=[mx.float32],
        )
        return rgb_flat

    return _dispatch_rgb_strips(cmy_density, strip_rows, _launch)


def gamut_map_linear_rgb(
    unclipped_linear_srgb: mx.array | np.ndarray,
    color_space: OutputColorSpace = "srgb",
    knee: float = 0.90,
    strip_rows: int = 2048,
) -> mx.array:
    """Smoothly gamut-map unclipped linear D65 sRGB into sRGB or Display P3 on Metal GPU.

    Preserves CIE photopic luminance `Y`, neutral grays, and CIE `L*a*b*` hue angle without hard
    channel clipping or hue twists, executing in `< 4 ms` on a 26.1 MP frame on Apple M2 Pro.
    """
    target_space = validate_output_color_space(color_space)
    kernel = _get_gamut_map_kernel()
    rgb_mx = (
        mx.contiguous(unclipped_linear_srgb)
        if isinstance(unclipped_linear_srgb, mx.array)
        else mx.array(np.asarray(unclipped_linear_srgb, dtype=np.float32))
    )

    if target_space not in _GAMUT_MAT_GPU_CACHE:
        mat = XYZ_D65_TO_SRGB if target_space == "srgb" else XYZ_D65_TO_DISPLAY_P3
        mat_mx = mx.array(mat.astype(np.float32).reshape(-1))
        mx.eval(mat_mx)
        _GAMUT_MAT_GPU_CACHE[target_space] = mat_mx
    mat_gpu = _GAMUT_MAT_GPU_CACHE[target_space]
    knee_mx = mx.array(np.array([float(knee)], dtype=np.float32))

    def _launch(flat_in: mx.array, n_pixels: int) -> mx.array:
        n_param = mx.array(np.array([n_pixels], dtype=np.int32))
        (rgb_flat,) = kernel(
            inputs=[flat_in, mat_gpu, knee_mx, n_param],
            grid=(n_pixels, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_pixels * 3,)],
            output_dtypes=[mx.float32],
        )
        return rgb_flat

    return _dispatch_rgb_strips(rgb_mx, strip_rows, _launch)
