"""36-band Beer-Lambert film transmission and ISO 5-3 Status A/M densitometry."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import yaml

from src.physics.spectral import WAVELENGTHS_NM, _cie_cmfs_and_illuminant
from src.utils.colorimetry import D65_WHITE_XYZ, XYZ_D65_TO_SRGB, bradford_cat_matrix
from src.utils.stocks import (
    DensitometryMode,
    DyeProfile,
    FilmStock,
    validate_densitometry_mode,
)

if TYPE_CHECKING:
    from src.physics.readout.medium import ReadoutTables

_DEFAULT_READOUT_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "config" / "readout_config.yaml"
)


@dataclass(frozen=True)
class ReadoutConfig:
    """Declarative ISO 5-3 densitometer filter weights and virtual scanner hardware specs."""

    status_weights: dict[str, np.ndarray]
    scanner_optical_flare: float
    scanner_led_specs_nm: tuple[tuple[float, float], ...]


def _pack_iso53_band_weights(
    bands: tuple[tuple[int, tuple[float, ...]], ...],
) -> np.ndarray:
    """Place compact ISO 5-3 filter segments onto the `WAVELENGTHS_NM` grid."""
    grid_start_nm = float(WAVELENGTHS_NM[0])
    grid_step_nm = float(WAVELENGTHS_NM[1] - WAVELENGTHS_NM[0])
    weights = np.zeros((len(bands), len(WAVELENGTHS_NM)), dtype=np.float64)
    for channel, (start_nm, values) in enumerate(bands):
        start_index = int(round((start_nm - grid_start_nm) / grid_step_nm))
        weights[channel, start_index : start_index + len(values)] = values
    return weights / weights.sum(axis=1, keepdims=True)


@lru_cache(maxsize=2)
def load_readout_config(path: Path | None = None) -> ReadoutConfig:
    """Load and cache ISO 5-3 densitometry weights and virtual scanner specs from YAML."""
    config_path = path if path is not None else _DEFAULT_READOUT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    status_weights: dict[str, np.ndarray] = {}
    for status_key, channels in raw["iso53_status_weights"].items():
        bands = tuple(
            (
                int(channels[channel]["start_nm"]),
                tuple(float(val) for val in channels[channel]["weights"]),
            )
            for channel in ("red", "green", "blue")
        )
        status_weights[str(status_key).strip().lower()] = _pack_iso53_band_weights(bands)

    scanner_raw = raw["scanner"]
    flare = float(scanner_raw["optical_flare"])
    leds = tuple(
        (
            float(scanner_raw["led_bands_nm"][channel]["peak_nm"]),
            float(scanner_raw["led_bands_nm"][channel]["fwhm_nm"]),
        )
        for channel in ("red", "green", "blue")
    )
    return ReadoutConfig(
        status_weights=status_weights,
        scanner_optical_flare=flare,
        scanner_led_specs_nm=leds,
    )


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
    status_weights = load_readout_config().status_weights
    if mode not in status_weights:
        raise ValueError(
            "Visual densitometry weights depend on viewing illuminant; "
            "use SpectralDensitometer.visual_weights"
        )
    return status_weights[mode]


def build_dye_curve(dye: DyeProfile, wavelengths_nm: np.ndarray = WAVELENGTHS_NM) -> np.ndarray:
    """Construct a chromogenic dye's peak-normalized spectral density curve epsilon(lambda)."""
    source_wl = np.asarray(dye.wavelengths_nm, dtype=np.float64)
    optical_density = np.asarray(dye.optical_density, dtype=np.float64)
    curve = np.maximum(np.interp(wavelengths_nm, source_wl, optical_density), 0.0)
    return curve / np.max(curve)


def build_d_min_spectrum(
    stock: FilmStock, wavelengths_nm: np.ndarray = WAVELENGTHS_NM
) -> np.ndarray:
    """Construct the base+fog minimum optical density spectrum D_min(lambda) across 380-730 nm."""
    source_wl = np.asarray(stock.d_min_wavelengths_nm, dtype=np.float64)
    d_min_values = np.asarray(stock.d_min_spectrum, dtype=np.float64)
    return np.maximum(np.interp(wavelengths_nm, source_wl, d_min_values), 0.0)


def _build_mask_consumption_cmy(
    stock: FilmStock,
    d_min_spectrum: np.ndarray,
    wavelengths_nm: np.ndarray = WAVELENGTHS_NM,
) -> np.ndarray:
    """Build `(3, 36)` unreacted C-41 colored-coupler consumption spectra for C, M, Y."""
    mask_cmy = np.zeros((3, len(wavelengths_nm)), dtype=np.float64)
    spec = stock.colored_coupler_mask
    if spec is None:
        return mask_cmy
    if spec.cyan_coupler is not None and spec.cyan_coupler.peak_density > 0.0:
        mask_cmy[0] = spec.cyan_coupler.peak_density * build_dye_curve(
            spec.cyan_coupler.profile, wavelengths_nm
        )
    if spec.magenta_coupler is not None and spec.magenta_coupler.peak_density > 0.0:
        mask_cmy[1] = spec.magenta_coupler.peak_density * build_dye_curve(
            spec.magenta_coupler.profile, wavelengths_nm
        )
    min_residual = float(np.min(d_min_spectrum - np.sum(mask_cmy, axis=0)))
    if min_residual < -1e-4:
        raise ValueError(
            f"Stock '{stock.key}' colored_coupler_mask exceeds d_min_spectrum "
            f"(min residual {min_residual:.4f} OD)"
        )
    return mask_cmy


def _calibrate_neutral_dye_weights(
    dye_extinction_cmy: np.ndarray,
    *,
    d55_spd: np.ndarray,
    cmfs: np.ndarray,
    target_max_density: float,
) -> np.ndarray:
    """Solve factory coupler weights (w_C, w_M, w_Y) so unit E-6 dye yields neutral gray."""
    white_xyz = np.sum(d55_spd[:, None] * cmfs, axis=0)
    target_gray_xyz = white_xyz * (10.0 ** (-1.0))

    weights = np.ones(3, dtype=np.float64)
    for _ in range(15):
        optical_density = weights @ dye_extinction_cmy
        transmittance = 10.0 ** (-optical_density)
        xyz = np.sum((d55_spd * transmittance)[:, None] * cmfs, axis=0)
        error = xyz - target_gray_xyz
        if float(np.max(np.abs(error))) < 1e-11:
            break

        jacobian = np.zeros((3, 3), dtype=np.float64)
        ln10 = np.log(10.0)
        for channel in range(3):
            d_trans = -ln10 * transmittance * dye_extinction_cmy[channel]
            jacobian[:, channel] = np.sum((d55_spd * d_trans)[:, None] * cmfs, axis=0)
        weights = weights - np.linalg.solve(jacobian, error)

    return weights * float(target_max_density)


def _calibrate_c41_dye_weights(
    dye_extinction_cmy: np.ndarray,
    *,
    d_min_spectrum: np.ndarray,
    mask_consumption_cmy: np.ndarray,
    d_max_rgb: tuple[float, float, float],
) -> np.ndarray:
    """Solve C-41 image-dye weights so unit dye `(1, 1, 1)` matches Status M `d_max_rgb`."""
    status_m_weights = get_status_filter_weights("status_m")
    target_status_m = np.asarray(d_max_rgb, dtype=np.float64)
    t_min_status_m = np.power(10.0, -d_min_spectrum) @ status_m_weights.T
    d_min_status_m = -np.log10(np.maximum(t_min_status_m, 1e-12))
    total_mask = np.sum(mask_consumption_cmy, axis=0)

    weights = np.maximum(target_status_m - d_min_status_m, 0.25)
    for _ in range(20):
        density_spectrum = d_min_spectrum + weights @ dye_extinction_cmy - total_mask
        trans_spectrum = np.power(10.0, -np.maximum(density_spectrum, 0.0))
        trans_status_m = np.maximum(trans_spectrum @ status_m_weights.T, 1e-12)
        density_status_m = -np.log10(trans_status_m)
        error = density_status_m - target_status_m
        if float(np.max(np.abs(error))) < 1e-10:
            break
        jacobian = (
            status_m_weights @ (trans_spectrum[:, None] * dye_extinction_cmy.T)
        ) / trans_status_m[:, None]
        weights = np.maximum(weights - np.linalg.solve(jacobian, error), 1e-4)

    deltas = weights[:, None] * dye_extinction_cmy - mask_consumption_cmy
    for u_cyan in (0.0, 1.0):
        for u_magenta in (0.0, 1.0):
            for u_yellow in (0.0, 1.0):
                d_corner = d_min_spectrum + np.array([u_cyan, u_magenta, u_yellow]) @ deltas
                if float(np.min(d_corner)) < -1e-4:
                    raise ValueError(
                        "C-41 colored-coupler calibration produced negative optical density "
                        f"({float(np.min(d_corner)):.4f}) at corner "
                        f"{(u_cyan, u_magenta, u_yellow)}"
                    )
    return weights


def _build_lightbox_projection(
    illum_spd: np.ndarray,
    cmfs: np.ndarray,
    d_min_spectrum: np.ndarray,
    *,
    adapt_to_clear_base: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute D55-to-D65 Bradford lightbox XYZ and linear sRGB projection matrices."""
    t_ref = (
        np.power(10.0, -0.75 * d_min_spectrum)
        if adapt_to_clear_base
        else np.ones_like(d_min_spectrum)
    )
    white_xyz = np.sum((illum_spd * t_ref)[:, None] * cmfs, axis=0)
    white_xyz = white_xyz / white_xyz[1]
    cat_to_d65 = bradford_cat_matrix(white_xyz, D65_WHITE_XYZ)
    xyz_norm_scale = 1.0 / float(np.sum((illum_spd * t_ref) * cmfs[:, 1]))
    illum_cmfs = (illum_spd[:, None] * cmfs) * xyz_norm_scale
    xyz_to_d65_srgb = (XYZ_D65_TO_SRGB @ cat_to_d65).T
    return illum_cmfs, cat_to_d65, xyz_to_d65_srgb


@dataclass(frozen=True)
class SpectralDensitometer:
    """Exact 36-band Beer-Lambert visual transmission and ISO 5-3 Status A/M densitometry."""

    net_dmax_rgb: tuple[float, float, float]
    d_min_spectrum: np.ndarray
    weighted_dyes: np.ndarray
    effective_dye_deltas: np.ndarray
    visual_weights: np.ndarray
    d_min_visual: float
    illum_cmfs: np.ndarray
    cat_to_d65: np.ndarray
    viewing_flare: float

    @property
    def net_dmax(self) -> float:
        """Return mean net peak dye density across R/G/B."""
        return sum(self.net_dmax_rgb) / 3.0

    def _project_transmittance(
        self, cmy_net: np.ndarray, weights_f32: np.ndarray, chunk_pixels: int
    ) -> np.ndarray:
        """Project 36-band Beer-Lambert transmittance onto 1D or 2D spectral filter weights."""
        orig_shape = cmy_net.shape[:-1]
        flat = np.asarray(cmy_net, dtype=np.float32).reshape(-1, 3)
        out_tail = weights_f32.shape[1:]
        out = np.empty((flat.shape[0], *out_tail), dtype=np.float32)

        inv_net_dmax = np.array([1.0 / density for density in self.net_dmax_rgb], dtype=np.float32)
        d_min_f32 = self.d_min_spectrum.astype(np.float32)
        deltas_f32 = self.effective_dye_deltas.astype(np.float32)
        neg_ln10 = np.float32(-math.log(10.0))

        for start in range(0, flat.shape[0], chunk_pixels):
            end = min(start + chunk_pixels, flat.shape[0])
            u_batch = flat[start:end] * inv_net_dmax[None, :]
            d_spec = np.maximum(d_min_f32[None, :] + u_batch @ deltas_f32, np.float32(0.0))
            out[start:end] = np.exp(neg_ln10 * d_spec) @ weights_f32

        return out.reshape((*orig_shape, *out_tail))

    def visual_transmittance(self, cmy_net: np.ndarray, chunk_pixels: int = 131_072) -> np.ndarray:
        """Evaluate flare-free 36-band ISO photopic visual transmittance from net CMY density."""
        return self._project_transmittance(
            cmy_net, self.visual_weights.astype(np.float32), chunk_pixels
        )

    def visual_density(self, cmy_net: np.ndarray) -> np.ndarray:
        """Compute flare-free ISO visual optical density `-log10(T_V)` from net CMY density."""
        transmittance = self.visual_transmittance(cmy_net)
        return (-np.log10(np.maximum(transmittance, 1e-8))).astype(np.float64)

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
        weights_t = get_status_filter_weights(mode).T.astype(np.float32)
        return self._project_transmittance(cmy_net, weights_t, chunk_pixels)

    def status_density(
        self,
        cmy_net: np.ndarray,
        status: DensitometryMode | str = "status_a",
    ) -> np.ndarray:
        """Compute flare-free ISO 5-3 R/G/B optical density `-log10(T_RGB)` from net CMY."""
        transmittance = self.status_transmittance(cmy_net, status=status)
        return (-np.log10(np.maximum(transmittance, 1e-8))).astype(np.float64)


def build_spectral_densitometer(
    stock: FilmStock, readout_tables: ReadoutTables
) -> SpectralDensitometer:
    """Build an exact 36-band Beer-Lambert densitometer aligned with `build_readout_tables`."""
    cmfs, illum_spd, _ = _cie_cmfs_and_illuminant(stock.illuminant)
    d_min_spec = np.asarray(readout_tables.d_min_spectrum, dtype=np.float64)
    weighted_dyes = np.asarray(readout_tables.dye_extinction_cmy, dtype=np.float64)
    effective_deltas = np.asarray(readout_tables.effective_dye_deltas_cmy, dtype=np.float64)

    y_weights = illum_spd * cmfs[:, 1]
    visual_weights = y_weights / float(np.sum(y_weights))
    t_dmin_vis = float(np.sum(np.power(10.0, -d_min_spec) * visual_weights))
    d_min_visual = -math.log10(max(t_dmin_vis, 1e-12))
    illum_cmfs, cat_to_d65, _ = _build_lightbox_projection(
        illum_spd, cmfs, d_min_spec, adapt_to_clear_base=not stock.is_negative
    )

    return SpectralDensitometer(
        net_dmax_rgb=readout_tables.net_dmax_rgb,
        d_min_spectrum=d_min_spec,
        weighted_dyes=weighted_dyes,
        effective_dye_deltas=effective_deltas,
        visual_weights=visual_weights,
        d_min_visual=d_min_visual,
        illum_cmfs=illum_cmfs,
        cat_to_d65=cat_to_d65,
        viewing_flare=float(stock.viewing_flare),
    )
