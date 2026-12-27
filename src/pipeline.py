"""Modular 5-stage E-6 silver-halide emulsion simulation pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from src.physics.chemistry import (
    AgitationMode,
    solve_e6_first_developer_chemistry,
    validate_agitation_mode,
    validate_push_stops,
)
from src.physics.crystals import (
    CalibratedCrystalParams,
    calibrate_stock_crystals,
    simulate_crystals_and_dye_clouds,
)
from src.physics.lightbox import (
    DEFAULT_READOUT_MODE,
    LightboxTables,
    ReadoutMode,
    apply_cmy_spectral_lut,
    build_lightbox_tables,
    gamut_map_linear_rgb,
    validate_readout_mode,
)
from src.physics.optics import apply_emulsion_optics
from src.physics.spectral import (
    InputColorSpace,
    SpectralTables,
    apply_actinic_spectral_lut,
    build_spectral_tables,
)
from src.physics.spectral_luts import DEFAULT_SPECTRAL_UPSAMPLER
from src.utils.colorimetry import OutputColorSpace, validate_output_color_space
from src.utils.export import linear_to_srgb
from src.utils.stocks import FILM_FORMATS_MM, FilmStock, default_stocks_dir, load_stock

_CacheToken = str | tuple[str, int, int]
_StockCoreCacheEntry = tuple[
    FilmStock,
    SpectralTables,
    CalibratedCrystalParams,
    dict[ReadoutMode, LightboxTables],
]
_STOCK_CORE_CACHE: dict[tuple[_CacheToken, _CacheToken], _StockCoreCacheEntry] = {}
_PIPELINE_CACHE: dict[tuple[_CacheToken, _CacheToken, ReadoutMode], E6Pipeline] = {}


def _file_cache_token(path: Path) -> tuple[str, int, int]:
    """Return a `(resolved_path, mtime_ns, size)` cache token for an existing local file."""
    resolved = path.resolve()
    stat = resolved.stat()
    return (str(resolved), stat.st_mtime_ns, stat.st_size)


def _stock_cache_token(stock_name_or_path: str | Path) -> _CacheToken:
    """Return a file-stat cache token for local or built-in stock YAML paths."""
    candidate = Path(stock_name_or_path).expanduser()
    if candidate.is_file():
        return _file_cache_token(candidate)
    builtin = default_stocks_dir() / f"{stock_name_or_path}.yaml"
    if builtin.is_file():
        return _file_cache_token(builtin)
    return str(stock_name_or_path)


def _upsampler_cache_token(upsampler: str | Path) -> _CacheToken:
    """Return a file-stat cache token for local TOML upsamplers without triggering downloads."""
    candidate = Path(upsampler).expanduser()
    if candidate.is_file():
        return _file_cache_token(candidate)
    if candidate.is_dir():
        tomls = sorted(candidate.glob("*.toml"))
        if len(tomls) == 1:
            return _file_cache_token(tomls[0])
    return str(upsampler)


@dataclass(frozen=True)
class DevelopConfig:
    """User-configurable physical development and rendering settings for an `E6Pipeline` run.

    When `readout_mode` is `None`, `develop()` inherits the pipeline's bound readout mode
    (which defaults to `'scanner'`).
    """

    film_format: str = "35mm"
    samples_per_pixel: int = 12
    seed: int = 20261215
    render_microscope: bool = False
    microscope_center_xy: tuple[float, float] = (0.5, 0.5)
    microscope_size_px: int = 512
    microscope_pitch_um: float = 0.14
    color_space: OutputColorSpace = "srgb"
    push_stops: float = 0.0
    agitation: AgitationMode = "rotary"
    readout_mode: ReadoutMode | None = None


@dataclass(frozen=True)
class DevelopStageTimings:
    """Wall-clock breakdown (seconds) across Stages 1-5 of `E6Pipeline.develop()`."""

    stage1_spectral_s: float
    stage2_optics_s: float
    stage3_chemistry_s: float
    stage4_crystals_s: float
    stage5_readout_s: float
    microscope_s: float = 0.0


@dataclass(frozen=True)
class DevelopResult:
    """Outputs and diagnostic timing/physical metrics from developing one frame."""

    stock: FilmStock
    srgb_encoded: np.ndarray
    linear_display_rgb: np.ndarray
    cmy_optical_density: np.ndarray
    microscope_srgb: np.ndarray | None
    pixel_pitch_um: float
    estimated_crystals_frame: int
    elapsed_seconds: float
    color_space: OutputColorSpace = "srgb"
    readout_mode: ReadoutMode = DEFAULT_READOUT_MODE
    stage_timings: DevelopStageTimings | None = None


def _sample_patch_nearest_bilinear(
    field: np.ndarray | mx.array,
    center_x_norm: float,
    center_y_norm: float,
    output_size_px: int,
    span_px: float,
) -> np.ndarray:
    """Sample a continuous sub-region of an exposure or chemistry field for microscope zoom."""
    height, width = field.shape[:2]
    center_x = np.clip(center_x_norm, 0.0, 1.0) * (width - 1)
    center_y = np.clip(center_y_norm, 0.0, 1.0) * (height - 1)

    xs = np.clip(
        np.linspace(center_x - 0.5 * span_px, center_x + 0.5 * span_px, output_size_px),
        0.0,
        width - 1.001,
    )
    ys = np.clip(
        np.linspace(center_y - 0.5 * span_px, center_y + 0.5 * span_px, output_size_px),
        0.0,
        height - 1.001,
    )

    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)

    x_base, x_stop = int(x0.min()), int(x1.max()) + 1
    y_base, y_stop = int(y0.min()), int(y1.max()) + 1
    patch = np.asarray(field[y_base:y_stop, x_base:x_stop], dtype=np.float32)
    local_x0, local_x1 = x0 - x_base, x1 - x_base
    local_y0, local_y1 = y0 - y_base, y1 - y_base

    weight_x = (xs - x0).astype(np.float32)
    weight_y = (ys - y0).astype(np.float32)
    if patch.ndim == 3:
        weight_x = weight_x[None, :, None]
        weight_y = weight_y[:, None, None]
    else:
        weight_x = weight_x[None, :]
        weight_y = weight_y[:, None]

    top = (1.0 - weight_x) * patch[local_y0][:, local_x0] + weight_x * patch[local_y0][:, local_x1]
    bot = (1.0 - weight_x) * patch[local_y1][:, local_x0] + weight_x * patch[local_y1][:, local_x1]
    return ((1.0 - weight_y) * top + weight_y * bot).astype(np.float32)


class E6Pipeline:
    """Reusable 5-stage physical E-6 reversal emulsion pipeline bound to a prepared film stock.

    Executes stages in strict physical order:
    1. Spectral sensitization (`sensitize`): wide-gamut Rec.2020 2D chromaticity spectral LUT.
    2. Intra-emulsion optics (`apply_optics`): Mie turbidity MTF and film-base halation.
    3. First-Developer chemistry (`solve_chemistry`): 2D reaction-diffusion & iodide inhibition.
    4. Crystals & dye clouds (`develop_crystals`): cellular Poisson AgBrI + CMY reversal dyes.
    5. Lightbox readout (`view_on_lightbox`): Beer-Lambert D55 LUT + hue-preserving gamut map.

    Input frames are projected directly onto the target physical film gate (`FILM_FORMATS_MM`)
    by computing `pixel_pitch_um` without resampling sensor pixels across formats.
    """

    def __init__(
        self,
        stock: FilmStock,
        spectral_tables: SpectralTables,
        lightbox_tables: LightboxTables,
        calibrated_crystals: CalibratedCrystalParams,
        *,
        readout_tables: dict[ReadoutMode, LightboxTables] | None = None,
    ) -> None:
        """Bind pre-integrated spectral/readout tables and calibrated crystals for one stock."""
        self.stock = stock
        self.spectral_tables = spectral_tables
        self.lightbox_tables = lightbox_tables
        self.calibrated_crystals = calibrated_crystals
        self._readout_tables: dict[ReadoutMode, LightboxTables] = (
            readout_tables if readout_tables is not None else {}
        )
        self._readout_tables.setdefault(lightbox_tables.readout_mode, lightbox_tables)

    def get_lightbox_tables(self, readout_mode: ReadoutMode | None = None) -> LightboxTables:
        """Return cached Stage 5 readout tables for `readout_mode`, building lazily if needed."""
        if readout_mode is None:
            return self.lightbox_tables
        mode = validate_readout_mode(readout_mode)
        if mode not in self._readout_tables:
            lut_size = int(self.lightbox_tables.cmy_density_lut.shape[0])
            self._readout_tables[mode] = build_lightbox_tables(
                self.stock, lut_size=lut_size, readout_mode=mode
            )
        return self._readout_tables[mode]

    @classmethod
    def from_stock(
        cls,
        stock_name_or_path: str | Path,
        *,
        upsampler: str | Path = DEFAULT_SPECTRAL_UPSAMPLER,
        readout_mode: ReadoutMode = DEFAULT_READOUT_MODE,
    ) -> E6Pipeline:
        """Load, pre-integrate, and calibrate a film stock into a cached `E6Pipeline`."""
        mode = validate_readout_mode(readout_mode)
        core_key = (_stock_cache_token(stock_name_or_path), _upsampler_cache_token(upsampler))
        pipe_key = (*core_key, mode)
        if pipe_key not in _PIPELINE_CACHE:
            if core_key not in _STOCK_CORE_CACHE:
                stock = load_stock(stock_name_or_path)
                spectral_tables = build_spectral_tables(stock, upsampler=upsampler)
                calibrated_crystals = calibrate_stock_crystals(stock)
                _STOCK_CORE_CACHE[core_key] = (stock, spectral_tables, calibrated_crystals, {})
            stock, spectral_tables, calibrated_crystals, readout_tables = _STOCK_CORE_CACHE[
                core_key
            ]
            if mode not in readout_tables:
                readout_tables[mode] = build_lightbox_tables(stock, lut_size=64, readout_mode=mode)
            _PIPELINE_CACHE[pipe_key] = cls(
                stock=stock,
                spectral_tables=spectral_tables,
                lightbox_tables=readout_tables[mode],
                calibrated_crystals=calibrated_crystals,
                readout_tables=readout_tables,
            )
        return _PIPELINE_CACHE[pipe_key]

    @staticmethod
    def pixel_pitch_for_frame(height: int, width: int, film_format: str) -> float:
        """Map an image grid directly onto a physical film gate (um/px) without resampling."""
        if film_format not in FILM_FORMATS_MM:
            valid = ", ".join(FILM_FORMATS_MM)
            raise ValueError(f"Unknown film_format '{film_format}'. Choose from: {valid}")
        film_long_mm, _ = FILM_FORMATS_MM[film_format]
        long_edge_px = max(height, width)
        return (film_long_mm * 1000.0) / float(long_edge_px)

    def sensitize(
        self,
        linear_rgb: np.ndarray | mx.array,
        *,
        input_color_space: InputColorSpace = "srgb",
    ) -> mx.array:
        """Stage 1: Upsample linear RGB to 3-layer actinic exposure via 2D chromaticity LUT."""
        return apply_actinic_spectral_lut(
            linear_rgb,
            self.spectral_tables,
            input_color_space=input_color_space,
        )

    def apply_optics(self, actinic_exposure: mx.array, *, pixel_pitch_um: float) -> mx.array:
        """Stage 2: Convolve actinic exposure with Mie turbidity MTF and film-base halation."""
        return apply_emulsion_optics(
            actinic_exposure,
            self.stock.optics,
            pixel_pitch_um=pixel_pitch_um,
        )

    def solve_chemistry(
        self,
        actinic_opt: mx.array,
        *,
        pixel_pitch_um: float,
        push_stops: float = 0.0,
        agitation: AgitationMode = "rotary",
    ) -> tuple[mx.array, mx.array]:
        """Stage 3: Solve 2D E-6 First-Developer exhaustion and iodide inter-image inhibition."""
        return solve_e6_first_developer_chemistry(
            actinic_opt,
            stock=self.stock,
            base_sensitivities_rgb=self.calibrated_crystals.base_sensitivities_rgb,
            pixel_pitch_um=pixel_pitch_um,
            push_stops=push_stops,
            agitation=agitation,
        )

    def develop_crystals(
        self,
        actinic_opt: mx.array,
        dev_activity: mx.array,
        iodide_inhibition: mx.array,
        *,
        pixel_pitch_um: float,
        samples_per_pixel: int = 12,
        seed: int = 20261215,
        origin_x_um: float = 0.0,
        origin_y_um: float = 0.0,
    ) -> mx.array:
        """Stage 4: Simulate cellular Poisson AgBrI crystals and reversal CMY dye clouds."""
        return simulate_crystals_and_dye_clouds(
            actinic_exposure=actinic_opt,
            dev_activity=dev_activity,
            iodide_inhibition=iodide_inhibition,
            stock=self.stock,
            calibrated=self.calibrated_crystals,
            origin_x_um=origin_x_um,
            origin_y_um=origin_y_um,
            pixel_pitch_um=pixel_pitch_um,
            samples_per_pixel=samples_per_pixel,
            seed=seed,
        )

    def view_on_lightbox(
        self,
        cmy_density: mx.array,
        *,
        color_space: OutputColorSpace = "srgb",
        readout_mode: ReadoutMode | None = None,
    ) -> mx.array:
        """Stage 5: Apply Beer-Lambert scanner/lightbox LUT and CIE Lab gamut compression."""
        tables = self.get_lightbox_tables(readout_mode)
        unclipped_rgb = apply_cmy_spectral_lut(cmy_density, tables)
        return gamut_map_linear_rgb(unclipped_rgb, color_space=color_space)

    def render_microscope_patch(
        self,
        actinic_opt: np.ndarray | mx.array,
        dev_activity: np.ndarray | mx.array,
        iodide_inhibition: np.ndarray | mx.array,
        image_pixel_pitch_um: float,
        center_xy: tuple[float, float] = (0.5, 0.5),
        size_px: int = 512,
        microscope_pitch_um: float = 0.14,
        seed: int = 20261215,
        color_space: OutputColorSpace = "srgb",
        readout_mode: ReadoutMode | None = None,
    ) -> np.ndarray:
        """Render a sub-micron optical Grain Microscope crop resolving individual CMY dye clouds."""
        height, width, _ = actinic_opt.shape
        patch_width_um = size_px * microscope_pitch_um
        span_image_px = patch_width_um / max(image_pixel_pitch_um, 1e-3)

        exp_sub = mx.array(
            _sample_patch_nearest_bilinear(
                actinic_opt, center_xy[0], center_xy[1], size_px, span_image_px
            )
        )
        dev_sub = mx.array(
            _sample_patch_nearest_bilinear(
                dev_activity, center_xy[0], center_xy[1], size_px, span_image_px
            )
        )
        inh_sub = mx.array(
            _sample_patch_nearest_bilinear(
                iodide_inhibition, center_xy[0], center_xy[1], size_px, span_image_px
            )
        )

        origin_x_um = max(0.0, center_xy[0] * width * image_pixel_pitch_um - 0.5 * patch_width_um)
        origin_y_um = max(0.0, center_xy[1] * height * image_pixel_pitch_um - 0.5 * patch_width_um)

        cmy_micro = self.develop_crystals(
            actinic_opt=exp_sub,
            dev_activity=dev_sub,
            iodide_inhibition=inh_sub,
            pixel_pitch_um=microscope_pitch_um,
            samples_per_pixel=4,
            seed=seed,
            origin_x_um=origin_x_um,
            origin_y_um=origin_y_um,
        )
        lin_rgb = self.view_on_lightbox(
            cmy_micro, color_space=color_space, readout_mode=readout_mode
        )
        lin_rgb_np = np.array(lin_rgb, dtype=np.float32, copy=True)
        del exp_sub, dev_sub, inh_sub, cmy_micro, lin_rgb
        mx.clear_cache()
        return linear_to_srgb(lin_rgb_np)

    def develop(
        self,
        linear_rgb: np.ndarray,
        config: DevelopConfig,
        *,
        input_color_space: InputColorSpace = "srgb",
    ) -> DevelopResult:
        """Run all 5 physical E-6 emulsion stages on a linear scene RGB image."""
        start_time = time.perf_counter()
        output_space = validate_output_color_space(config.color_space)
        push_stops = validate_push_stops(config.push_stops)
        agitation = validate_agitation_mode(config.agitation)
        resolved_readout = (
            validate_readout_mode(config.readout_mode)
            if config.readout_mode is not None
            else self.lightbox_tables.readout_mode
        )

        height, width, _ = linear_rgb.shape
        # Frame gate geometry: project sensor grid directly onto the chosen film gate (no resize)
        pixel_pitch_um = self.pixel_pitch_for_frame(height, width, config.film_format)

        # Stage 1: Spectral sensitization (wide-gamut Rec.2020 2D chromaticity spectral LUT)
        t_s1 = time.perf_counter()
        actinic_0 = self.sensitize(linear_rgb, input_color_space=input_color_space)
        stage1_s = time.perf_counter() - t_s1

        # Stage 2: Intra-emulsion Mie turbidity MTF & film-base halation via tiled 2D GPU FFT
        t_s2 = time.perf_counter()
        actinic_opt = self.apply_optics(actinic_0, pixel_pitch_um=pixel_pitch_um)
        del actinic_0
        mx.clear_cache()
        stage2_s = time.perf_counter() - t_s2

        # Stage 3: E-6 First-Developer 2D reaction-diffusion & cross-layer iodide inhibition
        t_s3 = time.perf_counter()
        dev_activity, iodide_inhibition = self.solve_chemistry(
            actinic_opt,
            pixel_pitch_um=pixel_pitch_um,
            push_stops=push_stops,
            agitation=agitation,
        )
        mx.eval(dev_activity, iodide_inhibition)
        mx.clear_cache()
        stage3_s = time.perf_counter() - t_s3

        micro_np = None
        microscope_s = 0.0
        if config.render_microscope:
            t_micro = time.perf_counter()
            micro_np = self.render_microscope_patch(
                actinic_opt=actinic_opt,
                dev_activity=dev_activity,
                iodide_inhibition=iodide_inhibition,
                image_pixel_pitch_um=pixel_pitch_um,
                center_xy=config.microscope_center_xy,
                size_px=config.microscope_size_px,
                microscope_pitch_um=config.microscope_pitch_um,
                seed=config.seed,
                color_space=output_space,
                readout_mode=resolved_readout,
            )
            microscope_s = time.perf_counter() - t_micro

        # Stage 4: Procedural cellular Poisson AgBrI crystals + E-6 Gaussian CMY dye clouds
        t_s4 = time.perf_counter()
        cmy_density = self.develop_crystals(
            actinic_opt=actinic_opt,
            dev_activity=dev_activity,
            iodide_inhibition=iodide_inhibition,
            pixel_pitch_um=pixel_pitch_um,
            samples_per_pixel=config.samples_per_pixel,
            seed=config.seed,
        )
        del actinic_opt, dev_activity, iodide_inhibition
        mx.clear_cache()
        stage4_s = time.perf_counter() - t_s4

        # Stage 5: Unclipped 36-band Beer-Lambert readout + smooth hue-preserving gamut map
        t_s5 = time.perf_counter()
        lin_display = self.view_on_lightbox(
            cmy_density, color_space=output_space, readout_mode=resolved_readout
        )
        lin_np = np.array(lin_display, dtype=np.float32, copy=True)
        del lin_display
        cmy_np = np.array(cmy_density, dtype=np.float32, copy=True)
        del cmy_density
        mx.clear_cache()
        srgb_np = linear_to_srgb(lin_np)
        stage5_s = time.perf_counter() - t_s5

        frame_area_um2 = (width * pixel_pitch_um) * (height * pixel_pitch_um)
        crystals_per_cell = sum(layer.crystals_per_cell for layer in self.stock.crystals.layers_rgb)
        crystals_frame = int(
            round(frame_area_um2 / (self.stock.crystals.cell_size_um**2) * crystals_per_cell)
        )

        return DevelopResult(
            stock=self.stock,
            srgb_encoded=srgb_np,
            linear_display_rgb=lin_np,
            cmy_optical_density=cmy_np,
            microscope_srgb=micro_np,
            pixel_pitch_um=pixel_pitch_um,
            estimated_crystals_frame=crystals_frame,
            elapsed_seconds=time.perf_counter() - start_time,
            color_space=output_space,
            readout_mode=resolved_readout,
            stage_timings=DevelopStageTimings(
                stage1_spectral_s=stage1_s,
                stage2_optics_s=stage2_s,
                stage3_chemistry_s=stage3_s,
                stage4_crystals_s=stage4_s,
                stage5_readout_s=stage5_s,
                microscope_s=microscope_s,
            ),
        )
