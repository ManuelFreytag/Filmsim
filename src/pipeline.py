"""Modular 5-stage multi-process (E-6 & C-41) silver-halide emulsion simulation pipeline."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from src.physics.chemistry import (
    AgitationMode,
    solve_developer_chemistry,
    validate_agitation_mode,
    validate_push_stops,
)
from src.physics.crystals import (
    DEFAULT_GRAIN_ENGINE,
    CalibratedCrystalParams,
    GrainEngine,
    calibrate_stock_crystals,
    simulate_crystals_and_dye_clouds,
    validate_grain_engine,
)
from src.physics.optics import apply_emulsion_optics
from src.physics.readout import (
    DEFAULT_READOUT_MODE,
    ReadoutMode,
    ReadoutTables,
    build_readout_tables,
    evaluate_readout,
    validate_readout_mode,
)
from src.physics.spectral import (
    InputColorSpace,
    SpectralTables,
    apply_actinic_spectral_lut,
    build_spectral_tables,
)
from src.physics.spectral_luts import DEFAULT_SPECTRAL_UPSAMPLER
from src.utils.colorimetry import OutputColorSpace, validate_output_color_space
from src.utils.export import linear_to_srgb
from src.utils.raw_loader import WhiteBalanceMode, validate_wb_mode
from src.utils.stocks import FILM_FORMATS_MM, FilmStock, default_stocks_dir, load_stock

MIN_SCAN_EV = -4.0
MAX_SCAN_EV = 4.0

_CacheToken = str | tuple[str, int, int]
_PIPELINE_CACHE: dict[tuple[_CacheToken, _CacheToken], dict[ReadoutMode, FilmPipeline]] = {}


def validate_scan_ev(scan_ev: float) -> float:
    """Validate C-41 virtual scanner density offset `--scan-ev` within [-4.0, +4.0] stops."""
    value = float(scan_ev)
    if not math.isfinite(value) or value < MIN_SCAN_EV or value > MAX_SCAN_EV:
        raise ValueError(
            f"scan_ev must lie in [{MIN_SCAN_EV:+.1f}, {MAX_SCAN_EV:+.1f}], got {value}"
        )
    return value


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
    """User-configurable physical development and rendering settings for a `FilmPipeline` run.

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
    scan_ev: float = 0.0
    wb_mode: WhiteBalanceMode = "as-shot"
    grain_engine: GrainEngine = DEFAULT_GRAIN_ENGINE
    retain_intermediates: bool = True
    sensor_clip_ceiling: float | None = None
    scene_clip_ev100: float | None = None
    specular_halation_boost: float | None = None


@dataclass(frozen=True)
class DevelopStageTimings:
    """Wall-clock breakdown (seconds) across Stages 1-5 of `FilmPipeline.develop()`."""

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
    linear_display_rgb: np.ndarray | None
    cmy_optical_density: np.ndarray | None
    microscope_srgb: np.ndarray | None
    pixel_pitch_um: float
    estimated_crystals_frame: int
    elapsed_seconds: float
    color_space: OutputColorSpace = "srgb"
    readout_mode: ReadoutMode = DEFAULT_READOUT_MODE
    stage_timings: DevelopStageTimings | None = None


def _sample_patch_nearest_bilinear(
    field: np.ndarray | mx.array,
    *,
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


class FilmPipeline:
    """Reusable 5-stage physical emulsion pipeline (E-6 & C-41) bound to a prepared film stock.

    Executes stages in strict physical order:
    1. Spectral sensitization (`sensitize`): wide-gamut Rec.2020 2D chromaticity spectral LUT.
    2. Intra-emulsion optics (`apply_optics`): Mie turbidity MTF and film-base halation.
    3. Developer chemistry (`solve_chemistry`): 2D reaction-diffusion & iodide/DIR inhibition.
    4. Crystals & dye clouds (`develop_crystals`): cellular Poisson AgBrI + CMY dye clouds.
    5. Film readout (`readout`): Beer-Lambert scanner/lightbox LUT + gamut compression.

    Input frames are projected directly onto the target physical film gate (`FILM_FORMATS_MM`)
    by computing `pixel_pitch_um` without resampling sensor pixels across formats.
    """

    def __init__(
        self,
        stock: FilmStock,
        spectral_tables: SpectralTables,
        readout_tables_default: ReadoutTables,
        calibrated_crystals: CalibratedCrystalParams,
        *,
        readout_tables: dict[ReadoutMode, ReadoutTables] | None = None,
    ) -> None:
        """Bind pre-integrated spectral/readout tables and calibrated crystals for one stock."""
        self.stock = stock
        self.spectral_tables = spectral_tables
        self.readout_tables = readout_tables_default
        self.calibrated_crystals = calibrated_crystals
        self._readout_tables: dict[ReadoutMode, ReadoutTables] = (
            readout_tables if readout_tables is not None else {}
        )
        self._readout_tables.setdefault(readout_tables_default.readout_mode, readout_tables_default)

    def get_readout_tables(self, readout_mode: ReadoutMode | None = None) -> ReadoutTables:
        """Return cached Stage 5 readout tables for `readout_mode`, building lazily if needed."""
        if readout_mode is None:
            return self.readout_tables
        mode = validate_readout_mode(readout_mode)
        if mode not in self._readout_tables:
            lut_size = int(self.readout_tables.cmy_density_lut.shape[0])
            self._readout_tables[mode] = build_readout_tables(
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
    ) -> FilmPipeline:
        """Load, pre-integrate, and calibrate a film stock into a cached `FilmPipeline`."""
        mode = validate_readout_mode(readout_mode)
        core_key = (_stock_cache_token(stock_name_or_path), _upsampler_cache_token(upsampler))
        by_mode = _PIPELINE_CACHE.setdefault(core_key, {})
        if mode not in by_mode:
            if by_mode:
                peer = next(iter(by_mode.values()))
                stock = peer.stock
                spectral_tables = peer.spectral_tables
                calibrated_crystals = peer.calibrated_crystals
                readout_tables = peer._readout_tables
            else:
                stock = load_stock(stock_name_or_path)
                spectral_tables = build_spectral_tables(stock, upsampler=upsampler)
                calibrated_crystals = calibrate_stock_crystals(stock)
                readout_tables = {}
            if mode not in readout_tables:
                readout_tables[mode] = build_readout_tables(stock, readout_mode=mode)
            by_mode[mode] = cls(
                stock=stock,
                spectral_tables=spectral_tables,
                readout_tables_default=readout_tables[mode],
                calibrated_crystals=calibrated_crystals,
                readout_tables=readout_tables,
            )
        return by_mode[mode]

    @staticmethod
    def pixel_pitch_for_frame(*, height: int, width: int, film_format: str) -> float:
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
        apply_daylight_mismatch: bool = False,
    ) -> mx.array:
        """Stage 1: Upsample linear RGB to 3- or 4-layer actinic exposure via 2D `tc` LUT."""
        return apply_actinic_spectral_lut(
            linear_rgb,
            self.spectral_tables,
            input_color_space=input_color_space,
            apply_daylight_mismatch=apply_daylight_mismatch,
        )

    def apply_optics(
        self,
        actinic_exposure: mx.array,
        *,
        pixel_pitch_um: float,
        sensor_clip_ceiling: float | None = None,
        scene_clip_ev100: float | None = None,
        specular_halation_boost: float | None = None,
    ) -> mx.array:
        """Stage 2: Convolve actinic exposure with Mie turbidity MTF and film-base halation."""
        return apply_emulsion_optics(
            actinic_exposure,
            self.stock.optics,
            pixel_pitch_um=pixel_pitch_um,
            sensor_clip_ceiling=sensor_clip_ceiling,
            scene_clip_ev100=scene_clip_ev100,
            specular_halation_boost=specular_halation_boost,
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
        return solve_developer_chemistry(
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
        grain_engine: GrainEngine = DEFAULT_GRAIN_ENGINE,
    ) -> mx.array:
        """Stage 4: Simulate cellular Poisson AgBrI crystals and CMY dye clouds (3 dye layers)."""
        actinic_rgb = actinic_opt[:, :, :3] if actinic_opt.shape[-1] > 3 else actinic_opt
        return simulate_crystals_and_dye_clouds(
            actinic_exposure=actinic_rgb,
            dev_activity=dev_activity,
            iodide_inhibition=iodide_inhibition,
            stock=self.stock,
            calibrated=self.calibrated_crystals,
            origin_x_um=origin_x_um,
            origin_y_um=origin_y_um,
            pixel_pitch_um=pixel_pitch_um,
            samples_per_pixel=samples_per_pixel,
            seed=seed,
            grain_engine=grain_engine,
        )

    def readout(
        self,
        cmy_density: mx.array,
        *,
        color_space: OutputColorSpace = "srgb",
        readout_mode: ReadoutMode | None = None,
        scan_ev: float = 0.0,
        encode_srgb: bool = False,
    ) -> mx.array:
        """Stage 5: Apply fused Beer-Lambert scanner/lightbox LUT, gamut map, and optional TRC."""
        tables = self.get_readout_tables(readout_mode)
        return evaluate_readout(
            cmy_density,
            tables,
            color_space=color_space,
            scan_ev=scan_ev,
            encode_srgb=encode_srgb,
        )

    def render_microscope_patch(
        self,
        *,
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
        scan_ev: float = 0.0,
    ) -> np.ndarray:
        """Render a sub-micron optical Grain Microscope crop resolving individual CMY dye clouds."""
        actinic_rgb = actinic_opt[:, :, :3] if actinic_opt.shape[-1] > 3 else actinic_opt
        height, width, _ = actinic_rgb.shape
        patch_width_um = size_px * microscope_pitch_um
        span_image_px = patch_width_um / max(image_pixel_pitch_um, 1e-3)

        exp_sub = mx.array(
            _sample_patch_nearest_bilinear(
                actinic_rgb,
                center_x_norm=center_xy[0],
                center_y_norm=center_xy[1],
                output_size_px=size_px,
                span_px=span_image_px,
            )
        )
        dev_sub = mx.array(
            _sample_patch_nearest_bilinear(
                dev_activity,
                center_x_norm=center_xy[0],
                center_y_norm=center_xy[1],
                output_size_px=size_px,
                span_px=span_image_px,
            )
        )
        inh_sub = mx.array(
            _sample_patch_nearest_bilinear(
                iodide_inhibition,
                center_x_norm=center_xy[0],
                center_y_norm=center_xy[1],
                output_size_px=size_px,
                span_px=span_image_px,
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
            grain_engine="exact",
        )
        srgb_micro = self.readout(
            cmy_micro,
            color_space=color_space,
            readout_mode=readout_mode,
            scan_ev=scan_ev,
            encode_srgb=True,
        )
        srgb_micro_np = np.array(srgb_micro, dtype=np.float32, copy=True)
        del exp_sub, dev_sub, inh_sub, cmy_micro, srgb_micro
        return srgb_micro_np

    def develop(
        self,
        linear_rgb: np.ndarray,
        config: DevelopConfig,
        *,
        input_color_space: InputColorSpace = "srgb",
    ) -> DevelopResult:
        """Run all 5 physical emulsion stages (E-6 or C-41) on a linear scene RGB image."""
        start_time = time.perf_counter()
        output_space = validate_output_color_space(config.color_space)
        push_stops = validate_push_stops(config.push_stops)
        agitation = validate_agitation_mode(config.agitation)
        scan_ev = validate_scan_ev(config.scan_ev)
        wb_mode = validate_wb_mode(config.wb_mode)
        grain_engine = validate_grain_engine(config.grain_engine)
        resolved_readout = (
            validate_readout_mode(config.readout_mode)
            if config.readout_mode is not None
            else self.readout_tables.readout_mode
        )

        height, width, _ = linear_rgb.shape
        # Frame gate geometry: project sensor grid directly onto the chosen film gate (no resize)
        pixel_pitch_um = self.pixel_pitch_for_frame(
            height=height, width=width, film_format=config.film_format
        )

        # Stage 1: Spectral sensitization (wide-gamut Rec.2020 2D chromaticity spectral LUT)
        stage1_start = time.perf_counter()
        actinic_0 = self.sensitize(
            linear_rgb,
            input_color_space=input_color_space,
            apply_daylight_mismatch=(wb_mode == "daylight"),
        )
        stage1_s = time.perf_counter() - stage1_start

        # Stage 2: Intra-emulsion Mie turbidity MTF & film-base halation via tiled 2D GPU FFT
        stage2_start = time.perf_counter()
        actinic_opt = self.apply_optics(
            actinic_0,
            pixel_pitch_um=pixel_pitch_um,
            sensor_clip_ceiling=config.sensor_clip_ceiling,
            scene_clip_ev100=config.scene_clip_ev100,
            specular_halation_boost=config.specular_halation_boost,
        )
        del actinic_0
        stage2_s = time.perf_counter() - stage2_start

        # Stage 3: 2D developer reaction-diffusion & cross-layer iodide/DIR inhibition
        stage3_start = time.perf_counter()
        dev_activity, iodide_inhibition = self.solve_chemistry(
            actinic_opt,
            pixel_pitch_um=pixel_pitch_um,
            push_stops=push_stops,
            agitation=agitation,
        )
        mx.eval(dev_activity, iodide_inhibition)
        stage3_s = time.perf_counter() - stage3_start

        micro_np = None
        microscope_s = 0.0
        if config.render_microscope:
            microscope_start = time.perf_counter()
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
                scan_ev=scan_ev,
            )
            microscope_s = time.perf_counter() - microscope_start

        # Stage 4: Procedural cellular Poisson AgBrI crystals + CMY dye clouds (or O(1) Campbell)
        stage4_start = time.perf_counter()
        cmy_density = self.develop_crystals(
            actinic_opt=actinic_opt,
            dev_activity=dev_activity,
            iodide_inhibition=iodide_inhibition,
            pixel_pitch_um=pixel_pitch_um,
            samples_per_pixel=config.samples_per_pixel,
            seed=config.seed,
            grain_engine=grain_engine,
        )
        del actinic_opt, dev_activity, iodide_inhibition
        stage4_s = time.perf_counter() - stage4_start

        # Stage 5: Fused 36-band Beer-Lambert readout + smooth hue-preserving gamut map (+ GPU sRGB)
        stage5_start = time.perf_counter()
        if config.retain_intermediates:
            lin_display = self.readout(
                cmy_density,
                color_space=output_space,
                readout_mode=resolved_readout,
                scan_ev=scan_ev,
                encode_srgb=False,
            )
            lin_np: np.ndarray | None = np.array(lin_display, dtype=np.float32, copy=True)
            assert lin_np is not None
            srgb_np = linear_to_srgb(lin_np)
            cmy_np: np.ndarray | None = np.array(cmy_density, dtype=np.float32, copy=True)
            del lin_display, cmy_density
        else:
            srgb_mx = self.readout(
                cmy_density,
                color_space=output_space,
                readout_mode=resolved_readout,
                scan_ev=scan_ev,
                encode_srgb=True,
            )
            srgb_np = np.array(srgb_mx, dtype=np.float32, copy=True)
            lin_np = None
            cmy_np = None
            del srgb_mx, cmy_density
        mx.clear_cache()
        stage5_s = time.perf_counter() - stage5_start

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
