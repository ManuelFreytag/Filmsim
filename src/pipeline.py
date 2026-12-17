"""End-to-end 6-stage E-6 silver-halide emulsion simulation orchestration."""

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
from src.physics.optics import apply_emulsion_optics
from src.physics.spectral import (
    InputColorSpace,
    OutputColorSpace,
    SpectralTables,
    apply_actinic_spectral_lut,
    apply_cmy_spectral_lut,
    build_spectral_tables,
    gamut_map_linear_rgb,
    validate_output_color_space,
)
from src.utils.export import linear_to_srgb, save_developed_outputs
from src.utils.raw_loader import WhiteBalanceMode, load_linear_scene
from src.utils.stocks import FILM_FORMATS_MM, FilmStock, load_stock

_STOCK_RUNTIME_CACHE: dict[str, tuple[FilmStock, SpectralTables, CalibratedCrystalParams]] = {}


@dataclass(frozen=True)
class DevelopConfig:
    """User-configurable physical exposure and rendering settings for a development run."""

    stock_name: str = "provia_100f"
    film_format: str = "35mm"
    ev_compensation: float = 0.0
    auto_exposure: bool = False
    wb_mode: WhiteBalanceMode = "as-shot"
    honor_fuji_dr: bool = True
    samples_per_pixel: int = 12
    max_dimension: int | None = None
    seed: int = 20261215
    render_microscope: bool = False
    microscope_center_xy: tuple[float, float] = (0.5, 0.5)
    microscope_size_px: int = 512
    microscope_pitch_um: float = 0.14
    color_space: OutputColorSpace = "srgb"
    push_stops: float = 0.0
    agitation: AgitationMode = "rotary"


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


def get_prepared_stock(
    stock_name_or_path: str | Path,
) -> tuple[FilmStock, SpectralTables, CalibratedCrystalParams]:
    """Load, spectrally pre-integrate, and sensitometrically calibrate a film stock (cached)."""
    key = str(stock_name_or_path)
    if key not in _STOCK_RUNTIME_CACHE:
        stock = load_stock(stock_name_or_path)
        tables = build_spectral_tables(stock, lut_size=64)
        calibrated = calibrate_stock_crystals(stock)
        _STOCK_RUNTIME_CACHE[key] = (stock, tables, calibrated)
    return _STOCK_RUNTIME_CACHE[key]


def _sample_patch_nearest_bilinear(
    field: np.ndarray | mx.array,
    cx_norm: float,
    cy_norm: float,
    out_sz: int,
    span_px: float,
) -> np.ndarray:
    """Sample a continuous sub-region of an exposure or chemistry field for microscope zoom."""
    h, w = field.shape[:2]
    cx = np.clip(cx_norm, 0.0, 1.0) * (w - 1)
    cy = np.clip(cy_norm, 0.0, 1.0) * (h - 1)

    xs = np.clip(np.linspace(cx - 0.5 * span_px, cx + 0.5 * span_px, out_sz), 0.0, w - 1.001)
    ys = np.clip(np.linspace(cy - 0.5 * span_px, cy + 0.5 * span_px, out_sz), 0.0, h - 1.001)

    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    x_base, x_stop = int(x0.min()), int(x1.max()) + 1
    y_base, y_stop = int(y0.min()), int(y1.max()) + 1
    patch = np.asarray(field[y_base:y_stop, x_base:x_stop], dtype=np.float32)
    lx0, lx1 = x0 - x_base, x1 - x_base
    ly0, ly1 = y0 - y_base, y1 - y_base

    wx = (xs - x0).astype(np.float32)
    wy = (ys - y0).astype(np.float32)
    if patch.ndim == 3:
        wx = wx[None, :, None]
        wy = wy[:, None, None]
    else:
        wx = wx[None, :]
        wy = wy[:, None]

    top = (1.0 - wx) * patch[ly0][:, lx0] + wx * patch[ly0][:, lx1]
    bot = (1.0 - wx) * patch[ly1][:, lx0] + wx * patch[ly1][:, lx1]
    return ((1.0 - wy) * top + wy * bot).astype(np.float32)


def render_grain_microscope_patch(
    actinic_opt_np: np.ndarray | mx.array,
    dev_np: np.ndarray | mx.array,
    inh_np: np.ndarray | mx.array,
    stock: FilmStock,
    tables: SpectralTables,
    calibrated: CalibratedCrystalParams,
    image_pixel_pitch_um: float,
    center_xy: tuple[float, float] = (0.5, 0.5),
    size_px: int = 512,
    microscope_pitch_um: float = 0.14,
    seed: int = 20261215,
    color_space: OutputColorSpace = "srgb",
) -> np.ndarray:
    """Render a sub-micron optical Grain Microscope crop resolving individual CMY dye clouds."""
    h, w, _ = actinic_opt_np.shape
    patch_width_um = size_px * microscope_pitch_um
    span_image_px = patch_width_um / max(image_pixel_pitch_um, 1e-3)

    exp_sub = mx.array(
        _sample_patch_nearest_bilinear(
            actinic_opt_np, center_xy[0], center_xy[1], size_px, span_image_px
        )
    )
    dev_sub = mx.array(
        _sample_patch_nearest_bilinear(dev_np, center_xy[0], center_xy[1], size_px, span_image_px)
    )
    inh_sub = mx.array(
        _sample_patch_nearest_bilinear(inh_np, center_xy[0], center_xy[1], size_px, span_image_px)
    )

    origin_x_um = max(0.0, center_xy[0] * w * image_pixel_pitch_um - 0.5 * patch_width_um)
    origin_y_um = max(0.0, center_xy[1] * h * image_pixel_pitch_um - 0.5 * patch_width_um)

    cmy_micro = simulate_crystals_and_dye_clouds(
        actinic_exposure=exp_sub,
        dev_activity=dev_sub,
        iodide_inhibition=inh_sub,
        stock=stock,
        calibrated=calibrated,
        origin_x_um=origin_x_um,
        origin_y_um=origin_y_um,
        pixel_pitch_um=microscope_pitch_um,
        samples_per_pixel=4,
        seed=seed,
    )
    unclipped_rgb = apply_cmy_spectral_lut(cmy_micro, tables)
    lin_rgb = gamut_map_linear_rgb(unclipped_rgb, color_space=color_space)
    lin_rgb_np = np.array(lin_rgb, dtype=np.float32, copy=True)
    del exp_sub, dev_sub, inh_sub, cmy_micro, unclipped_rgb, lin_rgb
    mx.clear_cache()
    return linear_to_srgb(lin_rgb_np)


def develop_linear_rgb(
    linear_rgb: np.ndarray,
    config: DevelopConfig,
    *,
    input_color_space: InputColorSpace = "srgb",
) -> DevelopResult:
    """Run the 6-stage physical E-6 silver-halide emulsion pipeline on a linear scene RGB image.

    Accepts linear D65 `srgb` (default for direct array callers) or wide-gamut `rec2020` (used by
    `develop_file` and camera RAW ingest), upsampling through the 64^3 Rec.2020 Jakob-Hanika LUT
    and applying smooth hue-preserving CIE Lab gamut compression into `config.color_space`.
    """
    t0 = time.perf_counter()
    output_space = validate_output_color_space(config.color_space)
    push_stops = validate_push_stops(config.push_stops)
    agitation = validate_agitation_mode(config.agitation)
    stock, tables, calibrated = get_prepared_stock(config.stock_name)

    if config.film_format not in FILM_FORMATS_MM:
        valid = ", ".join(FILM_FORMATS_MM)
        raise ValueError(f"Unknown film_format '{config.film_format}'. Choose from: {valid}")

    h, w, _ = linear_rgb.shape
    film_long_mm, _ = FILM_FORMATS_MM[config.film_format]
    long_px = max(h, w)
    pixel_pitch_um = (film_long_mm * 1000.0) / float(long_px)

    # Stage 1: Spectral sensitization (wide-gamut Rec.2020 64^3 Jakob & Hanika 2019 36-band LUT)
    actinic_0 = apply_actinic_spectral_lut(linear_rgb, tables, input_color_space=input_color_space)

    # Stage 2: Intra-emulsion Mie turbidity MTF & film-base halation via tiled 2D GPU FFT
    actinic_opt = apply_emulsion_optics(actinic_0, stock.optics, pixel_pitch_um=pixel_pitch_um)
    mx.eval(actinic_opt)
    del actinic_0
    mx.clear_cache()

    # Stage 4: E-6 First-Developer 2D reaction-diffusion & cross-layer iodide inhibition
    dev_act, iodide_inh = solve_e6_first_developer_chemistry(
        actinic_opt,
        stock=stock,
        base_sensitivities_rgb=calibrated.base_sensitivities_rgb,
        pixel_pitch_um=pixel_pitch_um,
        push_stops=push_stops,
        agitation=agitation,
    )
    mx.eval(dev_act, iodide_inh)
    mx.clear_cache()

    micro_np = None
    if config.render_microscope:
        micro_np = render_grain_microscope_patch(
            actinic_opt_np=actinic_opt,
            dev_np=dev_act,
            inh_np=iodide_inh,
            stock=stock,
            tables=tables,
            calibrated=calibrated,
            image_pixel_pitch_um=pixel_pitch_um,
            center_xy=config.microscope_center_xy,
            size_px=config.microscope_size_px,
            microscope_pitch_um=config.microscope_pitch_um,
            seed=config.seed,
            color_space=output_space,
        )

    # Stage 3 & 5: Procedural cellular Poisson AgBrI crystals + E-6 Gaussian CMY dye clouds
    cmy_density = simulate_crystals_and_dye_clouds(
        actinic_exposure=actinic_opt,
        dev_activity=dev_act,
        iodide_inhibition=iodide_inh,
        stock=stock,
        calibrated=calibrated,
        origin_x_um=0.0,
        origin_y_um=0.0,
        pixel_pitch_um=pixel_pitch_um,
        samples_per_pixel=config.samples_per_pixel,
        seed=config.seed,
    )
    del actinic_opt, dev_act, iodide_inh
    mx.clear_cache()

    # Stage 6: Unclipped 36-band Beer-Lambert D55 lightbox + smooth hue-preserving gamut mapping
    unclipped_srgb = apply_cmy_spectral_lut(cmy_density, tables)
    lin_display = gamut_map_linear_rgb(unclipped_srgb, color_space=output_space)
    del unclipped_srgb
    lin_np = np.array(lin_display, dtype=np.float32, copy=True)
    del lin_display
    cmy_np = np.array(cmy_density, dtype=np.float32, copy=True)
    del cmy_density
    mx.clear_cache()
    srgb_np = linear_to_srgb(lin_np)

    frame_area_um2 = (w * pixel_pitch_um) * (h * pixel_pitch_um)
    crystals_per_cell = sum(layer.crystals_per_cell for layer in stock.crystals.layers_rgb)
    crystals_frame = int(
        round(frame_area_um2 / (stock.crystals.cell_size_um**2) * crystals_per_cell)
    )

    return DevelopResult(
        stock=stock,
        srgb_encoded=srgb_np,
        linear_display_rgb=lin_np,
        cmy_optical_density=cmy_np,
        microscope_srgb=micro_np,
        pixel_pitch_um=pixel_pitch_um,
        estimated_crystals_frame=crystals_frame,
        elapsed_seconds=time.perf_counter() - t0,
        color_space=output_space,
    )


def develop_file(
    input_path: str | Path,
    output_dir: str | Path,
    config: DevelopConfig,
    save_tiff16: bool = True,
    save_jpeg: bool = True,
) -> tuple[DevelopResult, list[Path]]:
    """Load a camera RAW (.RAF) or image, develop through E-6 crystal physics, and save outputs."""
    scene = load_linear_scene(
        input_path,
        ev_compensation=config.ev_compensation,
        wb_mode=config.wb_mode,
        auto_exposure=config.auto_exposure,
        max_dimension=config.max_dimension,
        honor_fuji_dr=config.honor_fuji_dr,
    )
    result = develop_linear_rgb(scene.linear_rec2020, config=config, input_color_space="rec2020")
    saved = save_developed_outputs(
        result,
        output_dir=Path(output_dir),
        stem=scene.source_path.stem,
        save_tiff16=save_tiff16,
        save_jpeg=save_jpeg,
    )
    return result, saved
