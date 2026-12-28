"""Synthetic 14-stop linear sensitometric, ColorChecker, MTF, and specular halation test target."""

from __future__ import annotations

import gc
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from src.physics.readout import (
    DEFAULT_READOUT_MODE,
    ReadoutMode,
    validate_readout_mode,
)
from src.physics.spectral_luts import DEFAULT_SPECTRAL_UPSAMPLER
from src.pipeline import DevelopConfig, FilmPipeline
from src.utils.export import (
    DEFAULT_EXPORT_FORMAT,
    ExportFormat,
    get_icc_profile_bytes,
    save_developed_outputs,
)
from src.utils.raw_loader import load_linear_scene

# 24 classic Macbeth ColorChecker patches approximated in linear D65 sRGB reflectance
COLORCHECKER_24_LINEAR_SRGB = np.array(
    [
        # Row 1: Dark Skin, Light Skin, Blue Sky, Foliage, Blue Flower, Bluish Green
        [0.172, 0.082, 0.056],
        [0.545, 0.296, 0.215],
        [0.105, 0.198, 0.352],
        [0.092, 0.158, 0.052],
        [0.235, 0.215, 0.445],
        [0.125, 0.465, 0.405],
        # Row 2: Orange, Purplish Blue, Moderate Red, Purple, Yellow Green, Orange Yellow
        [0.640, 0.195, 0.025],
        [0.068, 0.105, 0.395],
        [0.495, 0.075, 0.115],
        [0.110, 0.045, 0.155],
        [0.340, 0.495, 0.048],
        [0.745, 0.355, 0.025],
        # Row 3: Blue, Green, Red, Yellow, Magenta, Cyan
        [0.025, 0.055, 0.310],
        [0.060, 0.295, 0.065],
        [0.415, 0.032, 0.035],
        [0.815, 0.595, 0.020],
        [0.455, 0.065, 0.290],
        [0.015, 0.235, 0.395],
        # Row 4: White 90%, Neutral 8, Neutral 6.5, Neutral 5 (18%), Neutral 3.5, Black 3.1%
        [0.900, 0.900, 0.900],
        [0.591, 0.591, 0.591],
        [0.362, 0.362, 0.362],
        [0.180, 0.180, 0.180],
        [0.090, 0.090, 0.090],
        [0.031, 0.031, 0.031],
    ],
    dtype=np.float32,
)


def generate_synthetic_test_target(width: int = 1800, height: int = 1200) -> np.ndarray:
    """Build a linear float32 scene (`0.18` = middle gray, speculars up to `6.0`) for verification.

    Layout (top to bottom):
    1. Top 32%: Alpine sunset sky-to-foliage landscape gradient with high-energy sun/point lights
       (`E = 4.0-6.0`) on dark borders to test E-6 highlight roll-off, halation, and Mackie lines.
    2. Middle 44%: 24-patch ColorChecker chart surrounded by an 18% middle-gray border.
    3. Bottom 24%: 15-step discrete 1-EV exposure wedge (-6 EV to +8 EV around 18% gray) over a
       continuous logarithmic sensitometric ramp + high-contrast slanted MTF razor edge.
    """
    canvas = np.full((height, width, 3), 0.18, dtype=np.float32)

    # --- Band 1: Landscape gradients + high-intensity specular halation/acutance targets ---
    y_top_end = int(height * 0.32)
    yy = np.linspace(0.0, 1.0, y_top_end, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    # Left two-thirds: cobalt sky -> golden horizon -> deep emerald pine silhouette
    sky_w = int(width * 0.68)
    xx_sky = xx[:, :sky_w]
    sky_top = np.array([0.055, 0.165, 0.520], dtype=np.float32)
    horizon = np.array([0.850, 0.420, 0.110], dtype=np.float32)
    foliage = np.array([0.025, 0.125, 0.032], dtype=np.float32)

    t_vert = np.clip(yy * 1.45, 0.0, 1.0)[:, :, None]
    grad = (1.0 - t_vert) * sky_top + t_vert * horizon
    # Pine ridge mask across lower third of sky band
    ridge_line = 0.68 + 0.08 * np.sin(xx_sky * 14.0) + 0.04 * np.cos(xx_sky * 37.0)
    in_ridge = (yy > ridge_line)[:, :, None]
    grad = np.where(in_ridge, foliage * (0.6 + 0.4 * xx_sky[:, :, None]), grad)

    # Glowing solar disc (+4.5 EV specular core) near ridge to test shoulder roll-off
    sun_cx, sun_cy = int(sky_w * 0.72), int(y_top_end * 0.52)
    py_grid, px_grid = np.ogrid[:y_top_end, :sky_w]
    r2_sun = (px_grid - sun_cx) ** 2 + (py_grid - sun_cy) ** 2
    sun_core = 4.2 * np.exp(-r2_sun / (2.0 * (height * 0.018) ** 2))
    sun_aura = 0.75 * np.exp(-r2_sun / (2.0 * (height * 0.075) ** 2))
    grad = grad + (sun_core + sun_aura)[:, :, None] * np.array([1.0, 0.88, 0.68], dtype=np.float32)
    canvas[:y_top_end, :sky_w, :] = grad

    # Right third: Pitch-dark studio box (`E = 0.008`) with 5 razor-sharp specular point/slit
    # sources (`E = 5.5`) to reveal film-base halation and First-Developer Mackie-line borders!
    dark_box = np.full((y_top_end, width - sky_w, 3), 0.008, dtype=np.float32)
    bh, bw, _ = dark_box.shape
    by, bx = np.ogrid[:bh, :bw]
    for idx, (fx, rad, intensity) in enumerate(
        [(0.20, 3.0, 6.0), (0.42, 6.0, 5.0), (0.66, 11.0, 4.0)]
    ):
        cx_p, cy_p = int(bw * fx), int(bh * 0.42)
        dist2 = (bx - cx_p) ** 2 + (by - cy_p) ** 2
        color = np.array([1.0, 0.95, 0.90] if idx != 2 else [1.0, 0.55, 0.20], dtype=np.float32)
        dark_box[dist2 <= rad * rad] = intensity * color

    # High-contrast specular white bar against deep black for Mackie-line MTF edge inspection
    bar_y0, bar_y1 = int(bh * 0.72), int(bh * 0.88)
    bar_x0, bar_x1 = int(bw * 0.15), int(bw * 0.85)
    dark_box[bar_y0:bar_y1, bar_x0:bar_x1] = 1.15
    canvas[:y_top_end, sky_w:, :] = dark_box

    # --- Band 2: 24-Patch ColorChecker (4 rows x 6 cols) ---
    y_cc_start = y_top_end + int(height * 0.02)
    y_cc_end = int(height * 0.76)
    cc_h = y_cc_end - y_cc_start
    margin_x = int(width * 0.04)
    cc_w = width - 2 * margin_x

    rows, cols = 4, 6
    cell_h = cc_h // rows
    cell_w = cc_w // cols
    pad_y = max(3, int(cell_h * 0.08))
    pad_x = max(3, int(cell_w * 0.06))

    for r in range(rows):
        for c in range(cols):
            patch_rgb = COLORCHECKER_24_LINEAR_SRGB[r * cols + c]
            y0 = y_cc_start + r * cell_h + pad_y
            y1 = y_cc_start + (r + 1) * cell_h - pad_y
            x0 = margin_x + c * cell_w + pad_x
            x1 = margin_x + (c + 1) * cell_w - pad_x
            canvas[y0:y1, x0:x1, :] = patch_rgb

    # --- Band 3: 15-Stop Step Wedge (-6 EV .. +8 EV) + Continuous Ramp + Slanted Edge ---
    y_w_start = int(height * 0.78)
    y_w_mid = int(height * 0.88)
    y_w_end = height - int(height * 0.02)

    wedge_w = int(width * 0.82)
    x_w0 = margin_x
    n_steps = 15
    evs = np.linspace(-6.0, 8.0, n_steps, dtype=np.float32)
    step_w = wedge_w // n_steps
    for i, ev in enumerate(evs):
        sx0 = x_w0 + i * step_w
        sx1 = x_w0 + (i + 1) * step_w if i < n_steps - 1 else x_w0 + wedge_w
        val = 0.18 * float(2.0**ev)
        canvas[y_w_start:y_w_mid, sx0:sx1, :] = val

    # Continuous log exposure ramp from -6 EV to +8 EV around 0.18 middle gray
    ramp_evs = np.linspace(-6.0, 8.0, wedge_w, dtype=np.float32)
    ramp_vals = (0.18 * np.power(2.0, ramp_evs)).astype(np.float32)
    canvas[y_w_mid + 4 : y_w_end, x_w0 : x_w0 + wedge_w, :] = ramp_vals[None, :, None]

    # Slanted 5-degree razor MTF edge on bottom right (`0.03` vs `0.90`)
    sr_x0 = x_w0 + wedge_w + int(width * 0.02)
    sr_x1 = width - margin_x
    if sr_x1 > sr_x0 + 10:
        sh = y_w_end - y_w_start
        sw = sr_x1 - sr_x0
        sy_idx, sx_idx = np.meshgrid(
            np.arange(sh, dtype=np.float32),
            np.arange(sw, dtype=np.float32),
            indexing="ij",
        )
        edge_pos = 0.5 * sw + 0.0875 * (sy_idx - 0.5 * sh)
        slanted = np.where(sx_idx < edge_pos, 0.03, 0.90).astype(np.float32)
        canvas[y_w_start:y_w_end, sr_x0:sr_x1, :] = slanted[:, :, None]

    return canvas


def write_synthetic_target_tiff(path: str | Path, width: int = 1800, height: int = 1200) -> Path:
    """Generate and save the float32 HDR linear synthetic test target to `path`."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target = generate_synthetic_test_target(width=width, height=height)
    tifffile.imwrite(out_path, target, photometric="rgb")
    return out_path


_SYNTHETIC_CHECK_ZONES: tuple[tuple[str, tuple[float, float]], ...] = (
    ("white_90pct", (0.11, 0.70)),
    ("midgray_18pct", (0.56, 0.70)),
    ("shadow_3pct", (0.86, 0.70)),
)


@dataclass(frozen=True)
class SyntheticTargetZoneMeasurement:
    """Mean CMY optical density sampled at one sensitometric check zone on the target."""

    label: str
    xy: tuple[float, float]
    cmy_density: tuple[float, float, float]


@dataclass(frozen=True)
class SyntheticTargetStockResult:
    """Developed visual target outputs, timing, and zone density measurements for one stock."""

    stock_key: str
    stock_name: str
    elapsed_seconds: float
    estimated_crystals_frame: int
    zones: tuple[SyntheticTargetZoneMeasurement, ...]
    written_paths: tuple[Path, ...]


def run_synthetic_target_benchmark(
    stock_names: Sequence[str],
    output_dir: str | Path,
    *,
    target_path: str | Path | None = None,
    width: int = 1800,
    height: int = 1200,
    samples_per_pixel: int = 12,
    seed: int = 20261215,
    upsampler: str | Path = DEFAULT_SPECTRAL_UPSAMPLER,
    readout_mode: ReadoutMode = DEFAULT_READOUT_MODE,
    export_format: ExportFormat = DEFAULT_EXPORT_FORMAT,
) -> tuple[Path, list[SyntheticTargetStockResult]]:
    """Generate the 14-stop HDR synthetic test target, develop each stock, and save triptychs.

    Writes the linear float32 target TIFF to `target_path` (defaulting to
    `output_dir / "synthetic_test_target.tif"`), develops it at 35mm pitch for every requested
    stock, samples white/mid-gray/shadow CMY optical densities, and renders a 3-panel 0.12 um/px
    Grain Microscope triptych PNG alongside developed outputs (JPEG by default, or 16-bit TIFF
    via `export_format`).
    """
    resolved_readout = validate_readout_mode(readout_mode)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_target = (
        Path(target_path) if target_path is not None else out_dir / "synthetic_test_target.tif"
    )
    written_target = write_synthetic_target_tiff(resolved_target, width=width, height=height)
    scene = load_linear_scene(written_target)
    cfg = DevelopConfig(
        film_format="35mm",
        samples_per_pixel=samples_per_pixel,
        seed=seed,
        render_microscope=False,
        readout_mode=resolved_readout,
    )

    results: list[SyntheticTargetStockResult] = []
    for stock_key in stock_names:
        pipeline = FilmPipeline.from_stock(stock_key, upsampler=upsampler)
        result = pipeline.develop(scene.linear_rec2020, config=cfg, input_color_space="rec2020")
        written = save_developed_outputs(
            result,
            output_dir=out_dir,
            stem=scene.source_path.stem,
            export_format=export_format,
        )

        stock = pipeline.stock
        height, width, _ = result.cmy_optical_density.shape
        zone_measurements: list[SyntheticTargetZoneMeasurement] = []
        for label, (zx, zy) in _SYNTHETIC_CHECK_ZONES:
            px = int(zx * width)
            py = int(zy * height)
            local_d = np.mean(
                result.cmy_optical_density[
                    max(0, py - 8) : min(height, py + 8),
                    max(0, px - 8) : min(width, px + 8),
                ],
                axis=(0, 1),
            )
            zone_measurements.append(
                SyntheticTargetZoneMeasurement(
                    label=label,
                    xy=(zx, zy),
                    cmy_density=(float(local_d[0]), float(local_d[1]), float(local_d[2])),
                )
            )

        elapsed = result.elapsed_seconds
        crystals_frame = result.estimated_crystals_frame
        del result
        gc.collect()

        micro_panels = []
        for refl in (0.90, 0.18, 0.031):
            exp_patch = np.full((64, 64, 3), refl, dtype=np.float32)
            dev_patch = np.ones((64, 64), dtype=np.float32)
            inh_patch = np.zeros((64, 64, 3), dtype=np.float32)
            panel = pipeline.render_microscope_patch(
                actinic_opt=exp_patch,
                dev_activity=dev_patch,
                iodide_inhibition=inh_patch,
                image_pixel_pitch_um=5.0,
                center_xy=(0.5, 0.5),
                size_px=360,
                microscope_pitch_um=0.12,
                seed=seed,
                readout_mode=resolved_readout,
            )
            micro_panels.append(panel)

        divider = np.ones((360, 4, 3), dtype=np.float32) * 0.15
        triptych = np.concatenate(
            [micro_panels[0], divider, micro_panels[1], divider, micro_panels[2]], axis=1
        )
        triptych_path = out_dir / f"{written_target.stem}_{stock.key}_microscope_triptych.png"
        triptych_u8 = np.round(np.clip(triptych, 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(triptych_u8, mode="RGB").save(
            triptych_path, icc_profile=get_icc_profile_bytes(cfg.color_space)
        )

        results.append(
            SyntheticTargetStockResult(
                stock_key=stock.key,
                stock_name=stock.name,
                elapsed_seconds=elapsed,
                estimated_crystals_frame=crystals_frame,
                zones=tuple(zone_measurements),
                written_paths=tuple([*written, triptych_path]),
            )
        )

    return written_target, results
