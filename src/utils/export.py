"""Display sRGB encoding and 16-bit TIFF, JPEG, and Grain Microscope PNG file export."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import tifffile
from PIL import Image

if TYPE_CHECKING:
    from src.pipeline import DevelopResult


def linear_to_srgb(linear_rgb: np.ndarray) -> np.ndarray:
    """Encode linear D65 sRGB light into IEC 61966-2-1 display sRGB [0, 1]."""
    out = np.clip(linear_rgb, 0.0, 1.0).astype(np.float32, copy=True)
    hi = out > np.float32(0.0031308)
    out[~hi] *= np.float32(12.92)
    out[hi] = np.float32(1.055) * np.power(out[hi], np.float32(1.0 / 2.4)) - np.float32(0.055)
    return out


def save_developed_outputs(
    result: DevelopResult,
    output_dir: Path,
    stem: str,
    save_tiff16: bool = True,
    save_jpeg: bool = True,
) -> list[Path]:
    """Write 16-bit sRGB TIFF, high-quality sRGB JPEG, and optional Grain Microscope PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    base = f"{stem}_{result.stock.key}"

    if save_tiff16:
        tiff_path = output_dir / f"{base}.tif"
        uint16_rgb = np.round(np.clip(result.srgb_encoded, 0.0, 1.0) * 65535.0).astype(np.uint16)
        tifffile.imwrite(tiff_path, uint16_rgb, photometric="rgb", compression="deflate")
        written.append(tiff_path)

    if save_jpeg:
        jpg_path = output_dir / f"{base}.jpg"
        uint8_rgb = np.round(np.clip(result.srgb_encoded, 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(uint8_rgb, mode="RGB").save(jpg_path, quality=96, subsampling=0)
        written.append(jpg_path)

    if result.microscope_srgb is not None:
        micro_path = output_dir / f"{base}_microscope.png"
        micro_u8 = np.round(np.clip(result.microscope_srgb, 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(micro_u8, mode="RGB").save(micro_path)
        written.append(micro_path)

    return written
