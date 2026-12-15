"""RAW photo and linear 16-bit image ingestion for Fujifilm X-S20 (.RAF) and standard formats."""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rawpy
import tifffile
from PIL import Image

RAW_EXTENSIONS = {".raf", ".dng", ".cr2", ".cr3", ".arw", ".nef", ".rw2", ".orf", ".pef"}
IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}

# Standard digital camera RAW highlight headroom gain: camera TTL meters place an 18% middle-gray
# card ~2.9-3.1 stops below sensor clipping (~0.115-0.125 of full well), so multiplying normalized
# [0, 1] linear RAW by ~1.50 maps metered 18% gray to 0.18 scene reflectance while preserving ~2.5+
# stops of diffuse/specular highlight headroom for E-6 shoulder roll-off.
DEFAULT_RAW_HEADROOM_GAIN = 1.50


@dataclass(frozen=True)
class LoadedScene:
    """Linear scene-referred D65 sRGB radiance image (`0.18` = 18% middle gray)."""

    linear_srgb: np.ndarray
    source_path: Path
    is_camera_raw: bool
    applied_gain: float


def is_supported_input(path: Path) -> bool:
    """Return True if `path` has a supported RAW or image file extension."""
    return path.suffix.lower() in (RAW_EXTENSIONS | IMAGE_EXTENSIONS)


def _srgb_to_linear(encoded: np.ndarray) -> np.ndarray:
    """Invert the IEC 61966-2-1 sRGB transfer function to linear scene light."""
    clipped = np.clip(encoded, 0.0, 1.0)
    return np.where(
        clipped <= 0.04045,
        clipped / 12.92,
        np.power((clipped + 0.055) / 1.055, 2.4),
    ).astype(np.float32)


def _decode_raw_with_rawpy(path: Path, use_camera_wb: bool) -> np.ndarray:
    """Decode Bayer or Fujifilm 6x6 X-Trans RAW linearly in D65 sRGB via LibRaw."""
    with rawpy.imread(str(path)) as raw:
        # Leave demosaic_algorithm=None so LibRaw automatically uses 3-pass Markesteijn
        # for Fujifilm X-Trans CMOS 4 (.RAF) and high-quality AHD/DCB for Bayer sensors.
        rgb16 = raw.postprocess(
            gamma=(1, 1),
            no_auto_bright=True,
            output_bps=16,
            output_color=rawpy.ColorSpace.sRGB,
            use_camera_wb=use_camera_wb,
            use_auto_wb=not use_camera_wb,
            half_size=False,
        )
    return (rgb16.astype(np.float32) / 65535.0) * DEFAULT_RAW_HEADROOM_GAIN


def _decode_raw_with_macos_sips(path: Path) -> np.ndarray:
    """Fallback decoder using macOS CoreImage (`sips`) for lossy-compressed Fujifilm .RAF files."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_tiff = Path(tmp_dir) / "decoded.tiff"
        subprocess.run(
            ["sips", "-s", "format", "tiff", str(path), "--out", str(out_tiff)],
            check=True,
            capture_output=True,
            text=True,
        )
        arr = tifffile.imread(out_tiff)
    norm = arr.astype(np.float32) / (65535.0 if arr.dtype == np.uint16 else 255.0)
    if norm.ndim == 3 and norm.shape[2] > 3:
        norm = norm[:, :, :3]
    return _srgb_to_linear(norm)


def _compute_auto_exposure_gain(linear_srgb: np.ndarray, target_midgray: float = 0.16) -> float:
    """Compute a center-weighted log-average exposure gain placing scene key at `target_midgray`."""
    lum = (
        0.2126 * linear_srgb[:, :, 0]
        + 0.7152 * linear_srgb[:, :, 1]
        + 0.0722 * linear_srgb[:, :, 2]
    )
    h, w = lum.shape
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    weights = np.exp(-0.75 * (xx * xx + yy * yy))

    valid = (lum > 1e-4) & (lum < np.percentile(lum, 98.5) + 1e-3)
    if not np.any(valid):
        return 1.0
    log_mean = float(np.sum(weights[valid] * np.log(lum[valid])) / np.sum(weights[valid]))
    geometric_mean = float(np.exp(log_mean))
    return float(np.clip(target_midgray / max(geometric_mean, 1e-4), 0.15, 12.0))


def load_linear_scene(
    path: str | Path,
    ev_compensation: float = 0.0,
    use_camera_wb: bool = True,
    auto_exposure: bool = False,
    max_dimension: int | None = None,
) -> LoadedScene:
    """Load a camera RAW (.RAF/.DNG/etc.) or linear TIFF/image into linear D65 sRGB float32.

    Float32/float64 TIFF files (such as our synthetic HDR test target) are read directly as
    linear scene radiance (`0.18` = 18% gray, values `>1.0` preserved for specular highlights).
    Standard 8-bit PNG/JPEG files are linearized via the inverse sRGB transfer function.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Input image not found: {file_path}")

    suffix = file_path.suffix.lower()
    is_raw = suffix in RAW_EXTENSIONS

    if is_raw:
        try:
            linear = _decode_raw_with_rawpy(file_path, use_camera_wb=use_camera_wb)
        except Exception:
            linear = _decode_raw_with_macos_sips(file_path)
    elif suffix in {".tif", ".tiff"}:
        arr = tifffile.imread(file_path)
        if arr.dtype in (np.float32, np.float64):
            linear = arr.astype(np.float32)
        elif arr.dtype == np.uint16:
            linear = arr.astype(np.float32) / 65535.0
        else:
            linear = _srgb_to_linear(arr.astype(np.float32) / 255.0)
        if linear.ndim == 3 and linear.shape[2] > 3:
            linear = linear[:, :, :3]
    else:
        with Image.open(file_path) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        linear = _srgb_to_linear(rgb)

    if max_dimension is not None and max(linear.shape[:2]) > max_dimension:
        h, w = linear.shape[:2]
        scale = max_dimension / float(max(h, w))
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        pil_channels = [
            Image.fromarray(linear[:, :, ch], mode="F").resize(
                (new_w, new_h), Image.Resampling.BILINEAR
            )
            for ch in range(3)
        ]
        linear = np.stack([np.asarray(ch, dtype=np.float32) for ch in pil_channels], axis=-1)

    gain = float(2.0**ev_compensation)
    if auto_exposure:
        gain *= _compute_auto_exposure_gain(linear)

    scaled = np.maximum(linear * gain, 0.0).astype(np.float32)
    return LoadedScene(
        linear_srgb=scaled,
        source_path=file_path,
        is_camera_raw=is_raw,
        applied_gain=gain,
    )
