"""RAW photo and linear 16-bit image ingestion for Fujifilm X-S20 (.RAF) and standard formats."""

from __future__ import annotations

import math
import subprocess
import tempfile
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import rawpy
import tifffile
from PIL import Image

from src.utils.colorimetry import REC2020_TO_XYZ_D65, linear_srgb_to_rec2020, srgb_to_linear
from src.utils.exif_fuji import FujiMetadata, parse_fuji_raf_metadata, parse_tiff_ev100

WhiteBalanceMode = Literal["as-shot", "daylight", "auto"]
VALID_WB_MODES: tuple[WhiteBalanceMode, ...] = ("as-shot", "daylight", "auto")

RAW_EXTENSIONS = {".raf", ".dng", ".cr2", ".cr3", ".arw", ".nef", ".rw2", ".orf", ".pef"}
IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}

# Standard digital camera RAW highlight headroom gain: camera TTL meters place an 18% middle-gray
# card ~2.9-3.1 stops below sensor clipping (~0.115-0.125 of full well), so multiplying normalized
# [0, 1] linear RAW by ~1.50 maps metered 18% gray to 0.18 scene reflectance while preserving ~2.5+
# stops of diffuse/specular highlight headroom for E-6 shoulder roll-off.
DEFAULT_RAW_HEADROOM_GAIN = 1.50


@dataclass(frozen=True)
class LoadedScene:
    """Linear scene-referred D65 Rec.2020 radiance image (`0.18` = 18% middle gray)."""

    linear_rec2020: np.ndarray
    source_path: Path
    is_camera_raw: bool
    applied_gain: float
    wb_mode: WhiteBalanceMode = "as-shot"
    fuji_metadata: FujiMetadata | None = None
    fuji_dr_ev_applied: float = 0.0
    sensor_clip_ceiling: float | None = None
    scene_ev100: float | None = None
    scene_clip_ev100: float | None = None


def is_supported_input(path: Path) -> bool:
    """Return True if `path` has a supported RAW or image file extension."""
    return path.suffix.lower() in (RAW_EXTENSIONS | IMAGE_EXTENSIONS)


def validate_wb_mode(wb_mode: WhiteBalanceMode | str) -> WhiteBalanceMode:
    """Validate a white-balance mode string against `VALID_WB_MODES`."""
    if wb_mode not in VALID_WB_MODES:
        valid = ", ".join(VALID_WB_MODES)
        raise ValueError(f"Unknown wb_mode '{wb_mode}'. Choose from: {valid}")
    return wb_mode  # type: ignore[return-value]


def _normalize_daylight_wb(daylight_wb: Sequence[float]) -> list[float]:
    """Normalize LibRaw 4-channel daylight multipliers `[R, G1, B, G2]` to unit green gain."""
    if len(daylight_wb) < 3:
        return [1.0, 1.0, 1.0, 1.0]
    r_mul, g1_mul, b_mul = float(daylight_wb[0]), float(daylight_wb[1]), float(daylight_wb[2])
    if r_mul <= 0.0 or b_mul <= 0.0:
        return [1.0, 1.0, 1.0, 1.0]
    g_ref = g1_mul if g1_mul > 0.0 else 1.0
    g2_raw = float(daylight_wb[3]) if len(daylight_wb) >= 4 else 0.0
    g2_norm = (g2_raw / g_ref) if g2_raw > 0.0 else 1.0
    return [r_mul / g_ref, 1.0, b_mul / g_ref, g2_norm]


def _is_srgb_uint16_tiff(page: tifffile.TiffPage) -> bool:
    """Return True if a uint16 TIFF page carries a non-linear sRGB or Display-P3 tag."""
    icc_tag = page.tags.get("InterColorProfile")
    if icc_tag is not None and isinstance(icc_tag.value, (bytes, bytearray)):
        icc_lower = bytes(icc_tag.value).lower()
        if b"linear" in icc_lower:
            return False
        return any(tok in icc_lower for tok in (b"srgb", b"iec61966", b"display p3"))
    exif_tag = page.tags.get("ExifTag")
    if exif_tag is not None and isinstance(exif_tag.value, dict):
        return exif_tag.value.get("ColorSpace") == 1
    return False


def _decode_raw_with_rawpy(
    path: Path,
    wb_mode: WhiteBalanceMode = "as-shot",
    *,
    max_dimension: int | None = None,
) -> np.ndarray:
    """Decode Bayer or Fujifilm 6x6 X-Trans RAW linearly in wide-gamut D65 Rec.2020 via LibRaw.

    Uses `rawpy.ColorSpace.Rec2020`, which performs LibRaw's internal float `camera -> CIE XYZ
    (D65) -> Rec.2020` projection before 16-bit quantization. When `max_dimension` is at most half
    the sensor long edge, switches to fast preview decoding (`LINEAR` for 6x6 X-Trans, `half_size`
    for Bayer) to avoid paying full 3-pass Markesteijn decode cost before downsampling.
    """
    with rawpy.imread(str(path)) as raw:
        use_cam = wb_mode == "as-shot"
        use_auto = wb_mode == "auto"
        user_wb = (
            _normalize_daylight_wb(raw.daylight_whitebalance) if wb_mode == "daylight" else None
        )

        use_half_size = False
        demosaic_algo = None
        if max_dimension is not None:
            sensor_long = max(int(raw.sizes.width), int(raw.sizes.height))
            is_xtrans = raw.raw_pattern.shape == (6, 6)
            if max_dimension <= (sensor_long // 2):
                use_half_size = not is_xtrans
                demosaic_algo = rawpy.DemosaicAlgorithm.LINEAR if is_xtrans else None

        rgb16 = raw.postprocess(
            gamma=(1, 1),
            no_auto_bright=True,
            output_bps=16,
            output_color=rawpy.ColorSpace.Rec2020,
            use_camera_wb=use_cam,
            use_auto_wb=use_auto,
            user_wb=user_wb,
            half_size=use_half_size,
            demosaic_algorithm=demosaic_algo,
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
    return linear_srgb_to_rec2020(srgb_to_linear(norm))


def _compute_auto_exposure_gain(linear_rec2020: np.ndarray, target_midgray: float = 0.16) -> float:
    """Compute a center-weighted log-average exposure gain placing scene key at `target_midgray`."""
    w_r, w_g, w_b = (float(v) for v in REC2020_TO_XYZ_D65[1])
    lum = (
        w_r * linear_rec2020[:, :, 0]
        + w_g * linear_rec2020[:, :, 1]
        + w_b * linear_rec2020[:, :, 2]
    )
    height, width = lum.shape
    yy = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    weights = np.exp(-0.75 * (xx * xx + yy * yy))

    valid = (lum > 1e-4) & (lum < np.percentile(lum, 98.5) + 1e-3)
    if not np.any(valid):
        return 1.0
    log_mean = float(np.sum(weights[valid] * np.log(lum[valid])) / np.sum(weights[valid]))
    geometric_mean = float(np.exp(log_mean))
    return float(np.clip(target_midgray / max(geometric_mean, 1e-4), 0.15, 12.0))


def load_linear_scene(
    path: str | Path,
    *,
    ev_compensation: float = 0.0,
    wb_mode: WhiteBalanceMode | str = "as-shot",
    auto_exposure: bool = False,
    max_dimension: int | None = None,
    honor_fuji_dr: bool = True,
) -> LoadedScene:
    """Load a camera RAW (.RAF/.DNG/etc.) or linear TIFF/image into linear D65 Rec.2020 float32.

    Camera RAWs decode directly into wide-gamut linear D65 Rec.2020 via LibRaw without sRGB
    pre-clipping; standard sRGB TIFF/PNG/JPEG inputs are linearized and converted via the exact
    D65 `sRGB -> Rec.2020` matrix.

    When `honor_fuji_dr=True` (default), inspects Fujifilm `.RAF` MakerNote/container tags and
    automatically restores `+1.0 EV` (`DR200`) or `+2.0 EV` (`DR400`) sensor underexposure so
    highlight-protected `.RAF` files match metered exposure while keeping all extra highlight
    headroom intact for silver-halide shoulder roll-off.

    White-balance modes (`wb_mode`):
    - `"as-shot"` (default): applies camera white-balance multipliers recorded at capture.
    - `"daylight"`: locks RAW sensor balance to fixed ~5500K daylight multipliers, preserving
      golden-hour warmth, tungsten amber casts, and cool open-shade blues like real daylight E-6
      slide film without an 80A/81B optical filter.
    - `"auto"`: applies LibRaw grey-world automatic white balance.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Input image not found: {file_path}")

    effective_wb = validate_wb_mode(wb_mode)
    suffix = file_path.suffix.lower()
    is_raw = suffix in RAW_EXTENSIONS
    fuji_meta: FujiMetadata | None = None
    fuji_dr_ev = 0.0
    libraw_decoded = False

    if is_raw:
        fuji_meta = parse_fuji_raf_metadata(file_path)
        try:
            linear = _decode_raw_with_rawpy(
                file_path, wb_mode=effective_wb, max_dimension=max_dimension
            )
            libraw_decoded = True
            if honor_fuji_dr and fuji_meta.is_fujifilm:
                fuji_dr_ev = fuji_meta.dr_ev_compensation
        except (rawpy.LibRawError, rawpy.NotSupportedError) as exc:
            warnings.warn(
                f"rawpy failed to decode '{file_path.name}' ({exc}); falling back to macOS "
                f"'sips', which bypasses --wb={effective_wb!r}, DEFAULT_RAW_HEADROOM_GAIN, "
                "Fujifilm DR EV recovery, and wide-gamut linear RAW decoding.",
                RuntimeWarning,
                stacklevel=2,
            )
            linear = _decode_raw_with_macos_sips(file_path)
    elif suffix in {".tif", ".tiff"}:
        with tifffile.TiffFile(file_path) as tif:
            arr = tif.asarray()
            is_srgb_u16 = arr.dtype == np.uint16 and _is_srgb_uint16_tiff(tif.pages[0])
        if arr.dtype in (np.float32, np.float64):
            linear_srgb = arr.astype(np.float32)
        elif arr.dtype == np.uint16:
            norm = arr.astype(np.float32) / 65535.0
            linear_srgb = srgb_to_linear(norm) if is_srgb_u16 else norm
        else:
            linear_srgb = srgb_to_linear(arr.astype(np.float32) / 255.0)
        if linear_srgb.ndim == 3 and linear_srgb.shape[2] > 3:
            linear_srgb = linear_srgb[:, :, :3]
        linear = linear_srgb_to_rec2020(linear_srgb)
    else:
        with Image.open(file_path) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        linear = linear_srgb_to_rec2020(srgb_to_linear(rgb))

    if max_dimension is not None and max(linear.shape[:2]) > max_dimension:
        height, width = linear.shape[:2]
        scale = max_dimension / float(max(height, width))
        new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
        pil_channels = [
            Image.fromarray(linear[:, :, ch], mode="F").resize(
                (new_width, new_height), Image.Resampling.BILINEAR
            )
            for ch in range(3)
        ]
        linear = np.stack([np.asarray(ch, dtype=np.float32) for ch in pil_channels], axis=-1)

    dr_scale = float(2.0**fuji_dr_ev)
    gain = float(2.0**ev_compensation) * dr_scale
    if auto_exposure:
        gain *= _compute_auto_exposure_gain(linear * dr_scale)

    scaled = np.maximum(linear * gain, 0.0).astype(np.float32)
    clip_ceiling = (DEFAULT_RAW_HEADROOM_GAIN * gain) if libraw_decoded else None
    scene_ev100: float | None = None
    if libraw_decoded:
        if fuji_meta is not None and fuji_meta.ev100 is not None:
            scene_ev100 = fuji_meta.ev100
        else:
            scene_ev100 = parse_tiff_ev100(file_path)
    # Physical scene luminance (in EV100 stops) where the camera sensor saturated at capture time.
    # Independent of post-capture `--ev` compensation; includes Fujifilm DR200/DR400 headroom.
    scene_clip_ev100 = (
        float(scene_ev100 + math.log2((DEFAULT_RAW_HEADROOM_GAIN * dr_scale) / 0.18))
        if (libraw_decoded and scene_ev100 is not None)
        else None
    )
    return LoadedScene(
        linear_rec2020=scaled,
        source_path=file_path,
        is_camera_raw=is_raw,
        applied_gain=gain,
        wb_mode=effective_wb,
        fuji_metadata=fuji_meta,
        fuji_dr_ev_applied=fuji_dr_ev,
        sensor_clip_ceiling=clip_ceiling,
        scene_ev100=scene_ev100,
        scene_clip_ev100=scene_clip_ev100,
    )
