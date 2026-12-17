"""Display sRGB/Display-P3 encoding, ICC profile generation, and 16-bit TIFF/JPEG/PNG export."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import tifffile
from PIL import Image

if TYPE_CHECKING:
    from src.pipeline import DevelopResult

_D65_WHITE_XYZ = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
_D50_PCS_XYZ = np.array([0.96420, 1.00000, 0.82490], dtype=np.float64)
_BRADFORD_M = np.array(
    [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ],
    dtype=np.float64,
)
_SRGB_TO_XYZ_D65 = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_DISPLAY_P3_TO_XYZ_D65 = np.array(
    [
        [0.48663265, 0.26566316, 0.19817419],
        [0.22900360, 0.69172673, 0.07926967],
        [0.00000000, 0.04511261, 1.04371739],
    ],
    dtype=np.float64,
)
_ICC_PROFILE_CACHE: dict[str, bytes] = {}


def _pack_s15fixed16(val: float) -> bytes:
    """Pack a floating-point number into ICC big-endian s15Fixed16Number bytes."""
    return struct.pack(">i", int(round(val * 65536.0)))


def _icc_xyz_tag(xyz: np.ndarray) -> bytes:
    """Encode a 3-element CIE XYZ triplet as an ICC `'XYZ '` tag."""
    return b"XYZ \x00\x00\x00\x00" + b"".join(_pack_s15fixed16(float(v)) for v in xyz)


def _icc_srgb_trc_tag(n_entries: int = 1024) -> bytes:
    """Encode the IEC 61966-2-1 sRGB / Display-P3 TRC curve as an ICC `'curv'` tag."""
    x = np.linspace(0.0, 1.0, n_entries, dtype=np.float64)
    lin = np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))
    u16 = np.round(np.clip(lin, 0.0, 1.0) * 65535.0).astype(">u2")
    return b"curv\x00\x00\x00\x00" + struct.pack(">I", n_entries) + u16.tobytes()


def _build_icc_v2_rgb_profile(description: str, rgb_to_xyz_d65: np.ndarray) -> bytes:
    """Build a self-contained ICC v2.4 RGB matrix+TRC profile with D65->D50 Bradford adaptation."""
    cat_d65_to_d50 = (
        np.linalg.inv(_BRADFORD_M)
        @ np.diag((_BRADFORD_M @ _D50_PCS_XYZ) / (_BRADFORD_M @ _D65_WHITE_XYZ))
        @ _BRADFORD_M
    )
    rgb_to_xyz_d50 = cat_d65_to_d50 @ rgb_to_xyz_d65

    desc_ascii = description.encode("ascii") + b"\x00"
    desc_tag = (
        b"desc\x00\x00\x00\x00"
        + struct.pack(">I", len(desc_ascii))
        + desc_ascii
        + b"\x00\x00\x00\x00"
        + struct.pack(">I", 0)
        + b"\x00" * 70
    )
    cprt_tag = b"text\x00\x00\x00\x00Public Domain\x00"
    chad_tag = b"sf32\x00\x00\x00\x00" + b"".join(
        _pack_s15fixed16(float(v)) for v in cat_d65_to_d50.ravel()
    )
    trc_tag = _icc_srgb_trc_tag(1024)

    tags: list[tuple[bytes, bytes]] = [
        (b"desc", desc_tag),
        (b"cprt", cprt_tag),
        (b"wtpt", _icc_xyz_tag(_D50_PCS_XYZ)),
        (b"bkpt", _icc_xyz_tag(np.zeros(3, dtype=np.float64))),
        (b"chad", chad_tag),
        (b"rXYZ", _icc_xyz_tag(rgb_to_xyz_d50[:, 0])),
        (b"gXYZ", _icc_xyz_tag(rgb_to_xyz_d50[:, 1])),
        (b"bXYZ", _icc_xyz_tag(rgb_to_xyz_d50[:, 2])),
        (b"rTRC", trc_tag),
        (b"gTRC", trc_tag),
        (b"bTRC", trc_tag),
    ]

    offset = 128 + 4 + 12 * len(tags)
    entries: list[bytes] = []
    payload = bytearray()
    trc_offset: int | None = None

    for sig, data in tags:
        if sig in (b"rTRC", b"gTRC", b"bTRC") and trc_offset is not None:
            entries.append(struct.pack(">4sII", sig, trc_offset, len(data)))
            continue
        if sig == b"rTRC":
            trc_offset = offset
        entries.append(struct.pack(">4sII", sig, offset, len(data)))
        payload.extend(data)
        pad = (-len(data)) % 4
        payload.extend(b"\x00" * pad)
        offset += len(data) + pad

    header = bytearray(128)
    struct.pack_into(">I", header, 0, offset)
    header[4:8] = b"none"
    struct.pack_into(">I", header, 8, 0x02400000)
    header[12:16] = b"mntr"
    header[16:20] = b"RGB "
    header[20:24] = b"XYZ "
    struct.pack_into(">6H", header, 24, 2026, 1, 1, 0, 0, 0)
    header[36:40] = b"acsp"
    header[40:44] = b"APPL"
    header[68:80] = b"".join(_pack_s15fixed16(float(v)) for v in _D50_PCS_XYZ)

    return bytes(header) + struct.pack(">I", len(tags)) + b"".join(entries) + bytes(payload)


def get_icc_profile_bytes(color_space: Literal["srgb", "p3"] = "srgb") -> bytes:
    """Return cached portable ICC v2.4 profile bytes for `'srgb'` or `'p3'` (Display P3)."""
    if color_space not in ("srgb", "p3"):
        raise ValueError(f"Unknown color_space '{color_space}'. Choose from: srgb, p3")
    if color_space not in _ICC_PROFILE_CACHE:
        if color_space == "p3":
            _ICC_PROFILE_CACHE[color_space] = _build_icc_v2_rgb_profile(
                "Display P3", _DISPLAY_P3_TO_XYZ_D65
            )
        else:
            _ICC_PROFILE_CACHE[color_space] = _build_icc_v2_rgb_profile(
                "sRGB IEC61966-2.1", _SRGB_TO_XYZ_D65
            )
    return _ICC_PROFILE_CACHE[color_space]


def linear_to_srgb(linear_rgb: np.ndarray) -> np.ndarray:
    """Encode linear D65 sRGB or Display-P3 light using the IEC 61966-2-1 transfer curve [0, 1]."""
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
    """Write color-managed 16-bit TIFF, JPEG, and optional Grain Microscope PNG with ICC tags."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    base = f"{stem}_{result.stock.key}"
    icc_bytes = get_icc_profile_bytes(result.color_space)

    if save_tiff16:
        tiff_path = output_dir / f"{base}.tif"
        uint16_rgb = np.round(np.clip(result.srgb_encoded, 0.0, 1.0) * 65535.0).astype(np.uint16)
        tifffile.imwrite(
            tiff_path,
            uint16_rgb,
            photometric="rgb",
            compression="deflate",
            iccprofile=icc_bytes,
        )
        written.append(tiff_path)

    if save_jpeg:
        jpg_path = output_dir / f"{base}.jpg"
        uint8_rgb = np.round(np.clip(result.srgb_encoded, 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(uint8_rgb, mode="RGB").save(
            jpg_path, quality=96, subsampling=0, icc_profile=icc_bytes
        )
        written.append(jpg_path)

    if result.microscope_srgb is not None:
        micro_path = output_dir / f"{base}_microscope.png"
        micro_u8 = np.round(np.clip(result.microscope_srgb, 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(micro_u8, mode="RGB").save(micro_path, icc_profile=icc_bytes)
        written.append(micro_path)

    return written
