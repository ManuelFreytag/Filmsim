"""Lightweight binary parser for Fujifilm .RAF headers and MakerNote DR/exposure tags.

Reads Fujifilm `DevelopmentDynamicRange` (`0x1403`), `AutoDynamicRange` (`0x140B`),
`DynamicRangeSetting` (`0x1402`), and RAF Meta Container `RawExposureBias` (`0x9650`) directly
from `.RAF` headers without external `exiftool` dependencies or reading the multi-megabyte raw
CFA payload.
"""

from __future__ import annotations

import io
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

RAF_MAGIC = b"FUJIFILMCCD-RAW "
FUJI_MAKERNOTE_MAGIC = b"FUJIFILM"

# Fujifilm X-Trans/GFX baseline raw midpoint shift in RAF tag 0x9650 at DR100 (~-0.72 EV).
# DR200 underexposes an additional -1.00 EV (-1.72 EV total); DR400 by -2.00 EV (-2.72 EV).
FUJI_DR100_BASELINE_BIAS_EV = -0.72

_MAX_JPEG_HEADER_SCAN_BYTES = 262_144
_MAX_META_CONTAINER_BYTES = 262_144

# TIFF / RAF Meta Container tag IDs
_TAG_EXIF_IFD = 0x8769
_TAG_EXPOSURE_TIME = 0x829A
_TAG_FNUMBER = 0x829D
_TAG_ISO_SPEED = 0x8827
_TAG_MAKERNOTE = 0x927C
_TAG_RAW_EXPOSURE_BIAS = 0x9650

# Fujifilm MakerNote tag IDs
_MN_DR_SETTING = 0x1402
_MN_DEV_DR = 0x1403
_MN_AUTO_DR = 0x140B

_EMPTY_DR_TAGS: tuple[int | None, int | None, int | None] = (None, None, None)
_EMPTY_EXIF_INFO: tuple[int | None, int | None, int | None, float | None] = (None, None, None, None)


@dataclass(frozen=True)
class FujiMetadata:
    """Parsed Fujifilm `.RAF` exposure, EV100, and dynamic-range metadata."""

    is_fujifilm: bool = False
    camera_model: str | None = None
    dynamic_range_setting: int | None = None
    development_dynamic_range: int | None = None
    auto_dynamic_range: int | None = None
    raw_exposure_bias_ev: float | None = None
    effective_dr_percent: int = 100
    dr_ev_compensation: float = 0.0
    ev100: float | None = None


def _resolve_dr_compensation(
    *,
    dr_setting: int | None,
    dev_dr: int | None,
    auto_dr: int | None,
    raw_exposure_bias_ev: float | None,
) -> tuple[int, float]:
    """Resolve effective DR mode (100/200/400) and positive EV restoration (0.0/1.0/2.0).

    When `DynamicRangeSetting == 0` (`DR Auto`), Fujifilm X-S20 omits `DevelopmentDynamicRange`
    (`0x1403`) and writes the chosen dynamic range to `AutoDynamicRange` (`0x140B`) instead. If
    neither MakerNote DR percentage tag is present, falls back to `RawExposureBias` (`0x9650`),
    handling both real camera baseline shifts (`-0.72`, `-1.72`, `-2.72` EV) and direct synthetic
    exposure biases (`0.0`, `-1.0`, `-2.0` EV).
    """
    dr_pct: int | None = None
    if dr_setting == 0 and auto_dr is not None:
        dr_pct = auto_dr
    elif dev_dr is not None:
        dr_pct = dev_dr
    elif auto_dr is not None:
        dr_pct = auto_dr

    if dr_pct is not None and dr_pct >= 100:
        ev = max(0.0, float(math.log2(dr_pct / 100.0)))
        return dr_pct, round(ev, 6)

    if raw_exposure_bias_ev is not None:
        bias = float(raw_exposure_bias_ev)
        rel_to_baseline = bias - FUJI_DR100_BASELINE_BIAS_EV
        nearest_stop = round(rel_to_baseline)
        if abs(rel_to_baseline - nearest_stop) <= 0.20:
            ev = max(0.0, float(-nearest_stop))
        else:
            ev = max(0.0, float(-bias))
        inferred_pct = max(100, int(round(100.0 * (2.0**ev))))
        return inferred_pct, round(ev, 6)

    return 100, 0.0


def _read_ifd_entries(
    buf: bytes, ifd_offset: int, endian: str
) -> dict[int, tuple[int, int, bytes]]:
    """Parse a TIFF/MakerNote IFD table into `{tag: (field_type, count, raw_4_bytes)}`."""
    if ifd_offset < 0 or ifd_offset + 2 > len(buf):
        return {}
    (n_entries,) = struct.unpack_from(endian + "H", buf, ifd_offset)
    max_possible = (len(buf) - (ifd_offset + 2)) // 12
    n_entries = min(n_entries, max_possible, 512)

    entries: dict[int, tuple[int, int, bytes]] = {}
    pos = ifd_offset + 2
    for _ in range(n_entries):
        tag, field_type, count = struct.unpack_from(endian + "HHI", buf, pos)
        entries[tag] = (field_type, count, buf[pos + 8 : pos + 12])
        pos += 12
    return entries


def _decode_uint_scalar(buf: bytes, endian: str, entry: tuple[int, int, bytes]) -> int | None:
    """Decode a scalar UINT16 (`type=3`) or UINT32 (`type=4`) TIFF IFD entry."""
    field_type, count, raw_val = entry
    if count < 1:
        return None
    if field_type == 3:  # SHORT (uint16)
        if count <= 2:
            return int(struct.unpack_from(endian + "H", raw_val, 0)[0])
        off = int(struct.unpack_from(endian + "I", raw_val, 0)[0])
        if 0 <= off <= len(buf) - 2:
            return int(struct.unpack_from(endian + "H", buf, off)[0])
    elif field_type == 4:  # LONG (uint32)
        if count == 1:
            return int(struct.unpack_from(endian + "I", raw_val, 0)[0])
        off = int(struct.unpack_from(endian + "I", raw_val, 0)[0])
        if 0 <= off <= len(buf) - 4:
            return int(struct.unpack_from(endian + "I", buf, off)[0])
    return None


def _decode_rational_scalar(buf: bytes, endian: str, entry: tuple[int, int, bytes]) -> float | None:
    """Decode an unsigned RATIONAL (`type=5`) TIFF IFD entry as a float."""
    field_type, count, raw_val = entry
    if field_type != 5 or count < 1:
        return None
    off = int(struct.unpack_from(endian + "I", raw_val, 0)[0])
    if 0 <= off <= len(buf) - 8:
        num, den = struct.unpack_from(endian + "II", buf, off)
        if den != 0:
            return float(num) / float(den)
    return None


def _compute_ev100_from_exif_ifd(
    tiff_buf: bytes, endian: str, exif_ifd: dict[int, tuple[int, int, bytes]]
) -> float | None:
    """Compute ISO 2720 capture exposure value `EV100 = log2(N^2 / t) - log2(ISO / 100)`."""
    if not ({_TAG_FNUMBER, _TAG_EXPOSURE_TIME, _TAG_ISO_SPEED} <= set(exif_ifd)):
        return None
    f_number = _decode_rational_scalar(tiff_buf, endian, exif_ifd[_TAG_FNUMBER])
    exposure_s = _decode_rational_scalar(tiff_buf, endian, exif_ifd[_TAG_EXPOSURE_TIME])
    iso_speed = _decode_uint_scalar(tiff_buf, endian, exif_ifd[_TAG_ISO_SPEED])
    if (
        f_number is None
        or exposure_s is None
        or iso_speed is None
        or f_number <= 0.0
        or exposure_s <= 0.0
        or iso_speed <= 0
    ):
        return None
    return float(math.log2((f_number * f_number) / exposure_s) - math.log2(iso_speed / 100.0))


def _parse_fuji_makernote(mn_buf: bytes) -> tuple[int | None, int | None, int | None]:
    """Parse a Fujifilm MakerNote (`b'FUJIFILM' + uint32_le_offset + IFD`) for DR tags."""
    if len(mn_buf) < 14 or not mn_buf.startswith(FUJI_MAKERNOTE_MAGIC):
        return _EMPTY_DR_TAGS
    (ifd_off,) = struct.unpack_from("<I", mn_buf, 8)
    entries = _read_ifd_entries(mn_buf, ifd_off, "<")
    return (
        _decode_uint_scalar(mn_buf, "<", entries[_MN_DR_SETTING])
        if _MN_DR_SETTING in entries
        else None,
        _decode_uint_scalar(mn_buf, "<", entries[_MN_DEV_DR]) if _MN_DEV_DR in entries else None,
        _decode_uint_scalar(mn_buf, "<", entries[_MN_AUTO_DR]) if _MN_AUTO_DR in entries else None,
    )


def _extract_makernote_entry(
    tiff_buf: bytes, endian: str, entry: tuple[int, int, bytes]
) -> tuple[int | None, int | None, int | None]:
    """Slice a MakerNote blob from a TIFF buffer and parse its DR tags."""
    _, count, raw_val = entry
    if count < 14:
        return _EMPTY_DR_TAGS
    mn_off = int(struct.unpack_from(endian + "I", raw_val, 0)[0])
    if 0 <= mn_off < len(tiff_buf):
        mn_end = min(len(tiff_buf), mn_off + count)
        return _parse_fuji_makernote(tiff_buf[mn_off:mn_end])
    return _EMPTY_DR_TAGS


def _parse_tiff_exif_info(
    tiff_buf: bytes,
) -> tuple[int | None, int | None, int | None, float | None]:
    """Parse Fujifilm MakerNote DR tags and standard EXIF `EV100` from a TIFF/EXIF block."""
    if len(tiff_buf) < 8:
        return _EMPTY_EXIF_INFO
    byte_order = tiff_buf[:2]
    if byte_order == b"II":
        endian = "<"
    elif byte_order == b"MM":
        endian = ">"
    else:
        return _EMPTY_EXIF_INFO

    magic, ifd0_off = struct.unpack_from(endian + "HI", tiff_buf, 2)
    if magic != 42:
        return _EMPTY_EXIF_INFO

    ifd0 = _read_ifd_entries(tiff_buf, ifd0_off, endian)
    dr_tags = _EMPTY_DR_TAGS
    ev100: float | None = None
    if _TAG_EXIF_IFD in ifd0:
        exif_off = _decode_uint_scalar(tiff_buf, endian, ifd0[_TAG_EXIF_IFD])
        if exif_off is not None:
            exif_ifd = _read_ifd_entries(tiff_buf, exif_off, endian)
            ev100 = _compute_ev100_from_exif_ifd(tiff_buf, endian, exif_ifd)
            if _TAG_MAKERNOTE in exif_ifd:
                dr_tags = _extract_makernote_entry(tiff_buf, endian, exif_ifd[_TAG_MAKERNOTE])
    if dr_tags == _EMPTY_DR_TAGS and _TAG_MAKERNOTE in ifd0:
        dr_tags = _extract_makernote_entry(tiff_buf, endian, ifd0[_TAG_MAKERNOTE])
    return (*dr_tags, ev100)


def parse_tiff_ev100(path: Path) -> float | None:
    """Extract ISO 2720 `EV100` from the leading TIFF/EXIF header of a RAW file."""
    try:
        with path.open("rb") as handle:
            head = handle.read(_MAX_JPEG_HEADER_SCAN_BYTES)
    except OSError:
        return None
    return _parse_tiff_exif_info(head)[3]


def _parse_jpeg_exif(jpeg_buf: bytes) -> tuple[int | None, int | None, int | None, float | None]:
    """Scan JPEG markers from SOI (`FF D8`) to locate `APP1` (`Exif\\0\\0`) and parse DR + EV100."""
    if len(jpeg_buf) < 4 or jpeg_buf[:2] != b"\xff\xd8":
        return _EMPTY_EXIF_INFO
    pos = 2
    limit = len(jpeg_buf)
    while pos + 4 <= limit:
        if jpeg_buf[pos] != 0xFF:
            break
        while pos < limit and jpeg_buf[pos] == 0xFF:
            pos += 1
        if pos >= limit:
            break
        marker = jpeg_buf[pos]
        pos += 1
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
            continue
        if marker == 0xDA or pos + 2 > limit:  # Start of Scan (SOS)
            break
        (seg_len,) = struct.unpack_from(">H", jpeg_buf, pos)
        if seg_len < 2:
            break
        seg_start = pos + 2
        seg_end = min(limit, pos + seg_len)
        if marker == 0xE1 and jpeg_buf[seg_start : seg_start + 6] == b"Exif\x00\x00":
            return _parse_tiff_exif_info(jpeg_buf[seg_start + 6 : seg_end])
        pos += seg_len
    return _EMPTY_EXIF_INFO


def _parse_raf_meta_container(meta_buf: bytes) -> float | None:
    """Parse big-endian TLV records in the `.RAF` Meta Container for tag `0x9650`."""
    if len(meta_buf) < 4:
        return None
    (n_records,) = struct.unpack_from(">I", meta_buf, 0)
    n_records = min(n_records, 256)
    pos = 4
    for _ in range(n_records):
        if pos + 4 > len(meta_buf):
            break
        rec_tag, rec_len = struct.unpack_from(">HH", meta_buf, pos)
        val_start = pos + 4
        val_end = val_start + rec_len
        if val_end > len(meta_buf):
            break
        if rec_tag == _TAG_RAW_EXPOSURE_BIAS and rec_len >= 4:
            num, den = struct.unpack_from(">2h", meta_buf, val_start)
            if den != 0:
                return float(num) / float(den)
        pos = val_end
    return None


def _parse_raf_stream(stream: BinaryIO, total_len: int) -> FujiMetadata:
    """Parse a Fujifilm `.RAF` stream by seeking only to the JPEG EXIF header and Meta Container."""
    stream.seek(0)
    hdr = stream.read(min(148, total_len))
    if len(hdr) < 0x6C or not hdr.startswith(RAF_MAGIC):
        return FujiMetadata()

    cam_raw = hdr[0x1C:0x3C].split(b"\x00", 1)[0].decode("ascii", errors="replace").strip()
    camera_model = cam_raw or None
    jpg_off, jpg_len, meta_off, meta_len, _, _ = struct.unpack_from(">6I", hdr, 0x54)

    raw_exposure_bias_ev: float | None = None
    if 0 < meta_off < total_len and meta_len > 0:
        stream.seek(meta_off)
        meta_slice = stream.read(min(meta_len, _MAX_META_CONTAINER_BYTES, total_len - meta_off))
        raw_exposure_bias_ev = _parse_raf_meta_container(meta_slice)

    dr_setting, dev_dr, auto_dr, ev100 = _EMPTY_EXIF_INFO
    if 0 < jpg_off < total_len and jpg_len > 0:
        stream.seek(jpg_off)
        jpg_slice = stream.read(min(jpg_len, _MAX_JPEG_HEADER_SCAN_BYTES, total_len - jpg_off))
        dr_setting, dev_dr, auto_dr, ev100 = _parse_jpeg_exif(jpg_slice)

    dr_pct, dr_ev = _resolve_dr_compensation(
        dr_setting=dr_setting,
        dev_dr=dev_dr,
        auto_dr=auto_dr,
        raw_exposure_bias_ev=raw_exposure_bias_ev,
    )
    return FujiMetadata(
        is_fujifilm=True,
        camera_model=camera_model,
        dynamic_range_setting=dr_setting,
        development_dynamic_range=dev_dr,
        auto_dynamic_range=auto_dr,
        raw_exposure_bias_ev=raw_exposure_bias_ev,
        effective_dr_percent=dr_pct,
        dr_ev_compensation=dr_ev,
        ev100=ev100,
    )


def parse_fuji_raf_metadata(source: str | Path | bytes) -> FujiMetadata:
    """Extract Fujifilm DR100/200/400 and `RawExposureBias` metadata from a `.RAF` path or bytes.

    Non-RAF or unrecognized inputs safely return a default
    `FujiMetadata(is_fujifilm=False, effective_dr_percent=100, dr_ev_compensation=0.0)`.
    """
    if isinstance(source, (bytes, bytearray, memoryview)):
        buf = bytes(source)
        if buf.startswith(RAF_MAGIC):
            return _parse_raf_stream(io.BytesIO(buf), len(buf))
        return FujiMetadata()

    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Metadata source file not found: {path}")
    size = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(min(16, size))
        if prefix.startswith(RAF_MAGIC):
            return _parse_raf_stream(handle, size)
    return FujiMetadata()
