"""Lightweight binary parser for Fujifilm .RAF headers, EXIF IFDs, and MakerNote DR/exposure tags.

Reads Fujifilm `DevelopmentDynamicRange` (`0x1403`), `AutoDynamicRange` (`0x140B`),
`DynamicRangeSetting` (`0x1402`), `FilmMode` (`0x1401`), and RAF Meta Container `RawExposureBias`
(`0x9650`) directly from `.RAF` headers without external `exiftool` dependencies or reading the
multi-megabyte raw CFA payload.
"""

from __future__ import annotations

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

# TIFF tag IDs
_TAG_MAKE = 0x010F
_TAG_MODEL = 0x0110
_TAG_EXIF_IFD = 0x8769
_TAG_ISO = 0x8827
_TAG_MAKERNOTE = 0x927C
_TAG_RAW_EXPOSURE_BIAS = 0x9650

# Fujifilm MakerNote tag IDs
_MN_WHITE_BALANCE = 0x1002
_MN_DYNAMIC_RANGE = 0x1400
_MN_FILM_MODE = 0x1401
_MN_DR_SETTING = 0x1402
_MN_DEV_DR = 0x1403
_MN_AUTO_DR = 0x140B

FUJI_FILM_MODES: dict[int, str] = {
    0x0000: "Provia / Standard",
    0x0100: "Studio Portrait",
    0x0110: "Studio Portrait Enhanced Saturation",
    0x0120: "Astia / Soft",
    0x0130: "Studio Portrait Enhanced Sharpness",
    0x0200: "Velvia / Vivid",
    0x0300: "Pro Neg. Std",
    0x0400: "Velvia / Vivid",
    0x0500: "Pro Neg. Std",
    0x0501: "Pro Neg. Hi",
    0x0600: "Classic Chrome",
    0x0700: "Eterna",
    0x0800: "Classic Neg.",
    0x0900: "Eterna Bleach Bypass",
    0x0A00: "Nostalgic Neg.",
    0x0B00: "Reala Ace",
}


@dataclass(frozen=True)
class FujiMetadata:
    """Parsed Fujifilm `.RAF` / MakerNote exposure and dynamic-range metadata."""

    is_fujifilm: bool = False
    camera_model: str | None = None
    iso: int | None = None
    dynamic_range_setting: int | None = None
    development_dynamic_range: int | None = None
    auto_dynamic_range: int | None = None
    raw_exposure_bias_ev: float | None = None
    film_mode_code: int | None = None
    white_balance_code: int | None = None
    effective_dr_percent: int = 100
    dr_ev_compensation: float = 0.0

    @property
    def film_mode_name(self) -> str | None:
        """Return human-readable Fujifilm Film Simulation name if recognized."""
        if self.film_mode_code is None:
            return None
        return FUJI_FILM_MODES.get(self.film_mode_code, f"0x{self.film_mode_code:04x}")


@dataclass
class _MutableTags:
    """Accumulator populated while scanning RAF container, EXIF IFDs, and MakerNote records."""

    is_fujifilm: bool = False
    camera_model: str | None = None
    iso: int | None = None
    dynamic_range_setting: int | None = None
    development_dynamic_range: int | None = None
    auto_dynamic_range: int | None = None
    raw_exposure_bias_ev: float | None = None
    film_mode_code: int | None = None
    white_balance_code: int | None = None


def _resolve_dr_compensation(tags: _MutableTags) -> tuple[int, float]:
    """Resolve effective DR mode (100/200/400) and positive EV restoration (0.0/1.0/2.0).

    When `DynamicRangeSetting == 0` (`DR Auto`), Fujifilm X-S20 omits `DevelopmentDynamicRange`
    (`0x1403`) and writes the chosen dynamic range to `AutoDynamicRange` (`0x140B`) instead. If
    neither MakerNote DR percentage tag is present, falls back to `RawExposureBias` (`0x9650`),
    handling both real camera baseline shifts (`-0.72`, `-1.72`, `-2.72` EV) and direct synthetic
    exposure biases (`0.0`, `-1.0`, `-2.0` EV).
    """
    dr_pct: int | None = None
    if tags.dynamic_range_setting == 0 and tags.auto_dynamic_range is not None:
        dr_pct = tags.auto_dynamic_range
    elif tags.development_dynamic_range is not None:
        dr_pct = tags.development_dynamic_range
    elif tags.auto_dynamic_range is not None:
        dr_pct = tags.auto_dynamic_range

    if dr_pct is not None and dr_pct >= 100:
        ev = max(0.0, float(math.log2(dr_pct / 100.0)))
        return dr_pct, round(ev, 6)

    if tags.raw_exposure_bias_ev is not None:
        bias = float(tags.raw_exposure_bias_ev)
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
        if count == 1 or (count == 2 and endian == "<"):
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


def _decode_signed_rational_or_pair(
    buf: bytes, endian: str, entry: tuple[int, int, bytes]
) -> float | None:
    """Decode an SRATIONAL (`type=10`), RATIONAL (`type=5`), or SSHORT[2] (`type=8`) bias tag."""
    field_type, count, raw_val = entry
    if field_type in (5, 10) and count >= 1:
        off = int(struct.unpack_from(endian + "I", raw_val, 0)[0])
        if 0 <= off <= len(buf) - 8:
            fmt = endian + ("2I" if field_type == 5 else "2i")
            num, den = struct.unpack_from(fmt, buf, off)
            if den != 0:
                return float(num) / float(den)
    elif field_type == 8 and count == 2:  # SSHORT[2] inline in 4-byte value slot
        num, den = struct.unpack_from(endian + "2h", raw_val, 0)
        if den != 0:
            return float(num) / float(den)
    return None


def _decode_ascii(buf: bytes, endian: str, entry: tuple[int, int, bytes]) -> str | None:
    """Decode an ASCII (`type=2`) TIFF IFD string entry."""
    field_type, count, raw_val = entry
    if field_type != 2 or count < 1:
        return None
    if count <= 4:
        raw_bytes = raw_val[:count]
    else:
        off = int(struct.unpack_from(endian + "I", raw_val, 0)[0])
        if off < 0 or off + count > len(buf):
            return None
        raw_bytes = buf[off : off + count]
    text = raw_bytes.split(b"\x00", 1)[0].decode("ascii", errors="replace").strip()
    return text or None


def _parse_fuji_makernote(mn_buf: bytes, tags: _MutableTags) -> None:
    """Parse a Fujifilm MakerNote (`b'FUJIFILM' + uint32_le_offset + IFD`) into `tags`."""
    if len(mn_buf) < 14 or not mn_buf.startswith(FUJI_MAKERNOTE_MAGIC):
        return
    tags.is_fujifilm = True
    (ifd_off,) = struct.unpack_from("<I", mn_buf, 8)
    entries = _read_ifd_entries(mn_buf, ifd_off, "<")

    if _MN_WHITE_BALANCE in entries:
        tags.white_balance_code = _decode_uint_scalar(mn_buf, "<", entries[_MN_WHITE_BALANCE])
    if _MN_FILM_MODE in entries:
        tags.film_mode_code = _decode_uint_scalar(mn_buf, "<", entries[_MN_FILM_MODE])
    if _MN_DR_SETTING in entries:
        tags.dynamic_range_setting = _decode_uint_scalar(mn_buf, "<", entries[_MN_DR_SETTING])
    if _MN_DEV_DR in entries:
        tags.development_dynamic_range = _decode_uint_scalar(mn_buf, "<", entries[_MN_DEV_DR])
    if _MN_AUTO_DR in entries:
        tags.auto_dynamic_range = _decode_uint_scalar(mn_buf, "<", entries[_MN_AUTO_DR])
    if _TAG_RAW_EXPOSURE_BIAS in entries and tags.raw_exposure_bias_ev is None:
        tags.raw_exposure_bias_ev = _decode_signed_rational_or_pair(
            mn_buf, "<", entries[_TAG_RAW_EXPOSURE_BIAS]
        )


def _parse_tiff_payload(tiff_buf: bytes, tags: _MutableTags) -> None:
    """Parse a TIFF/EXIF byte block (`II*\\0` or `MM\\0*`) and any nested Fujifilm MakerNote."""
    if len(tiff_buf) < 8:
        return
    byte_order = tiff_buf[:2]
    if byte_order == b"II":
        endian = "<"
    elif byte_order == b"MM":
        endian = ">"
    else:
        return

    magic, ifd0_off = struct.unpack_from(endian + "HI", tiff_buf, 2)
    if magic != 42:
        return

    ifd0 = _read_ifd_entries(tiff_buf, ifd0_off, endian)
    if _TAG_MAKE in ifd0:
        make = _decode_ascii(tiff_buf, endian, ifd0[_TAG_MAKE])
        if make and "FUJIFILM" in make.upper():
            tags.is_fujifilm = True
    if _TAG_MODEL in ifd0 and not tags.camera_model:
        tags.camera_model = _decode_ascii(tiff_buf, endian, ifd0[_TAG_MODEL])
    if _TAG_RAW_EXPOSURE_BIAS in ifd0 and tags.raw_exposure_bias_ev is None:
        tags.raw_exposure_bias_ev = _decode_signed_rational_or_pair(
            tiff_buf, endian, ifd0[_TAG_RAW_EXPOSURE_BIAS]
        )
    if _TAG_MAKERNOTE in ifd0:
        _extract_makernote_entry(tiff_buf, endian, ifd0[_TAG_MAKERNOTE], tags)

    if _TAG_EXIF_IFD in ifd0:
        exif_off = _decode_uint_scalar(tiff_buf, endian, ifd0[_TAG_EXIF_IFD])
        if exif_off is not None:
            exif_ifd = _read_ifd_entries(tiff_buf, exif_off, endian)
            if _TAG_ISO in exif_ifd:
                tags.iso = _decode_uint_scalar(tiff_buf, endian, exif_ifd[_TAG_ISO])
            if _TAG_RAW_EXPOSURE_BIAS in exif_ifd and tags.raw_exposure_bias_ev is None:
                tags.raw_exposure_bias_ev = _decode_signed_rational_or_pair(
                    tiff_buf, endian, exif_ifd[_TAG_RAW_EXPOSURE_BIAS]
                )
            if _TAG_MAKERNOTE in exif_ifd:
                _extract_makernote_entry(tiff_buf, endian, exif_ifd[_TAG_MAKERNOTE], tags)


def _extract_makernote_entry(
    tiff_buf: bytes, endian: str, entry: tuple[int, int, bytes], tags: _MutableTags
) -> None:
    """Slice a MakerNote blob from a TIFF buffer and forward it to `_parse_fuji_makernote`."""
    _, count, raw_val = entry
    if count < 14:
        return
    mn_off = int(struct.unpack_from(endian + "I", raw_val, 0)[0])
    if 0 <= mn_off and mn_off < len(tiff_buf):
        mn_end = min(len(tiff_buf), mn_off + count)
        _parse_fuji_makernote(tiff_buf[mn_off:mn_end], tags)


def _parse_jpeg_exif(jpeg_buf: bytes, tags: _MutableTags) -> None:
    """Scan JPEG markers from SOI (`FF D8`) to locate `APP1` (`Exif\\0\\0`) and parse its TIFF."""
    if len(jpeg_buf) < 4 or jpeg_buf[:2] != b"\xff\xd8":
        return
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
            _parse_tiff_payload(jpeg_buf[seg_start + 6 : seg_end], tags)
            return
        pos += seg_len


def _parse_raf_meta_container(meta_buf: bytes, tags: _MutableTags) -> None:
    """Parse big-endian TLV records in the `.RAF` Meta Container for tag `0x9650`."""
    if len(meta_buf) < 4:
        return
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
                tags.raw_exposure_bias_ev = float(num) / float(den)
        pos = val_end


def _parse_raf_stream(stream: BinaryIO, total_len: int, tags: _MutableTags) -> None:
    """Parse a Fujifilm `.RAF` stream by seeking only to the JPEG EXIF header and Meta Container."""
    stream.seek(0)
    hdr = stream.read(min(148, total_len))
    if len(hdr) < 0x6C or not hdr.startswith(RAF_MAGIC):
        return

    tags.is_fujifilm = True
    cam_raw = hdr[0x1C:0x3C].split(b"\x00", 1)[0].decode("ascii", errors="replace").strip()
    if cam_raw:
        tags.camera_model = cam_raw

    jpg_off, jpg_len, meta_off, meta_len, _, _ = struct.unpack_from(">6I", hdr, 0x54)

    if 0 < meta_off < total_len and meta_len > 0:
        stream.seek(meta_off)
        meta_slice = stream.read(min(meta_len, _MAX_META_CONTAINER_BYTES, total_len - meta_off))
        _parse_raf_meta_container(meta_slice, tags)

    if 0 < jpg_off < total_len and jpg_len > 0:
        stream.seek(jpg_off)
        jpg_slice = stream.read(min(jpg_len, _MAX_JPEG_HEADER_SCAN_BYTES, total_len - jpg_off))
        _parse_jpeg_exif(jpg_slice, tags)


def parse_fuji_raf_metadata(source: str | Path | bytes) -> FujiMetadata:
    """Extract Fujifilm DR100/200/400 and `RawExposureBias` metadata from a path or byte buffer.

    Accepts a `.RAF` file path, raw `.RAF` header bytes, standalone TIFF/EXIF bytes, or a raw
    `FUJIFILM` MakerNote buffer. Non-Fujifilm or unrecognized inputs safely return a default
    `FujiMetadata(is_fujifilm=False, effective_dr_percent=100, dr_ev_compensation=0.0)`.
    """
    tags = _MutableTags()

    if isinstance(source, (bytes, bytearray, memoryview)):
        buf = bytes(source)
        if buf.startswith(RAF_MAGIC):
            import io

            _parse_raf_stream(io.BytesIO(buf), len(buf), tags)
        elif buf.startswith(FUJI_MAKERNOTE_MAGIC):
            _parse_fuji_makernote(buf, tags)
        elif buf.startswith(b"Exif\x00\x00"):
            _parse_tiff_payload(buf[6:], tags)
        elif buf[:2] in (b"II", b"MM"):
            _parse_tiff_payload(buf, tags)
        elif buf[:2] == b"\xff\xd8":
            _parse_jpeg_exif(buf, tags)
    else:
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Metadata source file not found: {path}")
        size = path.stat().st_size
        with path.open("rb") as handle:
            prefix = handle.read(min(16, size))
            if prefix.startswith(RAF_MAGIC):
                _parse_raf_stream(handle, size, tags)
            elif prefix[:2] in (b"II", b"MM"):
                handle.seek(0)
                _parse_tiff_payload(handle.read(min(size, _MAX_JPEG_HEADER_SCAN_BYTES)), tags)
            elif prefix[:2] == b"\xff\xd8":
                handle.seek(0)
                _parse_jpeg_exif(handle.read(min(size, _MAX_JPEG_HEADER_SCAN_BYTES)), tags)

    if not tags.is_fujifilm:
        return FujiMetadata()

    dr_pct, dr_ev = _resolve_dr_compensation(tags)
    return FujiMetadata(
        is_fujifilm=True,
        camera_model=tags.camera_model,
        iso=tags.iso,
        dynamic_range_setting=tags.dynamic_range_setting,
        development_dynamic_range=tags.development_dynamic_range,
        auto_dynamic_range=tags.auto_dynamic_range,
        raw_exposure_bias_ev=tags.raw_exposure_bias_ev,
        film_mode_code=tags.film_mode_code,
        white_balance_code=tags.white_balance_code,
        effective_dr_percent=dr_pct,
        dr_ev_compensation=dr_ev,
    )
