"""Unit and integration tests for Fujifilm X-S20 .RAF metadata, DR100/200/400, and WB modes."""

from __future__ import annotations

import struct
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import rawpy
import tifffile

from src.cli import build_parser
from src.utils.colorimetry import REC2020_TO_SRGB, validate_output_color_space
from src.utils.exif_fuji import (
    FUJI_MAKERNOTE_MAGIC,
    RAF_MAGIC,
    _decode_uint_scalar,
    parse_fuji_raf_metadata,
)
from src.utils.export import get_icc_profile_bytes
from src.utils.raw_loader import DEFAULT_RAW_HEADROOM_GAIN, load_linear_scene, validate_wb_mode


def _build_fuji_makernote(tags: list[tuple[int, int, int, bytes]]) -> bytes:
    """Pack a little-endian Fujifilm MakerNote (`b'FUJIFILM' + offset + IFD`)."""
    header = FUJI_MAKERNOTE_MAGIC + struct.pack("<I", 12)
    count_bytes = struct.pack("<H", len(tags))
    entries = b"".join(
        struct.pack("<HHI", tag_id, field_type, count) + raw_val[:4].ljust(4, b"\x00")
        for tag_id, field_type, count, raw_val in tags
    )
    return header + count_bytes + entries + struct.pack("<I", 0)


def _build_synthetic_raf(
    *,
    camera_model: str = "X-S20",
    dr_setting: int | None = 1,
    dev_dr: int | None = 100,
    auto_dr: int | None = None,
    raw_exposure_bias_num_den: tuple[int, int] | None = (-72, 100),
) -> bytes:
    """Construct a valid minimal Fujifilm `.RAF` binary with JPEG EXIF MakerNote and Meta block."""
    mn_tags: list[tuple[int, int, int, bytes]] = []
    if dr_setting is not None:
        mn_tags.append((0x1402, 3, 1, struct.pack("<H", dr_setting)))
    if dev_dr is not None:
        mn_tags.append((0x1403, 3, 1, struct.pack("<H", dev_dr)))
    if auto_dr is not None:
        mn_tags.append((0x140B, 3, 1, struct.pack("<H", auto_dr)))
    makernote = _build_fuji_makernote(mn_tags)

    # Minimal little-endian TIFF: Header (8B) -> IFD0 (18B) -> ExifIFD (18B) -> MakerNote
    ifd0_off = 8
    exif_off = ifd0_off + 2 + 12 + 4  # 26
    mn_off = exif_off + 2 + 12 + 4  # 44
    tiff = (
        b"II"
        + struct.pack("<HI", 42, ifd0_off)
        + struct.pack("<H", 1)
        + struct.pack("<HHII", 0x8769, 4, 1, exif_off)
        + struct.pack("<I", 0)
        + struct.pack("<H", 1)
        + struct.pack("<HHII", 0x927C, 7, len(makernote), mn_off)
        + struct.pack("<I", 0)
        + makernote
    )
    app1_payload = b"Exif\x00\x00" + tiff
    jpeg = (
        b"\xff\xd8\xff\xe1" + struct.pack(">H", len(app1_payload) + 2) + app1_payload + b"\xff\xd9"
    )

    meta_records = b""
    n_rec = 0
    if raw_exposure_bias_num_den is not None:
        num, den = raw_exposure_bias_num_den
        meta_records += struct.pack(">HH2h", 0x9650, 4, num, den)
        n_rec += 1
    meta = struct.pack(">I", n_rec) + meta_records

    hdr = bytearray(148)
    hdr[0:16] = RAF_MAGIC
    hdr[16:20] = b"0201"
    cam_bytes = camera_model.encode("ascii")[:31]
    hdr[0x1C : 0x1C + len(cam_bytes)] = cam_bytes

    jpg_off = 148
    jpg_len = len(jpeg)
    meta_off = jpg_off + jpg_len
    meta_len = len(meta)
    cfa_off = meta_off + meta_len
    cfa_len = 16
    hdr[0x54:0x6C] = struct.pack(">6I", jpg_off, jpg_len, meta_off, meta_len, cfa_off, cfa_len)

    return bytes(hdr) + jpeg + meta + (b"\x00" * cfa_len)


@pytest.mark.parametrize(
    ("dr_setting", "dev_dr", "auto_dr", "bias_pair", "expected_pct", "expected_ev"),
    [
        (1, 100, None, (-72, 100), 100, 0.0),
        (1, 200, None, (-172, 100), 200, 1.0),
        (1, 400, None, (-272, 100), 400, 2.0),
        # X-S20 DR Auto omits 0x1403 (DevelopmentDynamicRange) and sets 0x140B (AutoDynamicRange)
        (0, None, 100, (-72, 100), 100, 0.0),
        (0, None, 200, (-172, 100), 200, 1.0),
        (0, None, 400, (-272, 100), 400, 2.0),
        # Fallback to RAF Meta 0x9650 RawExposureBias when MakerNote DR tags are absent
        (None, None, None, (-72, 100), 100, 0.0),
        (None, None, None, (-172, 100), 200, 1.0),
        (None, None, None, (-272, 100), 400, 2.0),
        (None, None, None, (0, 100), 100, 0.0),
        (None, None, None, (-100, 100), 200, 1.0),
        (None, None, None, (-200, 100), 400, 2.0),
    ],
)
def test_parse_fuji_raf_dr_modes_and_exposure_bias(
    dr_setting: int | None,
    dev_dr: int | None,
    auto_dr: int | None,
    bias_pair: tuple[int, int],
    expected_pct: int,
    expected_ev: float,
) -> None:
    """Verify synthetic `.RAF` headers resolve DR100 -> 0 EV, DR200 -> +1 EV, DR400 -> +2 EV."""
    raf_bytes = _build_synthetic_raf(
        dr_setting=dr_setting,
        dev_dr=dev_dr,
        auto_dr=auto_dr,
        raw_exposure_bias_num_den=bias_pair,
    )
    meta = parse_fuji_raf_metadata(raf_bytes)
    assert meta.is_fujifilm is True
    assert meta.camera_model == "X-S20"
    assert meta.effective_dr_percent == expected_pct
    assert meta.dr_ev_compensation == pytest.approx(expected_ev, abs=1e-6)


def test_parse_fuji_raf_ignores_non_raf_inputs(tmp_path: Path) -> None:
    """Verify non-RAF bytes and files return default non-Fujifilm metadata without parsing."""
    non_raf_payloads = (
        b"",
        b"not a raf file",
        b"\xff\xd8\xff\xe1\x00\x10Exif\x00\x00II*\x00\xff\xd9",
        b"II*\x00\x08\x00\x00\x00",
        _build_fuji_makernote([(0x1403, 3, 1, struct.pack("<H", 400))]),
    )
    for payload in non_raf_payloads:
        meta = parse_fuji_raf_metadata(payload)
        assert meta.is_fujifilm is False
        assert meta.effective_dr_percent == 100
        assert meta.dr_ev_compensation == 0.0

    non_raf_file = tmp_path / "photo.jpg"
    non_raf_file.write_bytes(non_raf_payloads[2])
    file_meta = parse_fuji_raf_metadata(non_raf_file)
    assert file_meta.is_fujifilm is False
    assert file_meta.effective_dr_percent == 100
    assert file_meta.dr_ev_compensation == 0.0


def test_load_linear_scene_applies_fuji_dr_gain_and_honors_disable_flag(tmp_path: Path) -> None:
    """Verify `load_linear_scene` scales DR100 by 1x, DR200 by 2x, and DR400 by 4x when enabled."""
    base_patch = np.full((16, 16, 3), 0.10, dtype=np.float32)

    for dr_pct, expected_ev, expected_gain in [(100, 0.0, 1.0), (200, 1.0, 2.0), (400, 2.0, 4.0)]:
        raf_path = tmp_path / f"synth_dr{dr_pct}.RAF"
        bias_num = -72 - int(round(expected_ev * 100))
        raf_path.write_bytes(
            _build_synthetic_raf(
                dr_setting=1,
                dev_dr=dr_pct,
                raw_exposure_bias_num_den=(bias_num, 100),
            )
        )
        with patch("src.utils.raw_loader._decode_raw_with_rawpy", return_value=base_patch.copy()):
            scene = load_linear_scene(raf_path, honor_fuji_dr=True)
            assert scene.fuji_dr_ev_applied == pytest.approx(expected_ev)
            assert scene.applied_gain == pytest.approx(expected_gain)
            np.testing.assert_allclose(scene.linear_rec2020, base_patch * expected_gain, rtol=1e-6)

            scene_off = load_linear_scene(raf_path, honor_fuji_dr=False)
            assert scene_off.fuji_dr_ev_applied == 0.0
            assert scene_off.applied_gain == pytest.approx(1.0)
            np.testing.assert_allclose(scene_off.linear_rec2020, base_patch, rtol=1e-6)


def test_wb_modes_dispatch_correct_libraw_parameters(tmp_path: Path) -> None:
    """Verify `as-shot`, `daylight`, and `auto` WB pass exact white-balance controls to LibRaw."""
    raf_path = tmp_path / "wb_test.RAF"
    raf_path.write_bytes(_build_synthetic_raf())

    captured_calls: list[dict[str, object]] = []

    class _FakeRaw:
        daylight_whitebalance = [1.9351494, 0.9405105, 1.5055258, 0.0]

        def __enter__(self) -> _FakeRaw:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def postprocess(self, **kwargs: object) -> np.ndarray:
            captured_calls.append(kwargs)
            return np.full((8, 8, 3), 10000, dtype=np.uint16)

    with patch("src.utils.raw_loader.rawpy.imread", return_value=_FakeRaw()):
        s_as_shot = load_linear_scene(raf_path)
        s_daylight = load_linear_scene(raf_path, wb_mode="daylight")
        s_auto = load_linear_scene(raf_path, wb_mode="auto")

    assert s_as_shot.wb_mode == "as-shot"
    assert captured_calls[0]["output_color"] == rawpy.ColorSpace.Rec2020
    assert captured_calls[0]["use_camera_wb"] is True
    assert captured_calls[0]["use_auto_wb"] is False
    assert captured_calls[0]["user_wb"] is None

    assert s_daylight.wb_mode == "daylight"
    assert captured_calls[1]["output_color"] == rawpy.ColorSpace.Rec2020
    assert captured_calls[1]["use_camera_wb"] is False
    assert captured_calls[1]["use_auto_wb"] is False
    user_wb = captured_calls[1]["user_wb"]
    assert isinstance(user_wb, list)
    assert user_wb[0] == pytest.approx(1.9351494 / 0.9405105, rel=1e-5)
    assert user_wb[1] == pytest.approx(1.0)
    assert user_wb[2] == pytest.approx(1.5055258 / 0.9405105, rel=1e-5)
    assert user_wb[3] == pytest.approx(1.0)

    assert s_auto.wb_mode == "auto"
    assert captured_calls[2]["output_color"] == rawpy.ColorSpace.Rec2020
    assert captured_calls[2]["use_camera_wb"] is False
    assert captured_calls[2]["use_auto_wb"] is True
    assert captured_calls[2]["user_wb"] is None

    expected_val = (10000.0 / 65535.0) * DEFAULT_RAW_HEADROOM_GAIN
    np.testing.assert_allclose(s_daylight.linear_rec2020, expected_val, rtol=1e-5)


def test_raw_ingest_preserves_out_of_srgb_rec2020_colors(tmp_path: Path) -> None:
    """Verify wide-gamut Rec.2020 RAW colors outside sRGB survive ingest unclipped."""
    raf_path = tmp_path / "wide_gamut.RAF"
    raf_path.write_bytes(_build_synthetic_raf())

    # Deep emerald/cyan in Rec.2020 (valid non-negative Rec.2020, strictly negative R in sRGB)
    rec2020_emerald_u16 = np.array([[[500, 42000, 20000]]], dtype=np.uint16)

    class _WideGamutFakeRaw:
        daylight_whitebalance = [1.0, 1.0, 1.0, 1.0]

        def __enter__(self) -> _WideGamutFakeRaw:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def postprocess(self, **kwargs: object) -> np.ndarray:
            assert kwargs["output_color"] == rawpy.ColorSpace.Rec2020
            return np.broadcast_to(rec2020_emerald_u16, (8, 8, 3)).copy()

    with patch("src.utils.raw_loader.rawpy.imread", return_value=_WideGamutFakeRaw()):
        scene = load_linear_scene(raf_path)

    pix_2020 = scene.linear_rec2020[0, 0]
    expected = (rec2020_emerald_u16[0, 0].astype(np.float32) / 65535.0) * DEFAULT_RAW_HEADROOM_GAIN
    np.testing.assert_allclose(pix_2020, expected, rtol=1e-5)
    # Confirm this pixel truly lies outside sRGB (negative R when projected to sRGB)
    pix_srgb = pix_2020.astype(np.float64) @ REC2020_TO_SRGB.T
    assert float(pix_srgb[0]) < -0.10


def test_cli_wb_fuji_dr_and_color_space_flags() -> None:
    """Verify CLI `develop` parses `--wb`, `--no-fuji-dr`, and `--color-space {srgb,p3}`."""
    parser = build_parser()

    default_args = parser.parse_args(["develop", "samples/"])
    assert default_args.wb == "as-shot"
    assert default_args.no_fuji_dr is False
    assert default_args.color_space == "srgb"

    day_args = parser.parse_args(["develop", "samples/", "--wb", "daylight", "--color-space", "p3"])
    assert day_args.wb == "daylight"
    assert day_args.color_space == "p3"

    auto_args = parser.parse_args(["develop", "samples/", "--wb", "auto", "--no-fuji-dr"])
    assert auto_args.wb == "auto"
    assert auto_args.no_fuji_dr is True

    with pytest.raises(SystemExit):
        parser.parse_args(["develop", "samples/", "--auto-wb"])

    with pytest.raises(SystemExit):
        parser.parse_args(["develop", "samples/", "--color-space", "prophoto"])

    with pytest.raises(ValueError, match="Unknown wb_mode"):
        validate_wb_mode("tungsten")

    with pytest.raises(ValueError, match="Unknown color_space"):
        validate_output_color_space("adobe")


def test_real_xs20_raf_samples_dr_and_daylight_wb_shift_if_present() -> None:
    """Verify real X-S20 `.RAF` files in `samples/` parse DR metadata and daylight WB shifts."""
    dr100_sample = Path("samples/DSCF3923.RAF")
    dr200_sample = Path("samples/DSCF7922.RAF")
    if not (dr100_sample.is_file() and dr200_sample.is_file()):
        pytest.skip("Optional X-S20 .RAF sample files not present")

    m100 = parse_fuji_raf_metadata(dr100_sample)
    m200 = parse_fuji_raf_metadata(dr200_sample)
    assert m100.camera_model == "X-S20"
    assert m100.effective_dr_percent == 100
    assert m100.dr_ev_compensation == pytest.approx(0.0)
    assert m200.camera_model == "X-S20"
    assert m200.effective_dr_percent == 200
    assert m200.dr_ev_compensation == pytest.approx(1.0)

    # DSCF3923 was shot with custom warm WB (R/G=2.38 vs daylight 2.06), so fixed 5500K daylight
    # balance must preserve the scene's cooler ambient R/B ratio rather than neutralizing it.
    as_shot = load_linear_scene(dr100_sample, wb_mode="as-shot", max_dimension=320)
    daylight = load_linear_scene(dr100_sample, wb_mode="daylight", max_dimension=320)
    rb_as_shot = float(
        np.mean(as_shot.linear_rec2020[:, :, 0]) / np.mean(as_shot.linear_rec2020[:, :, 2])
    )
    rb_daylight = float(
        np.mean(daylight.linear_rec2020[:, :, 0]) / np.mean(daylight.linear_rec2020[:, :, 2])
    )
    assert abs(rb_as_shot - rb_daylight) > 0.15


def test_uint16_tiff_srgb_icc_linearizes_while_untagged_stays_linear(tmp_path: Path) -> None:
    """Verify sRGB-tagged uint16 TIFFs linearize (`0.50 -> ~0.214`) while untagged stay linear."""
    u16_mid = np.full((8, 8, 3), int(round(0.5 * 65535)), dtype=np.uint16)

    srgb_tif = tmp_path / "srgb_u16.tif"
    tifffile.imwrite(srgb_tif, u16_mid, photometric="rgb", iccprofile=get_icc_profile_bytes("srgb"))
    untagged_tif = tmp_path / "linear_u16.tif"
    tifffile.imwrite(untagged_tif, u16_mid, photometric="rgb")

    srgb_scene = load_linear_scene(srgb_tif)
    untagged_scene = load_linear_scene(untagged_tif)

    # Neutral gray is invariant under sRGB -> Rec.2020 (matrix rows sum to 1.0)
    np.testing.assert_allclose(srgb_scene.linear_rec2020, 0.214041, atol=1e-3)
    np.testing.assert_allclose(untagged_scene.linear_rec2020, 0.5, atol=1e-3)


def test_raw_sips_fallback_warns_only_on_libraw_errors(tmp_path: Path) -> None:
    """Verify sips fallback warns on LibRaw errors and does not swallow unrelated exceptions."""
    raf_path = tmp_path / "fallback.RAF"
    raf_path.write_bytes(_build_synthetic_raf())
    sips_patch = np.full((8, 8, 3), 0.18, dtype=np.float32)

    with (
        patch(
            "src.utils.raw_loader._decode_raw_with_rawpy",
            side_effect=rawpy.LibRawFileUnsupportedError("unsupported"),
        ),
        patch("src.utils.raw_loader._decode_raw_with_macos_sips", return_value=sips_patch),
        pytest.warns(RuntimeWarning, match="falling back to macOS 'sips'"),
    ):
        scene = load_linear_scene(raf_path, wb_mode="daylight")
    np.testing.assert_allclose(scene.linear_rec2020, sips_patch)

    with (
        patch(
            "src.utils.raw_loader._decode_raw_with_rawpy",
            side_effect=RuntimeError("unexpected bug"),
        ),
        pytest.raises(RuntimeError, match="unexpected bug"),
    ):
        load_linear_scene(raf_path)


def test_cli_rejects_non_positive_samples() -> None:
    """Verify `--samples`, `--max-dim`, `--width`, and `--height` reject `<= 0`."""
    parser = build_parser()
    cases = (
        (["develop", "samples/"], "--samples"),
        (["develop", "samples/"], "--max-dim"),
        (["test-target"], "--samples"),
        (["test-target"], "--width"),
        (["test-target"], "--height"),
    )
    for cmd, flag in cases:
        for bad in ("0", "-2"):
            with pytest.raises(SystemExit):
                parser.parse_args([*cmd, flag, bad])


def test_big_endian_short2_inline_decoding() -> None:
    """Verify big-endian TIFF `SHORT[2]` decodes inline instead of treating bytes as an offset."""
    raw_val = struct.pack(">2H", 200, 400)
    assert _decode_uint_scalar(b"", ">", (3, 2, raw_val)) == 200


def test_raw_fast_preview_uses_linear_for_xtrans_and_half_size_for_bayer(tmp_path: Path) -> None:
    """Fast `--max-dim` <= half sensor long edge switches X-Trans to LINEAR and Bayer to half."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.utils.raw_loader import _decode_raw_with_rawpy

    for pattern_shape, max_dim, expect_half, expect_algo in (
        ((6, 6), 2000, False, rawpy.DemosaicAlgorithm.LINEAR),
        ((6, 6), None, False, None),
        ((2, 2), 2000, True, None),
        ((2, 2), 4500, False, None),
    ):
        mock_raw = MagicMock()
        mock_raw.__enter__.return_value = mock_raw
        mock_raw.sizes = SimpleNamespace(width=6252, height=4176)
        mock_raw.raw_pattern = np.zeros(pattern_shape, dtype=np.uint8)
        mock_raw.daylight_whitebalance = [1.0, 1.0, 1.0, 1.0]
        mock_raw.postprocess.return_value = np.zeros((16, 16, 3), dtype=np.uint16)

        with patch("rawpy.imread", return_value=mock_raw):
            _decode_raw_with_rawpy(tmp_path / "dummy.RAF", max_dimension=max_dim)

        kwargs = mock_raw.postprocess.call_args.kwargs
        assert kwargs["half_size"] is expect_half
        assert kwargs["demosaic_algorithm"] == expect_algo
