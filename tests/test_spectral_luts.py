"""Unit, invariant, and Stage 1 ground-truth tests for the TOML spectral LUT architecture."""

from __future__ import annotations

import hashlib
import urllib.error
import warnings
from pathlib import Path

import numpy as np
import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import colour

from src.benchmark.colorimetry import measure_spectral_upsampling_ground_truth
from src.cli import build_parser
from src.cli import main as cli_main
from src.physics.spectral import (
    REC2020_TO_XYZ_D65,
    WAVELENGTHS_NM,
    XYZ_D65_TO_REC2020,
    _cie_cmfs_and_illuminant,
    apply_actinic_spectral_lut,
    build_spectral_tables,
    evaluate_actinic_lut_cpu,
)
from src.physics.spectral_luts import (
    DEFAULT_SPECTRAL_UPSAMPLER,
    REMOTE_SPECTRAL_LUTS,
    LoadedSpectralLUT,
    RemoteSpectralLUTSpec,
    _ensure_asset,
    ensure_spectral_lut_cached,
    load_spectral_lut,
    resample_spectral_grid,
    sample_lut_cubic_2d,
    xyz_to_tc_b,
)
from src.pipeline import E6Pipeline
from src.utils.stocks import load_stock


def _upsample_xyz_to_spectra(xyz: np.ndarray, loaded: LoadedSpectralLUT) -> np.ndarray:
    """Directly upsample CIE XYZ `(..., 3)` via 2D cubic B-splines for test cross-checks."""
    arr = np.asarray(xyz, dtype=np.float64)
    flat_xyz = arr.reshape(-1, 3)
    tc, brightness = xyz_to_tc_b(flat_xyz)
    spectra_36 = resample_spectral_grid(loaded.spectra_2d, loaded.wavelengths_nm, WAVELENGTHS_NM)
    unit_spectra = np.maximum(sample_lut_cubic_2d(spectra_36, tc), 0.0)
    scaled = np.where(brightness[:, None] > 1e-12, unit_spectra * brightness[:, None], 0.0)
    return scaled.reshape((*arr.shape[:-1], len(WAVELENGTHS_NM)))


def _write_synthetic_lut(
    folder: Path,
    *,
    identifier: str = "synthetic_test_lut",
    kind: str = "reflectance",
    lut_size: int = 8,
    bands: int = 41,
    spectral_shape: tuple[int, int, int] = (380, 780, 10),
    scene_illuminant: str | None = "D65",
    midgray: float | None = 0.184,
    data: np.ndarray | None = None,
) -> Path:
    """Create a synthetic `.toml` + `.npy` spectral LUT fixture inside `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    npy_name = f"{identifier}.npy"
    if data is None:
        wl = np.linspace(spectral_shape[0], spectral_shape[1], bands, dtype=np.float32)
        g = np.linspace(0.0, 1.0, lut_size, dtype=np.float32)
        uu, vv = np.meshgrid(g, g, indexing="ij")
        slope = ((uu - 0.5) * 0.4 + (vv - 0.5) * 0.3)[..., None]
        norm_wl = ((wl - 555.0) / 175.0)[None, None, :]
        arr = np.clip(0.35 + slope * norm_wl, 0.05, 1.0).astype(np.float16)
    else:
        arr = data
    np.save(folder / npy_name, arr)

    lines = [
        f'identifier = "{identifier}"',
        f'file = "{npy_name}"',
        f'kind = "{kind}"',
        f'title = "{identifier}"',
        "",
        "[array]",
        f"lut_size = {lut_size}",
        f"bands = {bands}",
        f"spectral_shape = [{spectral_shape[0]}, {spectral_shape[1]}, {spectral_shape[2]}]",
        'dtype = "float16"',
        'observer = "CIE 1931 2 Degree Standard Observer"',
    ]
    if kind == "reflectance" or scene_illuminant is not None:
        lines.append("")
        lines.append("[reflectance]")
        if scene_illuminant is not None:
            lines.append(f'scene_illuminant = "{scene_illuminant}"')
        if midgray is not None:
            lines.append(f"midgray = {midgray}")
        lines.append("bounded = false")

    toml_path = folder / f"{identifier}.toml"
    toml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return toml_path


def test_toml_descriptor_validation_and_corrupt_cache_rejection(tmp_path: Path) -> None:
    """Verify TOML schema validation rejects malformed descriptors and SHA-256 mismatches."""
    bad_kind = _write_synthetic_lut(tmp_path / "bad_kind", kind="emissive")
    with pytest.raises(ValueError, match="unsupported kind"):
        load_spectral_lut(bad_kind)

    bad_bands = _write_synthetic_lut(
        tmp_path / "bad_bands", bands=40, spectral_shape=(380, 780, 10)
    )
    with pytest.raises(ValueError, match="implies 41 bands"):
        load_spectral_lut(bad_bands)

    no_refl = tmp_path / "no_refl.toml"
    no_refl.write_text(
        'identifier = "x"\nfile = "x.npy"\nkind = "reflectance"\n'
        "[array]\nlut_size = 8\nbands = 36\nspectral_shape = [380, 730, 10]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"missing \[reflectance\]"):
        load_spectral_lut(no_refl)

    nan_arr = np.ones((8, 8, 41), dtype=np.float32)
    nan_arr[0, 0, 0] = np.nan
    nan_toml = _write_synthetic_lut(tmp_path / "nan_lut", data=nan_arr)
    with pytest.raises(ValueError, match="NaN or Inf"):
        load_spectral_lut(nan_toml)

    spec = REMOTE_SPECTRAL_LUTS["arctic2026beta04"]
    fake_cache = tmp_path / "cache"
    target_dir = fake_cache / spec.identifier
    target_dir.mkdir(parents=True)
    (target_dir / spec.toml_filename).write_text("tampered = true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ensure_spectral_lut_cached("arctic2026", cache_dir=fake_cache)


def test_dropin_local_toml_supports_reflectance_non_d65_and_irradiance(tmp_path: Path) -> None:
    """Verify local `.toml` LUTs work as drop-in data for reflectance (D65 & E) and irradiance."""
    stock = load_stock("provia_100f")

    refl_d65 = _write_synthetic_lut(
        tmp_path / "refl_d65",
        identifier="synth_d65",
        kind="reflectance",
        scene_illuminant="D65",
    )
    refl_e = _write_synthetic_lut(
        tmp_path / "refl_e",
        identifier="synth_illum_e",
        kind="reflectance",
        scene_illuminant="E",
    )
    irrad = _write_synthetic_lut(
        tmp_path / "irrad",
        identifier="synth_irrad",
        kind="irradiance",
        scene_illuminant=None,
        midgray=None,
    )

    grays = np.array([[[0.05, 0.05, 0.05], [0.18, 0.18, 0.18], [2.5, 2.5, 2.5]]], dtype=np.float32)
    for toml_path, expected_id in (
        (refl_d65, "synth_d65"),
        (refl_e, "synth_illum_e"),
        (irrad, "synth_irrad"),
    ):
        tables = build_spectral_tables(stock, upsampler=toml_path)
        assert tables.upsampler_id == expected_id
        assert len(tables.lut_sha256) == 64
        assert np.all(np.isfinite(tables.actinic_lut_2d))
        assert tables.spline_coeffs_2d.shape == (11, 11, 4)

        act = np.asarray(apply_actinic_spectral_lut(grays, tables))
        np.testing.assert_allclose(act, grays, atol=1e-4, rtol=1e-4)

    loaded_dir = load_spectral_lut(tmp_path / "refl_d65")
    assert loaded_dir.identifier == "synth_d65"

    with pytest.raises(ValueError, match="Unknown spectral upsampler"):
        load_spectral_lut("nonexistent_upsampler")

    pipe_d65 = E6Pipeline.from_stock("provia_100f", upsampler=refl_d65)
    pipe_e = E6Pipeline.from_stock("provia_100f", upsampler=refl_e)
    assert pipe_d65 is not pipe_e
    assert pipe_d65.spectral_tables.upsampler_id == "synth_d65"
    assert pipe_e.spectral_tables.upsampler_id == "synth_illum_e"


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [("arctic2026", "arctic2026beta04"), ("athanor", "athanor2027")],
)
def test_builtin_lut_invariants_neutral_hdr_shadows_rec2020_and_hash(
    alias: str, canonical: str
) -> None:
    """Verify neutral axis, linear shadow/HDR scaling, Rec.2020 purity, and exact 2D parity."""
    assert DEFAULT_SPECTRAL_UPSAMPLER == "arctic2026"
    provia = load_stock("provia_100f")
    velvia = load_stock("velvia_50")

    p_tables_1 = build_spectral_tables(provia, upsampler=alias)
    p_tables_2 = build_spectral_tables(provia, upsampler=canonical)
    v_tables = build_spectral_tables(velvia, upsampler=alias)

    assert p_tables_1.upsampler_id == canonical
    assert p_tables_1.actinic_lut_2d.shape == (192, 192, 3)
    assert p_tables_1.spline_coeffs_2d.shape == (195, 195, 4)
    assert len(p_tables_1.lut_sha256) == 64
    assert p_tables_1.lut_sha256 == p_tables_2.lut_sha256
    assert p_tables_1.lut_sha256 != v_tables.lut_sha256

    if alias == "athanor":
        arctic_p = build_spectral_tables(provia, upsampler="arctic2026")
        assert p_tables_1.lut_sha256 != arctic_p.lut_sha256

    # Rec.2020 primary ramps: finite, non-negative, monotonic, and high spectral purity
    ramp = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    z = np.zeros_like(ramp)
    primaries = np.stack(
        [
            np.stack([ramp, z, z], axis=-1),
            np.stack([z, ramp, z], axis=-1),
            np.stack([z, z, ramp], axis=-1),
        ],
        axis=0,
    )
    act_prim = np.asarray(apply_actinic_spectral_lut(primaries, v_tables))
    assert np.all(np.isfinite(act_prim))
    assert float(np.min(act_prim)) >= 0.0
    assert np.all(np.diff(act_prim[0, :, 0]) >= -1e-5)
    assert np.all(np.diff(act_prim[1, :, 1]) >= -1e-5)
    assert np.all(np.diff(act_prim[2, :, 2]) >= -1e-5)
    assert float(act_prim[0, -1, 0] / (act_prim[0, -1, 1] + act_prim[0, -1, 2] + 1e-6)) > 100.0
    assert float(act_prim[1, -1, 1] / (act_prim[1, -1, 0] + act_prim[1, -1, 2] + 1e-6)) > 50.0
    assert float(act_prim[2, -1, 2] / (act_prim[2, -1, 0] + act_prim[2, -1, 1] + 1e-6)) > 20.0

    # Linear scaling with brightness b from -5.6 EV shadows to +3.3 EV HDR highlights
    probes = np.array(
        [
            [
                [0.40, 0.12, 0.04],
                [0.08, 0.35, 0.09],
                [0.06, 0.10, 0.42],
                [0.18, 0.18, 0.18],
                [0.00, 0.00, 0.00],
            ]
        ],
        dtype=np.float32,
    )
    e_base = np.asarray(apply_actinic_spectral_lut(probes, v_tables))
    for scale in (0.02, 0.1, 4.0, 10.0):
        e_scaled_gpu = np.asarray(apply_actinic_spectral_lut(probes * scale, v_tables))
        e_scaled_cpu = evaluate_actinic_lut_cpu(probes * scale, v_tables)
        np.testing.assert_allclose(e_scaled_gpu, e_base * scale, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(e_scaled_gpu, e_scaled_cpu, rtol=1e-4, atol=1e-4)

    # Direct 2D Metal evaluation matches direct 36-band 2D cubic spectral integration (< 0.0005 EV)
    loaded = load_spectral_lut(alias)
    shape_36 = colour.SpectralShape(380, 730, 10)
    cmfs_36, d55_36, d65_36 = _cie_cmfs_and_illuminant("D55")
    obs_d65 = (d65_36[:, None] * cmfs_36) / float(np.sum(d65_36 * cmfs_36[:, 1]))
    cc_sds = colour.SDS_COLOURCHECKERS["ColorChecker N Ohta"]
    cc_refl = np.stack([cc_sds[k].copy().align(shape_36).values for k in cc_sds], axis=0)
    cc_xyz = cc_refl @ obs_d65
    cc_rgb2020 = np.maximum(cc_xyz @ XYZ_D65_TO_REC2020.T, 0.0).astype(np.float32)

    direct_specs = _upsample_xyz_to_spectra(cc_xyz * 0.02, loaded)
    white_spec = _upsample_xyz_to_spectra(
        np.array([[1.0, 1.0, 1.0]]) @ REC2020_TO_XYZ_D65.T, loaded
    )[0]
    sens = v_tables.sensitivity_curves_rgb.astype(np.float64)
    norm_w = (white_spec[None, :] * sens * d55_36[None, :]).sum(axis=1)
    direct_act = (direct_specs @ (sens * d55_36[None, :]).T) / norm_w[None, :]
    gpu_act = np.asarray(apply_actinic_spectral_lut((cc_rgb2020 * 0.02)[None, :, :], v_tables))[0]
    stop_diff = np.abs(np.log2(np.maximum(gpu_act, 1e-12) / np.maximum(direct_act, 1e-12)))
    assert float(np.max(stop_diff)) < 0.0005

    # Coordinate map sanity: xyz_to_tc_b keeps tc bounded in [0, 1]^2
    sample_xyz = np.array([[0.95047, 1.0, 1.08883], [0.637, 0.263, 0.0], [0.131, 0.046, 0.823]])
    tc, _ = xyz_to_tc_b(sample_xyz)
    assert np.all((tc >= 0.0) & (tc <= 1.0))


def test_stage1_ground_truth_arctic2026_accuracy_gates() -> None:
    """Lock Stage 1 ground-truth stop-error and pipeline dE2000 ceilings for arctic2026beta04."""
    gates = {
        "provia_100f": ((0.13, 1.8), (0.10, 2.0)),
        "velvia_50": ((0.20, 2.8), (0.13, 2.8)),
    }
    for stock_key, ((cc_rms_max, cc_de_max), (sf_rms_max, sf_de_max)) in gates.items():
        pipe = E6Pipeline.from_stock(stock_key, upsampler="arctic2026")
        audit = measure_spectral_upsampling_ground_truth(
            pipe.stock,
            pipe.spectral_tables,
            pipe.lightbox_tables,
            pipe.calibrated_crystals,
            patch_px=24,
            samples_per_pixel=4,
            seed=20261215,
        )
        assert audit.upsampler_id == "arctic2026beta04"
        assert audit.colorchecker_24.rms_stop_err < cc_rms_max
        assert audit.colorchecker_24.pipeline_mean_delta_e2000 < cc_de_max
        assert audit.skin_foliage_heldout.rms_stop_err < sf_rms_max
        assert audit.skin_foliage_heldout.pipeline_mean_delta_e2000 < sf_de_max


def test_stage1_ground_truth_athanor2027_accuracy_gates() -> None:
    """Lock Stage 1 ground-truth stop-error and pipeline dE2000 ceilings for athanor2027."""
    gates = {
        "provia_100f": ((0.095, 1.4), (0.12, 2.6)),
        "velvia_50": ((0.14, 2.3), (0.15, 3.8)),
    }
    for stock_key, ((cc_rms_max, cc_de_max), (sf_rms_max, sf_de_max)) in gates.items():
        pipe = E6Pipeline.from_stock(stock_key, upsampler="athanor")
        audit = measure_spectral_upsampling_ground_truth(
            pipe.stock,
            pipe.spectral_tables,
            pipe.lightbox_tables,
            pipe.calibrated_crystals,
            patch_px=24,
            samples_per_pixel=4,
            seed=20261215,
        )
        assert audit.upsampler_id == "athanor2027"
        assert audit.colorchecker_24.rms_stop_err < cc_rms_max
        assert audit.colorchecker_24.pipeline_mean_delta_e2000 < cc_de_max
        assert audit.skin_foliage_heldout.rms_stop_err < sf_rms_max
        assert audit.skin_foliage_heldout.pipeline_mean_delta_e2000 < sf_de_max


def test_remote_specs_point_to_pinned_mirror_repo() -> None:
    """Verify every built-in LUT spec points to a pinned commit in the mirror repo."""
    assert {"arctic2026beta04", "athanor2027"} <= set(REMOTE_SPECTRAL_LUTS)
    mirror_prefix = "https://raw.githubusercontent.com/ManuelFreytag/filmsim-spectral-luts/"

    for spec in REMOTE_SPECTRAL_LUTS.values():
        assert spec.toml_filename in spec.files
        for filename, sha256 in spec.files.items():
            url = spec.asset_url(filename)
            assert url.startswith(mirror_prefix)
            rel = url.removeprefix(mirror_prefix)
            commit_sha, rest = rel.split("/", 1)
            assert len(commit_sha) == 40
            int(commit_sha, 16)
            assert rest == f"{spec.identifier}/{filename}"
            assert len(sha256) == 64
            int(sha256, 16)


def test_remote_download_verification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify single-URL mirror download, SHA-256 verification, and error handling."""

    class _FakeResponse:
        """Minimal context-manager HTTP response returning fixed bytes."""

        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def read(self) -> bytes:
            """Return the mock payload bytes."""
            return self._payload

        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    toml_bytes = b'identifier = "mock_lut"\n'
    npy_bytes = b"mock-npy-payload"
    lic_bytes = b"CC BY-SA 4.0 mock license"

    def _sha(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    mock_spec = RemoteSpectralLUTSpec(
        identifier="mock_lut",
        toml_filename="mock_lut.toml",
        files={
            "mock_lut.toml": _sha(toml_bytes),
            "mock_lut.npy": _sha(npy_bytes),
            "LICENSE-DATA.md": _sha(lic_bytes),
        },
    )
    monkeypatch.setitem(REMOTE_SPECTRAL_LUTS, "mock_lut", mock_spec)

    # 1. Happy path downloads and verifies SHA-256 for every file in the bundle
    payloads = {
        mock_spec.asset_url("mock_lut.toml"): toml_bytes,
        mock_spec.asset_url("mock_lut.npy"): npy_bytes,
        mock_spec.asset_url("LICENSE-DATA.md"): lic_bytes,
    }

    def _fake_urlopen_ok(url: str, timeout: int = 30) -> _FakeResponse:
        return _FakeResponse(payloads[url])

    monkeypatch.setattr("src.physics.spectral_luts.urllib.request.urlopen", _fake_urlopen_ok)
    toml_path = ensure_spectral_lut_cached("mock_lut", cache_dir=tmp_path / "ok")
    assert toml_path.read_bytes() == toml_bytes
    assert (toml_path.parent / "mock_lut.npy").read_bytes() == npy_bytes
    assert (toml_path.parent / "LICENSE-DATA.md").read_bytes() == lic_bytes

    # 2. Network error raises RuntimeError naming the URL
    def _fake_urlopen_net_fail(url: str, timeout: int = 30) -> _FakeResponse:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("src.physics.spectral_luts.urllib.request.urlopen", _fake_urlopen_net_fail)
    toml_url = mock_spec.asset_url("mock_lut.toml")
    with pytest.raises(RuntimeError, match=toml_url):
        _ensure_asset(
            toml_url,
            mock_spec.files["mock_lut.toml"],
            tmp_path / "net_fail" / "mock_lut.toml",
        )

    # 3. SHA-256 mismatch raises ValueError and does not write corrupted bytes to disk
    def _fake_urlopen_bad_hash(url: str, timeout: int = 30) -> _FakeResponse:
        return _FakeResponse(b"tampered-bytes")

    monkeypatch.setattr("src.physics.spectral_luts.urllib.request.urlopen", _fake_urlopen_bad_hash)
    bad_path = tmp_path / "bad_hash" / "mock_lut.toml"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _ensure_asset(toml_url, mock_spec.files["mock_lut.toml"], bad_path)
    assert not bad_path.exists()


def test_cli_upsampler_flag_parsing_and_benchmark_report(tmp_path: Path) -> None:
    """Verify --upsampler CLI flag parses across subcommands and populates benchmark JSON/MD."""
    parser = build_parser()
    custom_toml = str(tmp_path / "custom.toml")
    for cmd, expected in (
        (["develop", "samples/", "--upsampler", custom_toml], custom_toml),
        (["test-target", "--upsampler", "arctic2026"], "arctic2026"),
        (["develop", "samples/", "--upsampler", "athanor"], "athanor"),
        (["benchmark", "--upsampler", custom_toml, "--fast"], custom_toml),
    ):
        parsed = parser.parse_args(cmd)
        assert parsed.upsampler == expected

    rc = cli_main(
        [
            "benchmark",
            "--stock",
            "provia_100f",
            "--fast",
            "--upsampler",
            "arctic2026",
            "--out",
            str(tmp_path),
        ]
    )
    assert rc == 0
    md_text = (tmp_path / "sensitometry_report.md").read_text(encoding="utf-8")
    assert "arctic2026beta04" in md_text
    assert "Stage 1 Spectral Upsampling Ground Truth" in md_text
    assert "PMC Skin & Foliage (8)" in md_text
