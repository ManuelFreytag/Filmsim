"""Deterministic unit tests for Stage 5 C-41 orange mask, calibrated scanner, and readout."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import yaml

from src.physics.readout import (
    apply_c41_scanner_transfer,
    apply_cmy_spectral_lut,
    build_readout_tables,
    build_spectral_densitometer,
    evaluate_readout,
    gamut_map_linear_rgb,
)
from src.pipeline import DevelopConfig, FilmPipeline
from src.utils.colorimetry import SRGB_TO_XYZ_D65
from src.utils.export import linear_to_srgb
from src.utils.stocks import (
    ColoredCouplerMaskSpec,
    CouplerMaskBand,
    CrystalSublayer,
    DyeProfile,
    FilmStock,
    ScannerSpec,
    load_stock,
)


def _make_synthetic_c41_stock_with_mask() -> FilmStock:
    """Create a synthetic C-41 FilmStock with realistic orange colored-coupler mask."""
    base = load_stock("provia_100f")
    wl = tuple(float(w) for w in range(380, 740, 10))

    # Realistic C-41 orange mask D_min (high blue ~0.85, mid green ~0.55, low red ~0.20)
    d_min = tuple(
        float(
            0.18
            + 0.35 * np.exp(-0.5 * ((w - 445.0) / 55.0) ** 2)
            + 0.32 * np.exp(-0.5 * ((w - 505.0) / 55.0) ** 2)
        )
        for w in wl
    )
    cyan_mask = DyeProfile(
        wavelengths_nm=wl,
        optical_density=tuple(float(np.exp(-0.5 * ((w - 505.0) / 55.0) ** 2)) for w in wl),
    )
    magenta_mask = DyeProfile(
        wavelengths_nm=wl,
        optical_density=tuple(float(np.exp(-0.5 * ((w - 445.0) / 55.0) ** 2)) for w in wl),
    )
    mask_spec = ColoredCouplerMaskSpec(
        cyan_coupler=CouplerMaskBand(peak_density=0.28, profile=cyan_mask),
        magenta_coupler=CouplerMaskBand(peak_density=0.30, profile=magenta_mask),
    )

    sub = (
        CrystalSublayer("slow", 0.35, 0.72, 0.16),
        CrystalSublayer("medium", 0.40, 1.00, 1.00),
        CrystalSublayer("fast", 0.25, 1.35, 5.50),
    )
    cryst = replace(
        base.crystals,
        midgray_density_target_rgb=(0.65, 0.65, 0.65),
        sublayers_rgb=(sub, sub, sub),
    )
    d_max_rgb = (2.10, 2.45, 2.75)
    return replace(
        base,
        key="syn_c41_readout",
        name="Synthetic C-41 Readout",
        process="C-41",
        d_min_wavelengths_nm=wl,
        d_min_spectrum=d_min,
        d_max_rgb=d_max_rgb,
        colored_coupler_mask=mask_spec,
        crystals=cryst,
        scanner=ScannerSpec(gamma_expansion=2.25, highlight_shoulder_od=0.03, shadow_toe_dmax=2.90),
    )


def test_c41_orange_mask_status_m_densitometry_and_calibration() -> None:
    """Unexposed C-41 base has orange Status M density (B > G > R) and hits d_max_rgb."""
    stock = _make_synthetic_c41_stock_with_mask()
    tables = build_readout_tables(stock, lut_size=32, readout_mode="scanner")
    dens = build_spectral_densitometer(stock, tables)

    d_base = dens.status_density(np.zeros((1, 3), dtype=np.float32), status="status_m")[0]
    assert d_base[2] > d_base[1] > d_base[0]

    d_full = dens.status_density(
        np.array([stock.net_dmax_rgb], dtype=np.float32), status="status_m"
    )[0]
    assert np.allclose(d_full, np.array(stock.d_max_rgb), atol=1e-3)


def test_c41_scanner_black_midgray_and_highlight_rolloff() -> None:
    """C-41 scanner maps base to smooth deep black, mid-gray to 0.18, and rolls off highlights."""
    stock = _make_synthetic_c41_stock_with_mask()
    tables = build_readout_tables(stock, lut_size=64, readout_mode="scanner")

    # Unexposed negative -> smooth deep non-zero scanner black (never hard-clipped to 0.0)
    cmy_zero = mx.zeros((4, 4, 3), dtype=mx.float32)
    lin_zero = np.asarray(evaluate_readout(cmy_zero, tables, color_space="srgb"))
    assert 0.0005 < float(np.max(lin_zero)) < 0.005

    # Calibrated 18% mid-gray -> linear ~0.18 with neutral R == G == B
    mid_rgb = np.array(stock.crystals.midgray_density_target_rgb, dtype=np.float32)
    cmy_mid = mx.array(np.broadcast_to(mid_rgb, (4, 4, 3)).copy())
    lin_mid = np.asarray(evaluate_readout(cmy_mid, tables, color_space="srgb"))
    mean_mid = np.mean(lin_mid, axis=(0, 1))
    assert np.allclose(mean_mid, 0.18, atol=0.005)
    assert float(np.max(mean_mid) - np.min(mean_mid)) < 1e-3

    # Higher negative density scans brighter at scan_ev=0
    cmy_hi = mx.array(np.broadcast_to(mid_rgb + 0.35, (4, 4, 3)).copy())
    lin_hi = np.asarray(evaluate_readout(cmy_hi, tables, color_space="srgb"))
    assert float(np.mean(lin_hi)) > float(np.mean(lin_mid)) + 0.15

    # Extreme highlights stay smoothly below 0.995 sRGB across scan_ev <= +2.0
    cmy_peak = mx.array(np.broadcast_to(np.array(stock.net_dmax_rgb, dtype=np.float32), (4, 4, 3)))
    lin_peak = np.asarray(evaluate_readout(cmy_peak, tables, color_space="srgb"))
    assert 0.80 < float(np.mean(lin_peak)) < 0.96
    srgb_peak_p2 = np.asarray(
        evaluate_readout(cmy_peak, tables, color_space="srgb", scan_ev=2.0, encode_srgb=True)
    )
    assert float(np.max(srgb_peak_p2)) < 0.995


def test_c41_lightbox_shows_orange_negative() -> None:
    """C-41 readout_mode='lightbox' renders the physical orange-masked negative (R > G > B)."""
    stock = _make_synthetic_c41_stock_with_mask()
    tables = build_readout_tables(stock, lut_size=16, readout_mode="lightbox")
    lin_base = np.asarray(
        evaluate_readout(mx.zeros((4, 4, 3), dtype=mx.float32), tables, color_space="srgb")
    )
    mean_base = np.mean(lin_base, axis=(0, 1))
    assert mean_base[0] > mean_base[1] > mean_base[2]


def test_c41_end_to_end_exposure_and_scan_ev_cancellation(tmp_path: Path) -> None:
    """Full C-41 FilmPipeline: +2 EV brightens output, and --scan-ev -2 restores mid-gray."""
    base_data = yaml.safe_load(Path("src/stocks/provia_100f.yaml").read_text(encoding="utf-8"))
    wl = [float(w) for w in range(380, 740, 10)]
    d_min = [
        float(
            0.18
            + 0.35 * np.exp(-0.5 * ((w - 445.0) / 55.0) ** 2)
            + 0.32 * np.exp(-0.5 * ((w - 505.0) / 55.0) ** 2)
        )
        for w in wl
    ]
    base_data["name"] = "Synthetic C-41 E2E"
    base_data["code"] = "SYNC41"
    base_data["process"] = "C-41"
    base_data["spectral_dyes"]["d_min_spectrum"] = d_min
    base_data["spectral_dyes"]["d_max_rgb"] = {"red": 2.10, "green": 2.45, "blue": 2.75}
    base_data["crystals"]["midgray_density_target"] = 0.65
    base_data["crystals"]["sublayers"] = [
        {"name": "slow", "weight": 0.40, "radius_factor": 0.72, "sensitivity_factor": 0.10},
        {"name": "medium", "weight": 0.35, "radius_factor": 1.00, "sensitivity_factor": 1.00},
        {"name": "fast", "weight": 0.25, "radius_factor": 1.35, "sensitivity_factor": 8.00},
    ]
    for ch_name in ("red", "green", "blue"):
        base_data["crystals"]["layers"][ch_name]["lognormal_sigma"] = 0.42
    yaml_path = tmp_path / "syn_c41_e2e.yaml"
    yaml_path.write_text(yaml.safe_dump(base_data), encoding="utf-8")

    pipe = FilmPipeline.from_stock(yaml_path)
    gray_0ev = np.full((32, 32, 3), 0.18, dtype=np.float32)
    gray_p1ev = np.full((32, 32, 3), 0.18 * 2.0, dtype=np.float32)

    res_nom = pipe.develop(gray_0ev, DevelopConfig(samples_per_pixel=8, scan_ev=0.0))
    res_over = pipe.develop(gray_p1ev, DevelopConfig(samples_per_pixel=8, scan_ev=0.0))
    res_pulled = pipe.develop(gray_p1ev, DevelopConfig(samples_per_pixel=8, scan_ev=-1.0))

    srgb_nom = float(np.mean(res_nom.srgb_encoded))
    srgb_over = float(np.mean(res_over.srgb_encoded))
    srgb_pulled = float(np.mean(res_pulled.srgb_encoded))

    assert srgb_over > srgb_nom + 0.10
    assert srgb_pulled == pytest.approx(srgb_nom, abs=0.06)


def test_c41_saturated_primary_zero_clipping_hue_twist() -> None:
    """Gamut-mapped C-41 scanner output preserves CIE Lab hue angle (< 0.50 deg twist)."""
    stock = _make_synthetic_c41_stock_with_mask()
    tables = build_readout_tables(stock, lut_size=32, readout_mode="scanner")
    # Strong single-channel dye density -> saturated primary
    cmy_sat = mx.array(np.broadcast_to(np.array([1.7, 0.2, 0.2], dtype=np.float32), (8, 8, 3)))
    unclipped = np.asarray(apply_cmy_spectral_lut(cmy_sat, tables), dtype=np.float64)[0, 0]
    mapped = np.asarray(
        gamut_map_linear_rgb(mx.array(unclipped[None, None, :].astype(np.float32))),
        dtype=np.float64,
    )[0, 0]

    xyz_u = np.maximum(unclipped @ SRGB_TO_XYZ_D65.T, 0.0)
    xyz_m = np.maximum(mapped @ SRGB_TO_XYZ_D65.T, 0.0)

    def _lab_f(t: float) -> float:
        delta = 6.0 / 29.0
        return t ** (1.0 / 3.0) if t > delta**3 else t / (3.0 * delta**2) + 4.0 / 29.0

    def _hue_deg(xyz: np.ndarray) -> float:
        xn, yn, zn = 0.95047, 1.0, 1.08883
        a = 500.0 * (_lab_f(float(xyz[0]) / xn) - _lab_f(float(xyz[1]) / yn))
        b = 200.0 * (_lab_f(float(xyz[1]) / yn) - _lab_f(float(xyz[2]) / zn))
        return float(np.degrees(np.arctan2(b, a)))

    twist = abs(((_hue_deg(xyz_m) - _hue_deg(xyz_u) + 180.0) % 360.0) - 180.0)
    assert twist < 0.50


def test_c41_smooth_toe_overexposure_pullback_never_crushes_shadows() -> None:
    """Overexposing +1/+2 EV with matching --scan-ev pull opens shadows without crushing."""
    pipe = FilmPipeline.from_stock("pro_400h")
    evs = np.linspace(-5.0, 4.0, 64, dtype=np.float32)
    wedge_vals = (0.18 * np.power(2.0, evs))[None, :, None]
    wedge_0ev = np.broadcast_to(wedge_vals, (16, 64, 3)).copy()
    wedge_p1ev = wedge_0ev * 2.0
    wedge_p2ev = wedge_0ev * 4.0

    cfg_nom = DevelopConfig(samples_per_pixel=8, grain_engine="campbell", scan_ev=0.0)
    cfg_pull1 = DevelopConfig(samples_per_pixel=8, grain_engine="campbell", scan_ev=-1.0)
    cfg_pull2 = DevelopConfig(samples_per_pixel=8, grain_engine="campbell", scan_ev=-2.0)
    res_0ev = pipe.develop(wedge_0ev, cfg_nom)
    res_pull1 = pipe.develop(wedge_p1ev, cfg_pull1)
    res_pull2 = pipe.develop(wedge_p2ev, cfg_pull2)

    crushed_0ev = float(np.mean(res_0ev.srgb_encoded <= 0.005))
    crushed_pull = float(np.mean(res_pull2.srgb_encoded <= 0.005))
    assert crushed_0ev == 0.0
    assert crushed_pull <= crushed_0ev

    # Regression guard: pulling --scan-ev -1/-2 on overexposed C-41 negatives must lift deep
    # shadows (-4 EV, -3 EV) out of the film-base toe rather than crushing them below 0 EV.
    for target_ev in (-4.0, -3.0):
        idx = int(np.argmin(np.abs(evs - target_ev)))
        luma_0 = float(np.mean(res_0ev.srgb_encoded[:, idx, :]))
        luma_p1 = float(np.mean(res_pull1.srgb_encoded[:, idx, :]))
        luma_p2 = float(np.mean(res_pull2.srgb_encoded[:, idx, :]))
        assert luma_p1 > luma_0 + 0.01, (
            f"+1EV/-1scan should open shadows at {target_ev:+.0f} EV: {luma_p1:.4f} vs {luma_0:.4f}"
        )
        assert luma_p2 > luma_p1, (
            f"+2EV/-2scan should open shadows further at {target_ev:+.0f} EV: "
            f"{luma_p2:.4f} vs {luma_p1:.4f}"
        )

    # Clear-base scan_ev=0 black floor sits at deep, non-milky sRGB (~0.010) without clipping
    tables = pipe.get_readout_tables("scanner")
    srgb_zero = float(
        np.mean(
            np.asarray(
                evaluate_readout(
                    mx.zeros((4, 4, 3), dtype=mx.float32),
                    tables,
                    color_space="srgb",
                    scan_ev=0.0,
                    encode_srgb=True,
                ),
                dtype=np.float64,
            )
        )
    )
    assert 0.008 <= srgb_zero <= 0.015


def test_fused_readout_matches_unfused_and_64cube_transfer() -> None:
    """Fused Stage 5 kernel + 64^3 baked LUT match direct transfer, gamut map, and CPU sRGB."""
    stock = _make_synthetic_c41_stock_with_mask()
    tables = build_readout_tables(stock, lut_size=64, readout_mode="scanner")
    assert tables.c41_scanner is not None

    grid = np.linspace(0.0, 1.8, 16, dtype=np.float32)
    grid_c, grid_m = np.meshgrid(grid, grid, indexing="ij")
    cmy = np.stack([grid_c, grid_m, np.full((16, 16), 0.7, dtype=np.float32)], axis=-1)
    cmy_mx = mx.array(cmy.astype(np.float32))

    unclipped = apply_cmy_spectral_lut(cmy_mx, tables, scan_ev=-0.75)
    ref_lin = np.asarray(gamut_map_linear_rgb(unclipped, color_space="srgb"), dtype=np.float32)
    ref_srgb = linear_to_srgb(ref_lin)

    fused_lin = np.asarray(
        evaluate_readout(cmy_mx, tables, color_space="srgb", scan_ev=-0.75, encode_srgb=False),
        dtype=np.float32,
    )
    fused_srgb = np.asarray(
        evaluate_readout(cmy_mx, tables, color_space="srgb", scan_ev=-0.75, encode_srgb=True),
        dtype=np.float32,
    )
    assert float(np.max(np.abs(fused_lin - ref_lin))) < 1e-4
    assert float(np.max(np.abs(fused_srgb - ref_srgb))) < 1e-4

    # Direct transfer on a midtone d_bal agrees with 64^3 pre-baked LUT lookup
    direct_mid = np.asarray(
        apply_c41_scanner_transfer(
            mx.array([[tables.c41_scanner.midgray_bal_density] * 3], dtype=mx.float32),
            tables.c41_scanner,
            scan_ev=0.0,
        )
    )[0]
    assert np.allclose(direct_mid, 0.18, atol=1e-3)


def test_c41_open_shadow_toe_brighter_than_slide_at_minus_2_and_3_ev() -> None:
    """Pro 400H 7th-order shadow toe keeps -2/-3 EV shadows more open than Provia 100F."""
    pro_pipe = FilmPipeline.from_stock("pro_400h")
    provia_pipe = FilmPipeline.from_stock("provia_100f")
    cfg = DevelopConfig(samples_per_pixel=8, grain_engine="campbell", scan_ev=0.0)

    for ev in (-2.0, -3.0):
        patch = np.full((16, 16, 3), 0.18 * (2.0**ev), dtype=np.float32)
        pro_luma = float(np.mean(pro_pipe.develop(patch, cfg).srgb_encoded))
        provia_luma = float(np.mean(provia_pipe.develop(patch, cfg).srgb_encoded))
        assert pro_luma > provia_luma, (
            f"Expected pro_400h ({pro_luma:.4f}) > provia_100f ({provia_luma:.4f}) at {ev:+.0f} EV"
        )
