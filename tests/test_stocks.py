"""Unit tests for multi-process FilmStock schema normalization and ProcessProfile."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.utils.stocks import get_process_profile, load_stock


def test_process_profiles_e6_and_c41() -> None:
    """E-6 and C-41 resolve to distinct declarative ProcessProfile specifications."""
    e6 = get_process_profile("E-6")
    assert e6.process_id == "E-6"
    assert not e6.is_negative
    assert e6.default_densitometry == "status_a"
    assert e6.push_contrast_slope == pytest.approx(0.45)

    c41 = get_process_profile("c41")
    assert c41.process_id == "C-41"
    assert c41.is_negative
    assert c41.default_densitometry == "status_m"
    assert c41.push_contrast_slope == pytest.approx(0.22)
    assert c41.default_hd_log10_h_bounds == (-3.0, 2.5)

    with pytest.raises(ValueError, match="Unknown film process"):
        get_process_profile("ECN-99")


def test_legacy_e6_stock_normalizes_3channel_tuples() -> None:
    """Existing E-6 YAML files load unchanged and populate canonical 3-channel tuples."""
    stock = load_stock("provia_100f")
    assert not stock.is_negative
    assert not stock.has_fourth_layer
    assert stock.taking_illuminant == "D55"
    assert stock.neutral_axis_mode == "full_ramp"
    assert stock.d_max_rgb == (stock.d_max_target, stock.d_max_target, stock.d_max_target)
    assert len(stock.crystals.sublayers_rgb) == 3
    assert stock.crystals.sublayers_rgb[0] == stock.crystals.sublayers
    assert stock.crystals.midgray_density_target_rgb == (
        stock.crystals.midgray_density_target,
        stock.crystals.midgray_density_target,
        stock.crystals.midgray_density_target,
    )
    assert stock.net_dmax == pytest.approx(stock.d_max_target - stock.mean_d_min)


def test_synthetic_c41_yaml_with_4th_layer_and_colored_mask(tmp_path: Path) -> None:
    """C-41 YAML loads 4th cyan layer, colored coupler mask, per-channel H&D, and scanner."""
    base_yaml = Path("src/stocks/provia_100f.yaml")
    data = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))

    data["name"] = "Synthetic C-41 400T"
    data["code"] = "SYN400"
    data["process"] = "C-41"
    data["taking_illuminant"] = "3200K"
    data["neutral_axis_mode"] = "midgray_anchored"

    # Add 4th cyan-sensitive layer
    data["spectral_sensitivity"]["cyan_4th"] = {
        "log10_sensitivity": data["spectral_sensitivity"]["green"]["log10_sensitivity"]
    }

    # Orange mask D_min (high blue, mid green, low red) + per-channel D_max + colored coupler mask
    d_min = [0.85 if wl <= 480 else (0.55 if wl <= 580 else 0.20) for wl in range(380, 740, 10)]
    data["spectral_dyes"]["d_min_spectrum"] = d_min
    data["spectral_dyes"]["d_max_rgb"] = {"red": 2.10, "green": 2.50, "blue": 2.80}
    data["spectral_dyes"]["colored_coupler_mask"] = {
        "cyan_coupler": {
            "peak_density": 0.30,
            "optical_density": [0.1 if wl > 560 else 1.0 for wl in range(380, 740, 10)],
        },
        "magenta_coupler": {
            "peak_density": 0.35,
            "optical_density": [1.0 if wl <= 480 else 0.05 for wl in range(380, 740, 10)],
        },
    }

    # 4th-layer optics & DIR weights
    data["optics"]["mtf_sigma_um"]["cyan_4th"] = 4.1
    data["optics"]["halation"]["radius_um"] = [350.0, 160.0, 60.0, 220.0]
    data["optics"]["halation"]["strength"] = [0.18, 0.05, 0.002, 0.08]
    data["chemistry"]["cyan_4th_dir_weights"] = [0.65, 0.25, 0.0]
    data["chemistry"]["push_contrast_slope"] = 0.20

    # Per-channel sublayers & mid-gray target
    data["crystals"]["midgray_density_target_rgb"] = [0.60, 0.65, 0.70]
    data["crystals"]["sublayers_rgb"] = {
        "red": data["crystals"]["sublayers"],
        "green": data["crystals"]["sublayers"],
        "blue": data["crystals"]["sublayers"],
    }
    data["scanner"] = {
        "gamma_expansion": 2.30,
        "highlight_shoulder_od": 0.04,
        "shadow_toe_dmax": 2.70,
    }

    yaml_path = tmp_path / "syn_c41.yaml"
    yaml_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    stock = load_stock(yaml_path)
    assert stock.is_negative
    assert stock.has_fourth_layer
    assert stock.taking_illuminant == "3200K"
    assert stock.neutral_axis_mode == "midgray_anchored"
    assert stock.d_min_rgb == pytest.approx((0.20, 0.55, 0.85))
    assert stock.d_max_rgb == pytest.approx((2.10, 2.50, 2.80))
    assert stock.net_dmax_rgb == pytest.approx((1.90, 1.95, 1.95))
    assert stock.colored_coupler_mask is not None
    assert stock.colored_coupler_mask.cyan_coupler is not None
    assert stock.colored_coupler_mask.cyan_coupler.peak_density == pytest.approx(0.30)
    assert stock.optics.mtf_sigma_cyan_4th_um == pytest.approx(4.1)
    assert stock.optics.halation_radius_cyan_4th_um == pytest.approx(220.0)
    assert stock.chemistry.cyan_4th_dir_weights == (0.65, 0.25, 0.0)
    assert stock.chemistry.push_contrast_slope == pytest.approx(0.20)
    assert stock.crystals.midgray_density_target_rgb == pytest.approx((0.60, 0.65, 0.70))
    assert stock.scanner is not None
    assert stock.scanner.gamma_expansion == pytest.approx(2.30)
