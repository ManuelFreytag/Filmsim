"""JSON, Markdown, and pure-SVG report writers for sensitometry benchmark runs."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

from src.benchmark.gates import evaluate_benchmark_gates
from src.benchmark.specs import (
    BenchmarkSuiteReport,
    ReferenceSpecs,
    load_reference_specs,
)
from src.utils.stocks import get_process_profile

_TEMPLATES_DIR = Path(__file__).with_name("templates")
_MD_TEMPLATE = Environment(
    loader=FileSystemLoader(_TEMPLATES_DIR),
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
    autoescape=False,
).get_template("sensitometry_report.md.j2")
_SVG_TEMPLATE = Environment(
    loader=FileSystemLoader(_TEMPLATES_DIR),
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
    autoescape=True,
).get_template("multi_panel_chart.svg.j2")

_SVG_PANEL_W = 460
_SVG_PANEL_H = 370
_SVG_GAP = 20
_SVG_PAD_L, _SVG_PAD_R, _SVG_PAD_T, _SVG_PAD_B = 58, 24, 48, 52
_SVG_PLOT_W = _SVG_PANEL_W - _SVG_PAD_L - _SVG_PAD_R
_SVG_PLOT_H = _SVG_PANEL_H - _SVG_PAD_T - _SVG_PAD_B

_DENSITOMETRY_LABELS: dict[str, str] = {
    "status_a": "Status A",
    "status_m": "Status M",
    "visual": "Visual",
}


def format_markdown_report(
    suite: BenchmarkSuiteReport,
    specs: ReferenceSpecs | None = None,
) -> str:
    """Render the Markdown benchmark report from `templates/sensitometry_report.md.j2`."""
    ref_specs = specs if specs is not None else load_reference_specs()
    gates = suite.gates if suite.gates else evaluate_benchmark_gates(suite, specs=ref_specs)
    n_pass = sum(g.status == "PASS" for g in gates)
    n_fail = sum(g.status == "FAIL" for g in gates)
    n_skip = sum(g.status == "SKIP" for g in gates)

    rendered = _MD_TEMPLATE.render(
        suite=suite,
        datasheets=ref_specs.datasheets,
        gates=gates,
        n_pass=n_pass,
        n_fail=n_fail,
        n_skip=n_skip,
        gates_passed=n_fail == 0,
        densitometry_labels=_DENSITOMETRY_LABELS,
    )
    return re.sub(r"\n{3,}", "\n\n", rendered).rstrip() + "\n"


def _format_log_h_tick(tick: float) -> str:
    """Format a relative `log10 H` axis tick label (`0` anchored to 18% middle gray)."""
    if abs(tick) < 1e-9:
        return "0 (18%)"
    if abs(tick - round(tick)) < 1e-6:
        return f"{tick:+.0f}"
    return f"{tick:+.1f}"


def _polyline_points(
    *,
    xs: Sequence[float],
    ys: Sequence[float],
    map_x: Callable[[float], float],
    map_y: Callable[[float], float],
) -> str:
    """Format parallel data arrays into an SVG polyline `points` attribute."""
    return " ".join(f"{map_x(x):.1f},{map_y(y):.1f}" for x, y in zip(xs, ys, strict=True))


def _render_chart_svg(panels: list[dict[str, Any]]) -> str:
    """Render one or more chart panels using `templates/multi_panel_chart.svg.j2`."""
    n_panels = max(1, len(panels))
    total_w = n_panels * _SVG_PANEL_W + (n_panels - 1) * _SVG_GAP
    total_h = _SVG_PANEL_H + 26
    return _SVG_TEMPLATE.render(
        panels=panels,
        total_w=total_w,
        total_h=total_h,
        panel_w=_SVG_PANEL_W,
        plot_w=_SVG_PLOT_W,
        plot_h=_SVG_PLOT_H,
    )


def render_hd_curves_svg(suite: BenchmarkSuiteReport) -> str:
    """Generate a lightweight pure-SVG side-by-side H&D characteristic curve chart."""
    all_log_h = [v for r in suite.stocks for v in r.hd.log10_h]
    if all_log_h:
        x_min, x_max = min(all_log_h), max(all_log_h)
        if x_max <= x_min:
            x_min, x_max = x_min - 1.0, x_max + 1.0
    else:
        x_min, x_max = -3.0, 1.5
    x_tick_vals = [
        float(t) for t in range(math.ceil(x_min - 1e-9), math.floor(x_max + 1e-9) + 1)
    ] or [x_min, x_max]
    y_min, y_max = 0.0, 4.0

    panels: list[dict[str, Any]] = []
    for idx, report in enumerate(suite.stocks):
        origin_x = idx * (_SVG_PANEL_W + _SVG_GAP)
        px0, py0 = origin_x + _SVG_PAD_L, _SVG_PAD_T

        def map_x(val: float, base_x: int = px0) -> float:
            return base_x + ((val - x_min) / (x_max - x_min)) * _SVG_PLOT_W

        def map_y(val: float, base_y: int = py0) -> float:
            clamped = max(y_min, min(y_max, val))
            return base_y + (1.0 - (clamped - y_min) / (y_max - y_min)) * _SVG_PLOT_H

        x_ticks = [
            {
                "x": map_x(tick),
                "stroke": "#9ca3af" if abs(tick) < 1e-9 else "#e5e7eb",
                "dash": "3,3" if abs(tick) < 1e-9 else "",
                "label": _format_log_h_tick(tick),
            }
            for tick in x_tick_vals
        ]
        y_ticks = [
            {
                "y": map_y(tick),
                "label": f"{tick:.1f}" if int(round(tick * 2)) % 2 == 0 else "",
            }
            for tick in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
        ]

        series: list[dict[str, Any]] = [
            {
                "color": color,
                "width": width,
                "dash": dash,
                "opacity": "",
                "points": _polyline_points(xs=report.hd.log10_h, ys=vals, map_x=map_x, map_y=map_y),
            }
            for vals, color, width, dash in (
                (report.hd.density_c, "#dc2626", "1.6", ""),
                (report.hd.density_m, "#16a34a", "1.6", ""),
                (report.hd.density_y, "#2563eb", "1.6", ""),
                (report.hd.density_visual, "#111827", "2.0", "5,3"),
            )
        ]
        legend_items = [
            {"color": "#dc2626", "label": "Cyan (R layer)", "dash": ""},
            {"color": "#16a34a", "label": "Magenta (G layer)", "dash": ""},
            {"color": "#2563eb", "label": "Yellow (B layer)", "dash": ""},
            {"color": "#111827", "label": "Visual (V)", "dash": "4,2"},
        ]
        legend_w = 112

        if report.hd.datasheet_fit is not None:
            fit = report.hd.datasheet_fit
            for ch_vals, color in zip(
                fit.datasheet_density_rgb, ("#dc2626", "#16a34a", "#2563eb"), strict=True
            ):
                pts = [
                    (lh - fit.midgray_log10_h, d)
                    for lh, d in zip(fit.datasheet_log10_h, ch_vals, strict=True)
                    if x_min - 1e-9 <= (lh - fit.midgray_log10_h) <= x_max + 1e-9
                ]
                if len(pts) >= 2:
                    series.append(
                        {
                            "color": color,
                            "width": "1.2",
                            "dash": "2,3",
                            "opacity": "0.75",
                            "points": _polyline_points(
                                xs=[p[0] for p in pts],
                                ys=[p[1] for p in pts],
                                map_x=map_x,
                                map_y=map_y,
                            ),
                        }
                    )
            legend_items.append({"color": "#4b5563", "label": "Datasheet (dotted)", "dash": "2,3"})
            legend_w = 122

        profile = get_process_profile(report.process)
        mean_dmax_dens = sum(report.hd.d_max_cmy) / 3.0
        if profile.is_negative:
            band_hi = map_y(max(report.hd.d_max_visual - 0.15, report.hd.d_min_visual + 0.30))
            band_lo = map_y(report.hd.d_min_visual + 0.15)
        else:
            band_hi, band_lo = map_y(2.5), map_y(0.3)
        dens_label = _DENSITOMETRY_LABELS.get(report.hd.densitometry_mode, "Status A")
        panels.append(
            {
                "ox": origin_x,
                "px0": px0,
                "py0": py0,
                "title": f"{report.stock_name} ({report.stock_code})",
                "subtitle": (
                    f"Dmin={report.hd.d_min_visual:.2f} | "
                    f"Dmax({dens_label})={mean_dmax_dens:.2f} (target {report.d_max_target:.2f}) | "
                    f"gamma={report.hd.gamma_midscale:.2f} | "
                    f"Lat={report.hd.exposure_latitude_stops:.2f} EV"
                ),
                "x_label": "Relative Exposure (log10 H, 0 = 18% gray)",
                "y_label": "Optical Density (D)",
                "band": {
                    "x": px0,
                    "y": band_hi,
                    "width": _SVG_PLOT_W,
                    "height": max(0.0, band_lo - band_hi),
                    "fill": "#f3f4f6",
                    "opacity": "0.6",
                },
                "x_ticks": x_ticks,
                "y_ticks": y_ticks,
                "ref_lines_y": [map_y(report.d_max_target)],
                "series": series,
                "legend": {
                    "x": px0 + _SVG_PLOT_W - legend_w,
                    "y": py0 + 16,
                    "width": legend_w,
                    "entries": legend_items,
                },
            }
        )

    return _render_chart_svg(panels)


def render_mtf_curves_svg(suite: BenchmarkSuiteReport) -> str:
    """Generate a lightweight pure-SVG log-frequency slanted-edge MTF chart (1-120 cy/mm)."""
    log_f_min, log_f_max = math.log10(1.0), math.log10(120.0)
    max_obs = max((max(r.mtf.mtf_visual) for r in suite.stocks), default=1.2)
    y_min, y_max = 0.0, max(1.30, math.ceil(max_obs * 10.0) / 10.0 + 0.05)

    panels: list[dict[str, Any]] = []
    for idx, report in enumerate(suite.stocks):
        origin_x = idx * (_SVG_PANEL_W + _SVG_GAP)
        px0, py0 = origin_x + _SVG_PAD_L, _SVG_PAD_T

        def map_x(freq: float, base_x: int = px0) -> float:
            log_freq = math.log10(max(freq, 1.0))
            return base_x + ((log_freq - log_f_min) / (log_f_max - log_f_min)) * _SVG_PLOT_W

        def map_y(val: float, base_y: int = py0) -> float:
            clamped = max(y_min, min(y_max, val))
            return base_y + (1.0 - (clamped - y_min) / (y_max - y_min)) * _SVG_PLOT_H

        y_ticks = []
        y_val = 0.0
        while y_val <= y_max + 1e-6:
            y_ticks.append({"y": map_y(y_val), "label": f"{int(round(y_val * 100))}%"})
            y_val += 0.2

        x_5, x_15 = map_x(5.0), map_x(15.0)
        panels.append(
            {
                "ox": origin_x,
                "px0": px0,
                "py0": py0,
                "title": f"{report.stock_name} — Slanted-Edge MTF",
                "subtitle": (
                    f"Mackie={report.mtf.mackie_peak_5_15_cymm * 100.0:.1f}% "
                    f"@{report.mtf.mackie_peak_freq_cymm:.0f} "
                    f"({report.mtf.mackie_boost_over_optics_5_15 * 100.0:+.1f}% vs optics) | "
                    f"MTF50={report.mtf.mtf_50_freq_cymm:.1f} cy/mm"
                ),
                "x_label": "Spatial Frequency (cycles/mm, log scale)",
                "y_label": "MTF Response (%)",
                "band": {
                    "x": x_5,
                    "y": py0,
                    "width": x_15 - x_5,
                    "height": _SVG_PLOT_H,
                    "fill": "#fef3c7",
                    "opacity": "0.55",
                },
                "x_ticks": [
                    {"x": map_x(float(f)), "stroke": "#e5e7eb", "dash": "", "label": str(f)}
                    for f in (1, 2, 5, 10, 20, 50, 100, 120)
                ],
                "y_ticks": y_ticks,
                "ref_lines_y": [map_y(0.50), map_y(1.00)],
                "series": [
                    {
                        "color": color,
                        "width": width,
                        "dash": "",
                        "opacity": "",
                        "points": _polyline_points(
                            xs=report.mtf.frequencies_cymm, ys=vals, map_x=map_x, map_y=map_y
                        ),
                    }
                    for vals, color, width in (
                        (report.mtf.mtf_red, "#dc2626", "1.3"),
                        (report.mtf.mtf_green, "#16a34a", "1.3"),
                        (report.mtf.mtf_blue, "#2563eb", "1.3"),
                        (report.mtf.mtf_visual, "#111827", "2.2"),
                    )
                ],
                "legend": {
                    "x": px0 + 12,
                    "y": py0 + _SVG_PLOT_H - 62,
                    "width": 98,
                    "entries": [
                        {"color": "#111827", "label": "Visual MTF", "dash": ""},
                        {"color": "#dc2626", "label": "Red layer", "dash": ""},
                        {"color": "#16a34a", "label": "Green layer", "dash": ""},
                        {"color": "#2563eb", "label": "Blue layer", "dash": ""},
                    ],
                },
            }
        )

    return _render_chart_svg(panels)


def write_benchmark_artifacts(
    suite: BenchmarkSuiteReport,
    output_dir: str | Path,
    specs: ReferenceSpecs | None = None,
) -> list[Path]:
    """Write JSON, Markdown, and SVG H&D / MTF benchmark artifacts to `output_dir`."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "sensitometry_report.json"
    md_path = out_dir / "sensitometry_report.md"
    hd_svg_path = out_dir / "sensitometry_hd_curves.svg"
    mtf_svg_path = out_dir / "sensitometry_mtf_curves.svg"

    json_path.write_text(json.dumps(suite.to_dict(), indent=2) + "\n", encoding="utf-8")
    md_path.write_text(format_markdown_report(suite, specs=specs), encoding="utf-8")
    hd_svg_path.write_text(render_hd_curves_svg(suite), encoding="utf-8")
    mtf_svg_path.write_text(render_mtf_curves_svg(suite), encoding="utf-8")

    return [json_path, md_path, hd_svg_path, mtf_svg_path]
