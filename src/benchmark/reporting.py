"""JSON, Markdown, and pure-SVG report writers for sensitometry benchmark runs."""

from __future__ import annotations

import json
import math
from html import escape
from pathlib import Path

from src.benchmark.specs import (
    BenchmarkSuiteReport,
    ReferenceSpecs,
    load_reference_specs,
)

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
    """Format a human-readable Markdown sensitometry, granularity, MTF, and colorimetry report."""
    ref_specs = specs if specs is not None else load_reference_specs()
    lines: list[str] = [
        "# `filmsim` Quantitative Sensitometry & Physics Benchmark Report",
        "",
        f"- **Generated (UTC):** `{suite.generated_utc}`",
        f"- **Seed:** `{suite.seed}` | **Mode:** `{'fast' if suite.fast_mode else 'full'}` | "
        f"**Upsampler:** `{suite.upsampler}` | "
        f"**Push:** `{suite.push_stops:+.1f} EV` | **Agitation:** `{suite.agitation}`",
        "- **Plots:** `sensitometry_hd_curves.svg`, `sensitometry_mtf_curves.svg`",
        "",
        "## 1. Executive Summary vs. Fujifilm Datasheets",
        "",
        (
            "| Stock | Datasheet | D_min (V) | D_max (V / Target) | Gamma (0.5-2.0) | "
            "Lat (D=0.3..2.5) | ISO 10508 RMS (Meas / Target) | Mackie Peak (5-15 cy/mm) | "
            "MTF50 (cy/mm) | Neutral Spread (sRGB) |"
        ),
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in suite.stocks:
        lines.append(
            f"| **{r.stock_name}** (`{r.stock_key}`) | {r.datasheet_ref} | "
            f"{r.hd.d_min_visual:.3f} | {r.hd.d_max_visual:.2f} / {r.d_max_target:.2f} | "
            f"{r.hd.gamma_midscale:.2f} | {r.hd.exposure_latitude_stops:.2f} stops | "
            f"{r.granularity.rms_visual:.2f} / {r.rms_granularity_target} | "
            f"{r.mtf.mackie_peak_5_15_cymm * 100.0:.1f}% @ {r.mtf.mackie_peak_freq_cymm:.0f} | "
            f"{r.mtf.mtf_50_freq_cymm:.1f} | {r.colorimetry.neutral_srgb_max_spread:.4f} |"
        )

    if suite.cross_stock_separation:
        lines.extend(
            [
                "",
                "### Cross-Stock Character Separation",
                "",
                (
                    "| Comparison vs. Reference | dChroma Ratio | "
                    "Sector dCR (skin / foliage / sky / warm) | "
                    "dPeak Gamma | dD_max (V) | dISO RMS |"
                ),
                "| :--- | ---: | :--- | ---: | ---: | ---: |",
            ]
        )
        for cs in suite.cross_stock_separation:
            sec = cs.sector_chroma_deltas
            sec_str = (
                f"{sec.get('skin_tones', 0.0):+.3f} / {sec.get('foliage', 0.0):+.3f} / "
                f"{sec.get('blue_sky', 0.0):+.3f} / {sec.get('warm_reds_oranges', 0.0):+.3f}"
            )
            lines.append(
                f"| `{cs.comparison_stock}` vs. `{cs.reference_stock}` | "
                f"**{cs.delta_mean_chroma_ratio:+.3f}** | `{sec_str}` | "
                f"{cs.delta_peak_gamma:+.2f} | {cs.delta_d_max_visual:+.2f} | "
                f"{cs.delta_rms_granularity:+.2f} |"
            )

    for r in suite.stocks:
        ref = ref_specs.datasheets.get(r.stock_key)
        gamma_note = (
            f"Datasheet target gamma {ref.gamma_low:.2f}-{ref.gamma_high:.2f}" if ref else ""
        )
        n_hd = len(r.hd.log10_h)
        hd_lo = r.hd.log10_h[0] if n_hd else -3.0
        hd_hi = r.hd.log10_h[-1] if n_hd else 1.5
        dens_label = _DENSITOMETRY_LABELS.get(r.hd.densitometry_mode, r.hd.densitometry_mode)
        anchor_note = (
            f" | **Physical 18% gray anchor:** `{r.hd.midgray_log10_h:+.3f} log10 H (lux·s)`"
            if r.hd.midgray_log10_h is not None
            else ""
        )
        lines.extend(
            [
                "",
                "---",
                "",
                f"## {r.stock_name} (`{r.stock_key}` — {r.stock_code}, {r.datasheet_ref})",
                "",
                f"*Completed in {r.elapsed_seconds:.2f} s.*",
                "",
                (
                    f"### A. Per-Channel H&D Characteristic Curves "
                    f"({n_hd} Steps, {hd_lo:+.1f} to {hd_hi:+.1f} log10 H)"
                ),
                "",
                f"- **Densitometry:** `{dens_label}`{anchor_note}",
                "",
                "| Channel | D_min | Mid-Gray (0 EV) | D_max | Mid-Scale Gamma | Notes |",
                "| :--- | ---: | ---: | ---: | ---: | :--- |",
                (
                    f"| **Visual (Beer-Lambert)** | {r.hd.d_min_visual:.3f} | "
                    f"{r.hd.midgray_density_visual:.3f} | {r.hd.d_max_visual:.3f} | "
                    f"{r.hd.gamma_midscale:.3f} | Peak gamma = {r.hd.gamma_max:.2f}, "
                    f"Lat = {r.hd.exposure_latitude_stops:.2f} stops |"
                ),
                (
                    f"| Cyan (Red layer) | {r.hd.d_min_cmy[0]:.3f} | "
                    f"{r.hd.midgray_density_cmy[0]:.3f} | {r.hd.d_max_cmy[0]:.3f} | "
                    f"{r.hd.gamma_midscale_cmy[0]:.3f} | Max CMY spread (active) = "
                    f"{r.hd.max_channel_mismatch_od:.3f} OD |"
                ),
                (
                    f"| Magenta (Green layer) | {r.hd.d_min_cmy[1]:.3f} | "
                    f"{r.hd.midgray_density_cmy[1]:.3f} | {r.hd.d_max_cmy[1]:.3f} | "
                    f"{r.hd.gamma_midscale_cmy[1]:.3f} | Exposure @ net D=1.00: "
                    f"{r.hd.exposure_at_net_d1:.4f} |"
                ),
                (
                    f"| Yellow (Blue layer) | {r.hd.d_min_cmy[2]:.3f} | "
                    f"{r.hd.midgray_density_cmy[2]:.3f} | {r.hd.d_max_cmy[2]:.3f} | "
                    f"{r.hd.gamma_midscale_cmy[2]:.3f} | {gamma_note} |"
                ),
            ]
        )
        if r.hd.datasheet_fit is not None:
            fit = r.hd.datasheet_fit
            lines.extend(
                [
                    "",
                    f"#### Datasheet H&D Curve Tracking (`D = 0.3–3.0`, {dens_label})",
                    "",
                    (
                        f"- **Reference:** {fit.source} | "
                        f"**Overall RMS / Max:** **{fit.overall_rms_od:.3f} / "
                        f"{fit.overall_max_abs_od:.3f} OD**"
                    ),
                    "",
                    (
                        "| Channel | Overall RMS / Max | Toe (0.3–0.8) | Mid-scale (0.8–2.0) | "
                        "Shoulder (2.0–3.0) | D_max (Meas / Ref) |"
                    ),
                    "| :--- | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for ch_audit in fit.channels:
                lines.append(
                    f"| {ch_audit.channel.capitalize()} | "
                    f"{ch_audit.overall.rms_od:.3f} / {ch_audit.overall.max_abs_od:.3f} | "
                    f"{ch_audit.toe.rms_od:.3f} / {ch_audit.toe.max_abs_od:.3f} | "
                    f"{ch_audit.midscale.rms_od:.3f} / {ch_audit.midscale.max_abs_od:.3f} | "
                    f"{ch_audit.shoulder.rms_od:.3f} / {ch_audit.shoulder.max_abs_od:.3f} | "
                    f"{ch_audit.d_max_measured:.2f} / {ch_audit.d_max_datasheet:.2f} |"
                )

        lines.extend(
            [
                "",
                "### B. ISO 10508 Diffuse RMS Granularity & Selwyn Format Scaling",
                "",
                (
                    f"- **48.0 um Circular Aperture (`{r.granularity.sample_pitch_um:.2f} um/px`, "
                    f"`{r.granularity.patch_size_px}x{r.granularity.patch_size_px}` patch at net "
                    f"D = {r.granularity.measured_net_density_visual:.3f}):** "
                    f"**RMS Visual = {r.granularity.rms_visual:.2f}** "
                    f"(Datasheet target: **{r.granularity.datasheet_rms_target}**; "
                    f"C/M/Y = {r.granularity.rms_cmy[0]:.2f} / "
                    f"{r.granularity.rms_cmy[1]:.2f} / {r.granularity.rms_cmy[2]:.2f})"
                ),
                (
                    f"- **Selwyn Format Scaling Ratios (vs. 35mm):** "
                    f"`apsc/35mm` = **{r.granularity.selwyn_ratio_apsc_to_35mm:.3f}** "
                    f"(ideal 1.532), "
                    f"`645/35mm` = **{r.granularity.selwyn_ratio_645_to_35mm:.3f}** "
                    f"(ideal 0.643)"
                ),
                "",
                "| Format | Long Edge (mm) | Pitch @ 6000px (um) | Net D (V) | "
                "Per-Pixel RMS | Selwyn G (OD*um) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for sf in r.granularity.selwyn_formats:
            lines.append(
                f"| `{sf.film_format}` | {sf.film_long_mm:.1f} | {sf.pixel_pitch_um:.3f} | "
                f"{sf.mean_net_density_visual:.3f} | {sf.rms_per_pixel:.2f} | "
                f"{sf.selwyn_g_od_um:.4f} |"
            )

        if r.granularity.nps_coarse_to_fine_ratio > 0.0:
            lines.extend(
                [
                    "",
                    (
                        f"- **Grain Texture (Radial NPS, `OD^2·um^2`):** "
                        f"10-40 cy/mm = `{r.granularity.nps_low_10_40:.4f}`, "
                        f"40-100 cy/mm = `{r.granularity.nps_mid_40_100:.4f}`, "
                        f"100-250 cy/mm = `{r.granularity.nps_high_100_250:.4f}`, "
                        f"coarse/fine = **{r.granularity.nps_coarse_to_fine_ratio:.2f}x**"
                    ),
                ]
            )
        if r.granularity.multi_density_rms:
            lines.extend(
                [
                    "",
                    "| Tone Zone | Target Net D | Measured Net D | ISO 10508 RMS | Exposure |",
                    "| :--- | ---: | ---: | ---: | ---: |",
                ]
            )
            for pt in r.granularity.multi_density_rms:
                lines.append(
                    f"| {pt.label} | {pt.target_net_density:.2f} | "
                    f"{pt.measured_net_density_visual:.3f} | **{pt.rms_visual:.2f}** | "
                    f"{pt.exposure_linear:.4f} |"
                )

        lines.extend(
            [
                "",
                "### C. Slanted-Edge MTF (ISO 12233, 1-120 cy/mm) & Optics Energy Conservation",
                "",
                (
                    f"- **Optics Energy Conservation Max Error:** "
                    f"`{r.mtf.optics_energy_conservation_err:.2e}`"
                ),
                (
                    f"- **First-Developer Mackie-Line Peak (5-15 cy/mm):** "
                    f"**{r.mtf.mackie_peak_5_15_cymm * 100.0:.1f}%** "
                    f"@ **{r.mtf.mackie_peak_freq_cymm:.0f} cy/mm** "
                    f"(**{r.mtf.mackie_boost_over_optics_5_15 * 100.0:+.1f}%** chemical lift "
                    f"above pure emulsion optics)"
                ),
                (
                    f"- **Key Frequencies (Visual):** "
                    f"10 cy/mm = {r.mtf.mtf_at_10_cymm * 100.0:.1f}%, "
                    f"30 cy/mm = {r.mtf.mtf_at_30_cymm * 100.0:.1f}%, "
                    f"50 cy/mm = {r.mtf.mtf_at_50_cymm * 100.0:.1f}%"
                ),
                (
                    f"- **50% MTF Frequency:** Visual = **{r.mtf.mtf_50_freq_cymm:.1f} cy/mm** "
                    f"(R / G / B = {r.mtf.mtf_50_freq_rgb_cymm[0]:.1f} / "
                    f"{r.mtf.mtf_50_freq_rgb_cymm[1]:.1f} / "
                    f"{r.mtf.mtf_50_freq_rgb_cymm[2]:.1f} cy/mm)"
                ),
            ]
        )

        if r.halation is not None:
            hal = r.halation
            lines.extend(
                [
                    "",
                    "#### HDR Specular Halation Profile (Point Source on Black)",
                    "",
                    (
                        f"- **Specular Core / Far BG (Visual):** "
                        f"core D = **{hal.core_density_visual:.3f}** "
                        f"(`E={hal.peak_exposure:.1f}`), "
                        f"bg D = **{hal.bg_density_visual:.3f}** "
                        f"(`E={hal.background_exposure:.2f}`)"
                    ),
                    (
                        f"- **Optical Halo Excess (30-100 um from rim):** "
                        f"R/G/B = `({hal.optical_halo_excess_rgb_30_100[0]:.2e}, "
                        f"{hal.optical_halo_excess_rgb_30_100[1]:.2e}, "
                        f"{hal.optical_halo_excess_rgb_30_100[2]:.2e})`, "
                        f"R/B ratio = **{hal.optical_halo_r_to_b_ratio:.2f}x**, "
                        f"red half-decay = **{hal.optical_halo_half_reach_um:.1f} um**"
                    ),
                    (
                        f"- **Slide Halo Density Lift (30-100 um from rim):** "
                        f"Visual = **{hal.halo_density_lift_visual_30_100:+.4f} OD** "
                        f"(C/M/Y = `{hal.halo_density_lift_cmy_30_100[0]:+.4f}` / "
                        f"`{hal.halo_density_lift_cmy_30_100[1]:+.4f}` / "
                        f"`{hal.halo_density_lift_cmy_30_100[2]:+.4f}` OD)"
                    ),
                ]
            )

        if r.spatial_chemistry is not None:
            sc = r.spatial_chemistry
            lines.extend(
                [
                    "",
                    "#### 2D Spatial Chemistry & Inter-Image Boundary Check (Stage 3 Isolated)",
                    "",
                    (
                        f"- **Dark/Bright Seam (6-30 um vs. 280-600 um):** "
                        f"dark shift = `{sc.dark_edge_density_shift_od:+.4f} OD` "
                        f"({sc.dark_edge_d_visual:.3f} vs {sc.dark_interior_d_visual:.3f}), "
                        f"bright shift = `{sc.bright_edge_density_shift_od:+.4f} OD` "
                        f"({sc.bright_edge_d_visual:.3f} vs {sc.bright_interior_d_visual:.3f}), "
                        f"**border contrast boost = `{sc.border_contrast_boost_od:+.4f} OD`**, "
                        f"dev activity delta = `{sc.dev_activity_edge_delta:.4f}`"
                    ),
                    (
                        f"- **Red/Green Seam (IIE Cross-Layer Shift):** "
                        f"max CMY shift = `{sc.chroma_max_edge_shift_od:.4f} OD`, "
                        f"red-side C/M/Y = `({sc.red_side_cmy_edge_shift_od[0]:+.4f}, "
                        f"{sc.red_side_cmy_edge_shift_od[1]:+.4f}, "
                        f"{sc.red_side_cmy_edge_shift_od[2]:+.4f})`, "
                        f"green-side C/M/Y = `({sc.green_side_cmy_edge_shift_od[0]:+.4f}, "
                        f"{sc.green_side_cmy_edge_shift_od[1]:+.4f}, "
                        f"{sc.green_side_cmy_edge_shift_od[2]:+.4f})`"
                    ),
                ]
            )

        lines.extend(
            [
                "",
                "### D. Stock-Character & Colorimetry Audit",
                "",
                (
                    f"- **Hard Safety Rails:** Neutral sRGB spread = "
                    f"`{r.colorimetry.neutral_srgb_max_spread:.4f}` (Stage-1 actinic rel. spread "
                    f"`{r.colorimetry.neutral_actinic_max_rel_spread:.2e}`, max Lab C* "
                    f"`{r.colorimetry.neutral_max_chroma_ab:.2f}`), 18% mid-gray sRGB = "
                    f"`({r.colorimetry.midgray_srgb[0]:.3f}, {r.colorimetry.midgray_srgb[1]:.3f}, "
                    f"{r.colorimetry.midgray_srgb[2]:.3f})`, **Max Clipping Hue Twist = "
                    f"{r.colorimetry.primary_max_clipping_hue_twist_deg:.2f} deg** (< 0.50 deg)"
                ),
                (
                    f"- **Overall Stock Character (24-Patch ColorChecker):** Mean Chroma Ratio = "
                    f"**{r.colorimetry.colorchecker_mean_chroma_ratio:.3f}**, "
                    f"Tonal L* Span = **{r.colorimetry.colorchecker_tonal_l_star_span:.1f}**, "
                    f"Mean/Max |Hue Shift| = "
                    f"{r.colorimetry.colorchecker_mean_abs_hue_shift_deg:.2f} / "
                    f"{r.colorimetry.colorchecker_max_abs_hue_shift_deg:.2f} deg, "
                    f"Out-of-sRGB Rate = "
                    f"**{r.colorimetry.colorchecker_gamut_clip_rate * 100.0:.1f}%**"
                ),
                (
                    f"- **Saturated Primaries (6 Probes):** Max |Hue Shift| = "
                    f"{r.colorimetry.primary_max_abs_hue_shift_deg:.2f} deg, "
                    f"Out-of-sRGB Rate = "
                    f"**{r.colorimetry.primary_gamut_clip_rate * 100.0:.1f}%**"
                ),
            ]
        )

        if r.colorimetry.sector_audits:
            lines.extend(
                [
                    "",
                    "#### Memory-Color Sector Character",
                    "",
                    "| Sector | Patches | Chroma Ratio | Signed Hue Shift (deg) | "
                    "Mean dL* | Tonal L* Span |",
                    "| :--- | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for sec in r.colorimetry.sector_audits:
                lines.append(
                    f"| `{sec.sector}` | {sec.n_patches} | **{sec.mean_chroma_ratio:.3f}** | "
                    f"{sec.mean_hue_shift_deg:+.2f} | {sec.mean_delta_l_star:+.2f} | "
                    f"{sec.tonal_l_star_span:.1f} |"
                )

        lines.extend(
            [
                "",
                "| Saturated Probe | Output sRGB | Unclipped Slide sRGB | Hue Shift (deg) | "
                "Clip Twist (deg) | Out of sRGB? |",
                "| :--- | :--- | :--- | ---: | ---: | :--- |",
            ]
        )
        for p in r.colorimetry.patches:
            if p.category != "saturated_primary":
                continue
            out_s = (
                f"({p.output_srgb_encoded[0]:.2f}, "
                f"{p.output_srgb_encoded[1]:.2f}, "
                f"{p.output_srgb_encoded[2]:.2f})"
            )
            unc_s = (
                f"({p.unclipped_slide_linear_srgb[0]:+.2f}, "
                f"{p.unclipped_slide_linear_srgb[1]:+.2f}, "
                f"{p.unclipped_slide_linear_srgb[2]:+.2f})"
            )
            lines.append(
                f"| {p.name} | `{out_s}` | `{unc_s}` | {p.hue_shift_deg:+.2f} | "
                f"{p.clipping_hue_twist_deg:+.2f} | "
                f"{'YES' if p.is_out_of_srgb_gamut else 'no'} |"
            )

        if r.colorimetry.planckian_sweep is not None:
            ps = r.colorimetry.planckian_sweep
            lines.extend(
                [
                    "",
                    (
                        f"#### Planckian Illuminant Sweep "
                        f"({int(ps.temperatures_k[0])}–{int(ps.temperatures_k[-1])} K, "
                        f"{int(ps.reference_white_k)} K Daylight Ref)"
                    ),
                    "",
                    (
                        f"- **5500 K Daylight Neutrality:** Direct Lab C* = "
                        f"`{ps.neutral_5500k_direct_chroma_ab:.2f}`, LUT Lab C* = "
                        f"`{ps.neutral_5500k_lut_chroma_ab:.2f}`, LUT sRGB spread = "
                        f"`{ps.neutral_5500k_lut_srgb_spread:.4f}`"
                    ),
                    (
                        f"- **Trajectory Smoothness & Agreement:** Max bend (Direct / LUT) = "
                        f"`{ps.direct_max_bend_deg:.1f}° @ {int(ps.direct_max_bend_temp_k)} K` / "
                        f"`{ps.lut_max_bend_deg:.1f}° @ {int(ps.lut_max_bend_temp_k)} K`, "
                        f"LUT vs. Direct dE2000 (mean / max) = "
                        f"`{ps.lut_vs_direct_mean_delta_e2000:.2f} / "
                        f"{ps.lut_vs_direct_max_delta_e2000:.2f}`, "
                        f"Monotonic b* (Direct / LUT) = "
                        f"`{ps.is_b_star_monotonic_direct}` / `{ps.is_b_star_monotonic_lut}`"
                    ),
                ]
            )

        if r.colorimetry.spectral_upsampling is not None:
            su = r.colorimetry.spectral_upsampling
            lines.extend(
                [
                    "",
                    (
                        f"#### Stage 1 Spectral Upsampling Ground Truth "
                        f"(`{su.upsampler_id}`, LUT SHA-256 `{su.lut_sha256[:12]}`)"
                    ),
                    "",
                    "| Measured Dataset | Illuminant | R/G/B Mean Stop Err (EV) | "
                    "RMS Stop Err (EV) | Max Stop Err (EV) | Pipeline Mean / Max dE2000 | "
                    "Worst Patch |",
                    "| :--- | :--- | :--- | ---: | ---: | ---: | :--- |",
                ]
            )
            all_sets = (su.colorchecker_24, su.skin_foliage_heldout, *su.non_d65_illuminants)
            for ds in all_sets:
                rgb_s = (
                    f"({ds.mean_abs_stop_err_rgb[0]:.3f}, "
                    f"{ds.mean_abs_stop_err_rgb[1]:.3f}, "
                    f"{ds.mean_abs_stop_err_rgb[2]:.3f})"
                )
                lines.append(
                    f"| {ds.dataset_name} | {ds.illuminant} | `{rgb_s}` | "
                    f"{ds.rms_stop_err:.4f} | {ds.max_abs_stop_err:.4f} | "
                    f"{ds.pipeline_mean_delta_e2000:.2f} / {ds.pipeline_max_delta_e2000:.2f} | "
                    f"{ds.worst_patch_name} ({ds.worst_patch_delta_e2000:.2f}) |"
                )
            if su.colorchecker_24.sector_breakdown:
                lines.extend(
                    [
                        "",
                        "| ColorChecker Sector (D65) | Patches | RMS Stop Err (EV) | "
                        "Max Stop Err (EV) | Mean / Max dE2000 | Worst Patch |",
                        "| :--- | ---: | ---: | ---: | ---: | :--- |",
                    ]
                )
                for sec in su.colorchecker_24.sector_breakdown:
                    lines.append(
                        f"| `{sec.sector}` | {sec.n_patches} | {sec.rms_stop_err:.4f} | "
                        f"{sec.max_abs_stop_err:.4f} | "
                        f"{sec.pipeline_mean_delta_e2000:.2f} / "
                        f"{sec.pipeline_max_delta_e2000:.2f} | {sec.worst_patch_name} |"
                    )

        if r.colorimetry.dye_space_check is not None:
            it8 = r.colorimetry.dye_space_check
            lines.extend(
                [
                    "",
                    f"#### Optional IT8 Dye-Space Cross-Check (`{it8.target_id}`, {it8.standard})",
                    "",
                    (
                        f"- **Dye Reconstruction ({it8.n_patches} patches):** Mean / p95 dE2000 = "
                        f"**{it8.dye_reconstruction_mean_delta_e2000:.2f} / "
                        f"{it8.dye_reconstruction_p95_delta_e2000:.2f}**, "
                        f"<= 3.0 dE2000 = **{it8.within_3de_fraction * 100.0:.1f}%**, "
                        f"Gamut Area Ratio = **{it8.gamut_area_ratio:.3f}**"
                    ),
                    (
                        f"- **Neutral Gray Scale ({it8.n_neutral_patches} patches):** "
                        f"Mean dE2000 = `{it8.neutral_mean_delta_e2000:.2f}`, max Lab C* = "
                        f"`{it8.neutral_max_chroma_ab:.2f}`, SHA-256 = `{it8.sha256[:12]}`"
                    ),
                ]
            )

    lines.append("")
    return "\n".join(lines)


def _svg_header(n_panels: int) -> tuple[list[str], int]:
    """Build the shared SVG root header and CSS style block for multi-panel charts."""
    total_w = n_panels * _SVG_PANEL_W + (n_panels - 1) * _SVG_GAP
    total_h = _SVG_PANEL_H + 26
    header = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="{total_h}" '
        f'viewBox="0 0 {total_w} {total_h}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Helvetica Neue', sans-serif; }",
        "  .title { font-size: 14px; font-weight: 600; fill: #111827; }",
        "  .subtitle { font-size: 11px; fill: #4b5563; }",
        "  .axis { font-size: 10px; fill: #374151; }",
        "  .grid { stroke: #e5e7eb; stroke-width: 1; }",
        "  .box { fill: #ffffff; stroke: #d1d5db; stroke-width: 1; }",
        "</style>",
        f'<rect width="{total_w}" height="{total_h}" fill="#f9fafb" />',
    ]
    return header, total_h


def _svg_polyline(xs: list[float], ys: list[float]) -> str:
    """Format parallel coordinate lists into a compact SVG polyline `points` attribute."""
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True))


def _svg_panel_chrome(
    svg: list[str],
    ox: int,
    total_h: int,
    title: str,
    subtitle: str,
    x_label: str,
    y_label: str,
) -> tuple[int, int]:
    """Append panel background box, titles, and axis labels; return plot origin `(px0, py0)`."""
    px0 = ox + _SVG_PAD_L
    py0 = _SVG_PAD_T
    svg.extend(
        [
            f'<rect x="{ox + 6}" y="6" width="{_SVG_PANEL_W - 12}" height="{total_h - 12}" '
            f'rx="8" class="box" />',
            f'<text x="{px0}" y="26" class="title">{escape(title)}</text>',
            f'<text x="{px0}" y="41" class="subtitle">{escape(subtitle)}</text>',
            f'<text x="{px0 + _SVG_PLOT_W / 2:.1f}" y="{py0 + _SVG_PLOT_H + 34}" '
            f'text-anchor="middle" class="axis">{escape(x_label)}</text>',
            f'<text x="{ox + 18}" y="{py0 + _SVG_PLOT_H / 2:.1f}" text-anchor="middle" '
            f'transform="rotate(-90 {ox + 18} {py0 + _SVG_PLOT_H / 2:.1f})" '
            f'class="axis">{escape(y_label)}</text>',
        ]
    )
    return px0, py0


def _svg_legend(
    svg: list[str], lx: float, ly: float, width: int, items: list[tuple[str, str, str]]
) -> None:
    """Append a compact legend box with colored line swatches."""
    svg.append(
        f'<rect x="{lx - 6}" y="{ly - 11}" width="{width}" height="{len(items) * 14 + 10}" '
        f'rx="4" fill="#ffffff" fill-opacity="0.88" stroke="#e5e7eb" />'
    )
    for idx, (col, text_lbl, dash) in enumerate(items):
        iy = ly + idx * 14
        svg.append(
            f'<line x1="{lx}" y1="{iy}" x2="{lx + 16}" y2="{iy}" '
            f'stroke="{col}" stroke-width="2"{dash} />'
        )
        svg.append(f'<text x="{lx + 21}" y="{iy + 3}" class="axis">{escape(text_lbl)}</text>')


def render_hd_curves_svg(suite: BenchmarkSuiteReport) -> str:
    """Generate a lightweight pure-SVG side-by-side H&D characteristic curve chart."""
    svg, total_h = _svg_header(max(1, len(suite.stocks)))
    all_log_h = [v for r in suite.stocks for v in r.hd.log10_h]
    if all_log_h:
        x_min, x_max = min(all_log_h), max(all_log_h)
        if x_max <= x_min:
            x_min -= 1.0
            x_max += 1.0
    else:
        x_min, x_max = -3.0, 1.5
    tick_start = math.ceil(x_min - 1e-9)
    tick_end = math.floor(x_max + 1e-9)
    x_ticks = [float(t) for t in range(tick_start, tick_end + 1)] or [x_min, x_max]
    y_min, y_max = 0.0, 4.0

    for p_idx, report in enumerate(suite.stocks):
        ox = p_idx * (_SVG_PANEL_W + _SVG_GAP)
        subtitle = (
            f"Dmin={report.hd.d_min_visual:.2f} | Dmax={report.hd.d_max_visual:.2f} "
            f"(target {report.d_max_target:.2f}) | gamma={report.hd.gamma_midscale:.2f} | "
            f"Lat={report.hd.exposure_latitude_stops:.2f} EV"
        )
        px0, py0 = _svg_panel_chrome(
            svg,
            ox,
            total_h,
            title=f"{report.stock_name} ({report.stock_code})",
            subtitle=subtitle,
            x_label="Relative Exposure (log10 H, 0 = 18% gray)",
            y_label="Optical Density (D)",
        )

        def map_x(val: float, base_x: int = px0) -> float:
            return base_x + ((val - x_min) / (x_max - x_min)) * _SVG_PLOT_W

        def map_y(val: float, base_y: int = py0) -> float:
            clamped = max(y_min, min(y_max, val))
            return base_y + (1.0 - (clamped - y_min) / (y_max - y_min)) * _SVG_PLOT_H

        y_25, y_03 = map_y(2.5), map_y(0.3)
        svg.append(
            f'<rect x="{px0:.1f}" y="{y_25:.1f}" width="{_SVG_PLOT_W:.1f}" '
            f'height="{y_03 - y_25:.1f}" fill="#f3f4f6" opacity="0.6" />'
        )

        for x_tick in x_ticks:
            gx = map_x(x_tick)
            is_zero = abs(x_tick) < 1e-9
            stroke = "#9ca3af" if is_zero else "#e5e7eb"
            dash = ' stroke-dasharray="3,3"' if is_zero else ""
            svg.append(
                f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0 + _SVG_PLOT_H}" '
                f'stroke="{stroke}" stroke-width="1"{dash} />'
            )
            if is_zero:
                label = "0 (18%)"
            elif abs(x_tick - round(x_tick)) < 1e-6:
                label = f"{x_tick:+.0f}"
            else:
                label = f"{x_tick:+.1f}"
            svg.append(
                f'<text x="{gx:.1f}" y="{py0 + _SVG_PLOT_H + 15}" text-anchor="middle" '
                f'class="axis">{label}</text>'
            )

        for y_tick in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
            gy = map_y(y_tick)
            svg.append(
                f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0 + _SVG_PLOT_W}" y2="{gy:.1f}" '
                f'class="grid" />'
            )
            if int(round(y_tick * 2)) % 2 == 0:
                svg.append(
                    f'<text x="{px0 - 8}" y="{gy + 3:.1f}" text-anchor="end" '
                    f'class="axis">{y_tick:.1f}</text>'
                )

        gy_dmax = map_y(report.d_max_target)
        svg.append(
            f'<line x1="{px0}" y1="{gy_dmax:.1f}" x2="{px0 + _SVG_PLOT_W}" y2="{gy_dmax:.1f}" '
            f'stroke="#6b7280" stroke-width="1" stroke-dasharray="4,3" />'
        )
        svg.append(
            f'<rect x="{px0}" y="{py0}" width="{_SVG_PLOT_W}" height="{_SVG_PLOT_H}" '
            f'fill="none" stroke="#9ca3af" stroke-width="1" />'
        )

        xs = [map_x(v) for v in report.hd.log10_h]
        for vals, color, sw, dash in (
            (report.hd.density_c, "#dc2626", "1.6", ""),
            (report.hd.density_m, "#16a34a", "1.6", ""),
            (report.hd.density_y, "#2563eb", "1.6", ""),
            (report.hd.density_visual, "#111827", "2.0", ' stroke-dasharray="5,3"'),
        ):
            ys = [map_y(v) for v in vals]
            svg.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="{sw}"{dash} '
                f'points="{_svg_polyline(xs, ys)}" />'
            )

        legend_items: list[tuple[str, str, str]] = [
            ("#dc2626", "Cyan (R layer)", ""),
            ("#16a34a", "Magenta (G layer)", ""),
            ("#2563eb", "Yellow (B layer)", ""),
            ("#111827", "Visual (V)", ' stroke-dasharray="4,2"'),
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
                    ds_xs = [map_x(p[0]) for p in pts]
                    ds_ys = [map_y(p[1]) for p in pts]
                    svg.append(
                        f'<polyline fill="none" stroke="{color}" stroke-width="1.2" '
                        f'stroke-dasharray="2,3" opacity="0.75" '
                        f'points="{_svg_polyline(ds_xs, ds_ys)}" />'
                    )
            legend_items.append(("#4b5563", "Datasheet (dotted)", ' stroke-dasharray="2,3"'))
            legend_w = 122

        _svg_legend(
            svg,
            lx=px0 + _SVG_PLOT_W - legend_w,
            ly=py0 + 16,
            width=legend_w,
            items=legend_items,
        )

    svg.append("</svg>")
    return "\n".join(svg)


def render_mtf_curves_svg(suite: BenchmarkSuiteReport) -> str:
    """Generate a lightweight pure-SVG log-frequency slanted-edge MTF chart (1-120 cy/mm)."""
    svg, total_h = _svg_header(max(1, len(suite.stocks)))
    log_f_min, log_f_max = math.log10(1.0), math.log10(120.0)
    max_obs = max((max(r.mtf.mtf_visual) for r in suite.stocks), default=1.2)
    y_min, y_max = 0.0, max(1.30, math.ceil(max_obs * 10.0) / 10.0 + 0.05)

    for p_idx, report in enumerate(suite.stocks):
        ox = p_idx * (_SVG_PANEL_W + _SVG_GAP)
        subtitle = (
            f"Mackie={report.mtf.mackie_peak_5_15_cymm * 100.0:.1f}% "
            f"@{report.mtf.mackie_peak_freq_cymm:.0f} "
            f"({report.mtf.mackie_boost_over_optics_5_15 * 100.0:+.1f}% vs optics) | "
            f"MTF50={report.mtf.mtf_50_freq_cymm:.1f} cy/mm"
        )
        px0, py0 = _svg_panel_chrome(
            svg,
            ox,
            total_h,
            title=f"{report.stock_name} — Slanted-Edge MTF",
            subtitle=subtitle,
            x_label="Spatial Frequency (cycles/mm, log scale)",
            y_label="MTF Response (%)",
        )

        def map_x(freq: float, base_x: int = px0) -> float:
            lf = math.log10(max(freq, 1.0))
            return base_x + ((lf - log_f_min) / (log_f_max - log_f_min)) * _SVG_PLOT_W

        def map_y(val: float, base_y: int = py0) -> float:
            clamped = max(y_min, min(y_max, val))
            return base_y + (1.0 - (clamped - y_min) / (y_max - y_min)) * _SVG_PLOT_H

        x_5, x_15 = map_x(5.0), map_x(15.0)
        svg.append(
            f'<rect x="{x_5:.1f}" y="{py0}" width="{x_15 - x_5:.1f}" '
            f'height="{_SVG_PLOT_H}" fill="#fef3c7" opacity="0.55" />'
        )

        for f_tick in (1, 2, 5, 10, 20, 50, 100, 120):
            gx = map_x(float(f_tick))
            svg.append(
                f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0 + _SVG_PLOT_H}" '
                f'class="grid" />'
            )
            svg.append(
                f'<text x="{gx:.1f}" y="{py0 + _SVG_PLOT_H + 15}" text-anchor="middle" '
                f'class="axis">{f_tick}</text>'
            )

        y_val = 0.0
        while y_val <= y_max + 1e-6:
            gy = map_y(y_val)
            svg.append(
                f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0 + _SVG_PLOT_W}" y2="{gy:.1f}" '
                f'class="grid" />'
            )
            svg.append(
                f'<text x="{px0 - 8}" y="{gy + 3:.1f}" text-anchor="end" '
                f'class="axis">{int(round(y_val * 100))}%</text>'
            )
            y_val += 0.2

        for ref_val in (0.50, 1.00):
            gy = map_y(ref_val)
            svg.append(
                f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0 + _SVG_PLOT_W}" y2="{gy:.1f}" '
                f'stroke="#6b7280" stroke-width="1" stroke-dasharray="4,3" />'
            )

        svg.append(
            f'<rect x="{px0}" y="{py0}" width="{_SVG_PLOT_W}" height="{_SVG_PLOT_H}" '
            f'fill="none" stroke="#9ca3af" stroke-width="1" />'
        )

        xs = [map_x(f) for f in report.mtf.frequencies_cymm]
        for vals, color, sw in (
            (report.mtf.mtf_red, "#dc2626", "1.3"),
            (report.mtf.mtf_green, "#16a34a", "1.3"),
            (report.mtf.mtf_blue, "#2563eb", "1.3"),
            (report.mtf.mtf_visual, "#111827", "2.2"),
        ):
            ys = [map_y(v) for v in vals]
            svg.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="{sw}" '
                f'points="{_svg_polyline(xs, ys)}" />'
            )

        _svg_legend(
            svg,
            lx=px0 + 12,
            ly=py0 + _SVG_PLOT_H - 62,
            width=98,
            items=[
                ("#111827", "Visual MTF", ""),
                ("#dc2626", "Red layer", ""),
                ("#16a34a", "Green layer", ""),
                ("#2563eb", "Blue layer", ""),
            ],
        )

    svg.append("</svg>")
    return "\n".join(svg)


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
