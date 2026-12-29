"""Quantitative PASS/FAIL/SKIP gate evaluation against Fujifilm datasheets and physics rails."""

from __future__ import annotations

import numpy as np

from src.benchmark.specs import (
    BenchmarkSuiteReport,
    CrossStockGateRule,
    CrossStockSeparationAudit,
    DarkroomMatrixStockResult,
    DatasheetReference,
    GateCheckResult,
    GateThresholds,
    ReferenceSpecs,
    StockBenchmarkReport,
    load_reference_specs,
)
from src.physics.readout import DEFAULT_READOUT_MODE, ReadoutMode
from src.utils.stocks import get_process_profile

_DENSITOMETRY_GATE_LABELS: dict[str, str] = {
    "status_a": "Status A Mean D_max",
    "status_m": "Status M Mean D_max",
    "visual": "Visual Mean D_max",
}


def _check(
    *,
    scope: str,
    pillar: str,
    name: str,
    passed: bool,
    measured: str,
    target: str,
) -> GateCheckResult:
    """Build a PASS or FAIL `GateCheckResult`."""
    return GateCheckResult(
        scope=scope,
        pillar=pillar,
        name=name,
        status="PASS" if passed else "FAIL",
        measured=measured,
        target=target,
    )


def _skip(
    *,
    scope: str,
    pillar: str,
    name: str,
    target: str,
    reason: str,
    measured: str = "n/a",
) -> GateCheckResult:
    """Build a SKIP `GateCheckResult` with an explicit reason."""
    return GateCheckResult(
        scope=scope,
        pillar=pillar,
        name=name,
        status="SKIP",
        measured=measured,
        target=target,
        detail=reason,
    )


def _hd_midgray_slope_rel_err(report: StockBenchmarkReport) -> float | None:
    """Compute worst per-channel relative slope error over +/-0.25 log10 H around mid-gray."""
    fit = report.hd.datasheet_fit
    if fit is None:
        return None
    midgray = float(fit.midgray_log10_h)
    lh_sim = np.asarray(report.hd.log10_h, dtype=np.float64) + midgray
    lh_ref = np.asarray(fit.datasheet_log10_h, dtype=np.float64)
    if lh_sim.size < 2 or lh_ref.size < 2:
        return None

    half_span = 0.25
    rel_errors: list[float] = []
    for ch_idx, sim_curve in enumerate(
        (report.hd.density_c, report.hd.density_m, report.hd.density_y)
    ):
        y_sim = np.asarray(sim_curve, dtype=np.float64)
        y_ref = np.asarray(fit.datasheet_density_rgb[ch_idx], dtype=np.float64)
        slope_sim = (
            float(np.interp(midgray + half_span, lh_sim, y_sim))
            - float(np.interp(midgray - half_span, lh_sim, y_sim))
        ) / (2.0 * half_span)
        slope_ref = (
            float(np.interp(midgray + half_span, lh_ref, y_ref))
            - float(np.interp(midgray - half_span, lh_ref, y_ref))
        ) / (2.0 * half_span)
        if abs(slope_ref) < 1e-6:
            continue
        rel_errors.append(abs(slope_sim - slope_ref) / abs(slope_ref))
    return max(rel_errors) if rel_errors else None


def _halation_far_red_excess(report: StockBenchmarkReport) -> float | None:
    """Compute mean far-field (150-300 um) red optical halation excess from the radial profile."""
    hal = report.halation
    if hal is None or not hal.radii_um or not hal.optical_excess_rgb_profile:
        return None
    radii = np.asarray(hal.radii_um, dtype=np.float64)
    profile_red = np.asarray(hal.optical_excess_rgb_profile, dtype=np.float64)[:, 0]
    far_mask = (radii >= 150.0) & (radii <= 300.0)
    if not np.any(far_mask):
        return None
    return float(np.mean(profile_red[far_mask]))


def _patch_srgb_by_name(report: StockBenchmarkReport) -> dict[str, tuple[float, float, float]]:
    """Map ColorChecker patch names to encoded output sRGB triplets."""
    return {patch.name: patch.output_srgb_encoded for patch in report.colorimetry.patches}


def _channel_tint(rgb: tuple[float, float, float]) -> tuple[float, float]:
    """Return `(R - B, G - avg(R, B))` neutral-axis drift metrics for an encoded sRGB triplet."""
    r_val, g_val, b_val = rgb
    return (r_val - b_val, g_val - 0.5 * (r_val + b_val))


def _stock_gates(
    report: StockBenchmarkReport,
    ref: DatasheetReference | None,
    thresholds: GateThresholds,
    *,
    nominal_push: bool,
    nominal_agitation: bool,
    fast_mode: bool,
    readout_mode: ReadoutMode = DEFAULT_READOUT_MODE,
) -> list[GateCheckResult]:
    """Evaluate sensitometry, granularity, acutance, and colorimetry gates for one stock."""
    scope = report.stock_key
    checks: list[GateCheckResult] = []

    # Sensitometry
    fit = report.hd.datasheet_fit
    rms_max = thresholds.hd_datasheet_rms_max_od
    err_max = thresholds.hd_datasheet_max_err_od
    if fit is not None:
        checks.extend(
            [
                _check(
                    scope=scope,
                    pillar="Sensitometry",
                    name="H&D Datasheet RMS",
                    passed=fit.overall_rms_od <= rms_max,
                    measured=f"{fit.overall_rms_od:.3f} OD",
                    target=f"<= {rms_max:.2f} OD",
                ),
                _check(
                    scope=scope,
                    pillar="Sensitometry",
                    name="H&D Datasheet Max Err",
                    passed=fit.overall_max_abs_od <= err_max,
                    measured=f"{fit.overall_max_abs_od:.3f} OD",
                    target=f"<= {err_max:.2f} OD",
                ),
            ]
        )
        slope_rel_err = _hd_midgray_slope_rel_err(report)
        if slope_rel_err is not None:
            slope_max = thresholds.hd_midgray_slope_rel_err_max
            checks.append(
                _check(
                    scope=scope,
                    pillar="Sensitometry",
                    name="H&D Mid-Gray Slope",
                    passed=slope_rel_err <= slope_max,
                    measured=f"{slope_rel_err * 100.0:.1f}%",
                    target=f"<= {slope_max * 100.0:.0f}%",
                )
            )
    else:
        reason = "Nominal push=0 & digitized curve required"
        checks.extend(
            [
                _skip(
                    scope=scope,
                    pillar="Sensitometry",
                    name="H&D Datasheet RMS",
                    target=f"<= {rms_max:.2f} OD",
                    reason=reason,
                ),
                _skip(
                    scope=scope,
                    pillar="Sensitometry",
                    name="H&D Datasheet Max Err",
                    target=f"<= {err_max:.2f} OD",
                    reason=reason,
                ),
            ]
        )

    mean_dmax = sum(report.hd.d_max_cmy) / 3.0
    dmax_gate_name = _DENSITOMETRY_GATE_LABELS.get(
        report.hd.densitometry_mode, "Status A Mean D_max"
    )
    gamma_gate_name = get_process_profile(report.process).gamma_label
    if ref is not None and nominal_push:
        d_max_tol = thresholds.d_max_tol_od
        gamma_lo = ref.gamma_low - thresholds.gamma_tol
        gamma_hi = ref.gamma_high + thresholds.gamma_tol
        checks.extend(
            [
                _check(
                    scope=scope,
                    pillar="Sensitometry",
                    name=dmax_gate_name,
                    passed=abs(mean_dmax - ref.d_max) <= d_max_tol,
                    measured=f"{mean_dmax:.2f} OD",
                    target=f"{ref.d_max:.2f} +/- {d_max_tol:.2f} OD",
                ),
                _check(
                    scope=scope,
                    pillar="Sensitometry",
                    name=gamma_gate_name,
                    passed=gamma_lo <= report.hd.gamma_midscale <= gamma_hi,
                    measured=f"{report.hd.gamma_midscale:.2f}",
                    target=f"{gamma_lo:.2f}..{gamma_hi:.2f}",
                ),
            ]
        )
        if ref.latitude_min_stops is not None:
            checks.append(
                _check(
                    scope=scope,
                    pillar="Sensitometry",
                    name="Exposure Latitude",
                    passed=report.hd.exposure_latitude_stops >= ref.latitude_min_stops,
                    measured=f"{report.hd.exposure_latitude_stops:.2f} stops",
                    target=f">= {ref.latitude_min_stops:.1f} stops",
                )
            )
    else:
        reason = "No datasheet ref" if ref is None else "Non-nominal push"
        checks.extend(
            [
                _skip(
                    scope=scope,
                    pillar="Sensitometry",
                    name=dmax_gate_name,
                    measured=f"{mean_dmax:.2f} OD",
                    target="Nominal datasheet target",
                    reason=reason,
                ),
                _skip(
                    scope=scope,
                    pillar="Sensitometry",
                    name=gamma_gate_name,
                    measured=f"{report.hd.gamma_midscale:.2f}",
                    target="Nominal datasheet target",
                    reason=reason,
                ),
            ]
        )

    # Narrowband modern couplers (e.g. Velvia 100's 661.5 nm X-coupler Cyan vs. 620 nm ISO 5-3
    # Status A Red filter) naturally read ~0.33-0.36 OD Status A spread at D=2.5 on a visually
    # neutral gray while neutral_srgb_max_spread stays < 0.01.
    mismatch_max = thresholds.active_channel_mismatch_max_od
    if report.neutral_axis_mode == "midgray_anchored":
        net_mid = tuple(
            mid - d_min
            for mid, d_min in zip(report.hd.midgray_density_cmy, report.hd.d_min_cmy, strict=True)
        )
        channel_spread = max(net_mid) - min(net_mid)
        checks.append(
            _check(
                scope=scope,
                pillar="Sensitometry",
                name="Active Channel Balance",
                passed=channel_spread <= mismatch_max,
                measured=f"{channel_spread:.3f} OD (mid-gray)",
                target=f"<= {mismatch_max:.2f} OD",
            )
        )
    else:
        checks.append(
            _check(
                scope=scope,
                pillar="Sensitometry",
                name="Active Channel Balance",
                passed=report.hd.max_channel_mismatch_od <= mismatch_max,
                measured=f"{report.hd.max_channel_mismatch_od:.3f} OD",
                target=f"<= {mismatch_max:.2f} OD",
            )
        )

    # Granularity
    rms_tol = (
        thresholds.rms_granularity_tol_fast if fast_mode else thresholds.rms_granularity_tol_full
    )
    if ref is not None and nominal_push:
        checks.append(
            _check(
                scope=scope,
                pillar="Granularity",
                name="ISO 10508 RMS",
                passed=abs(report.granularity.rms_visual - ref.rms_granularity) <= rms_tol,
                measured=f"{report.granularity.rms_visual:.2f}",
                target=f"{ref.rms_granularity} +/- {rms_tol:.2f}",
            )
        )
    else:
        reason = "No datasheet ref" if ref is None else "Non-nominal push"
        checks.append(
            _skip(
                scope=scope,
                pillar="Granularity",
                name="ISO 10508 RMS",
                measured=f"{report.granularity.rms_visual:.2f}",
                target="Nominal datasheet target",
                reason=reason,
            )
        )

    selwyn_target = (
        f"apsc>{thresholds.selwyn_apsc_ratio_min:.2f}, "
        f"{thresholds.selwyn_645_ratio_min:.2f}<645<{thresholds.selwyn_645_ratio_max:.2f}"
    )
    if report.granularity.selwyn_formats:
        apsc_ratio = report.granularity.selwyn_ratio_apsc_to_35mm
        ratio_645 = report.granularity.selwyn_ratio_645_to_35mm
        checks.append(
            _check(
                scope=scope,
                pillar="Granularity",
                name="Selwyn Format Scaling",
                passed=(
                    apsc_ratio > thresholds.selwyn_apsc_ratio_min
                    and thresholds.selwyn_645_ratio_min
                    < ratio_645
                    < thresholds.selwyn_645_ratio_max
                ),
                measured=f"apsc={apsc_ratio:.2f}x, 645={ratio_645:.2f}x",
                target=selwyn_target,
            )
        )
    else:
        checks.append(
            _skip(
                scope=scope,
                pillar="Granularity",
                name="Selwyn Format Scaling",
                target=selwyn_target,
                reason="No Selwyn format samples",
            )
        )

    # Acutance & Optics
    energy_max = thresholds.optics_energy_err_max
    mackie_min = thresholds.mackie_boost_min
    checks.extend(
        [
            _check(
                scope=scope,
                pillar="Acutance & Optics",
                name="Optics Energy Conservation",
                passed=report.mtf.optics_energy_conservation_err < energy_max,
                measured=f"{report.mtf.optics_energy_conservation_err:.2e}",
                target=f"< {energy_max:.0e}",
            ),
            _check(
                scope=scope,
                pillar="Acutance & Optics",
                name="Mackie-Line Boost (5-15 cy/mm)",
                passed=report.mtf.mackie_boost_over_optics_5_15 > mackie_min,
                measured=f"{report.mtf.mackie_boost_over_optics_5_15 * 100.0:+.1f}%",
                target=f"> {mackie_min * 100.0:+.1f}%",
            ),
        ]
    )

    mtf_tol = thresholds.mtf_50_tol_cymm
    if ref is not None and nominal_push and nominal_agitation:
        checks.append(
            _check(
                scope=scope,
                pillar="Acutance & Optics",
                name="MTF50 Resolution",
                passed=abs(report.mtf.mtf_50_freq_cymm - ref.mtf_50_cymm) <= mtf_tol,
                measured=f"{report.mtf.mtf_50_freq_cymm:.1f} cy/mm",
                target=f"{ref.mtf_50_cymm:.0f} +/- {mtf_tol:.0f} cy/mm",
            )
        )
    else:
        reason = "No datasheet ref" if ref is None else "Non-nominal push/agitation"
        checks.append(
            _skip(
                scope=scope,
                pillar="Acutance & Optics",
                name="MTF50 Resolution",
                measured=f"{report.mtf.mtf_50_freq_cymm:.1f} cy/mm",
                target="Nominal datasheet target",
                reason=reason,
            )
        )

    mtf_red, _, mtf_blue = report.mtf.mtf_50_freq_rgb_cymm
    checks.append(
        _check(
            scope=scope,
            pillar="Acutance & Optics",
            name="Layer Depth Hierarchy (B > R)",
            passed=mtf_blue > mtf_red,
            measured=f"B={mtf_blue:.1f}, R={mtf_red:.1f} cy/mm",
            target="B > R",
        )
    )

    hal = report.halation
    far_red = _halation_far_red_excess(report)
    if hal is not None and far_red is not None:
        reach_max = thresholds.halation_half_reach_max_um
        far_max = thresholds.halation_far_red_excess_max
        checks.append(
            _check(
                scope=scope,
                pillar="Acutance & Optics",
                name="Halation Spread & Far-Field Cap",
                passed=(hal.optical_halo_half_reach_um <= reach_max and far_red <= far_max),
                measured=f"reach={hal.optical_halo_half_reach_um:.1f} um, farR={far_red:.2e}",
                target=f"reach<={reach_max:.0f} um, farR<={far_max:.2e}",
            )
        )

    # Colorimetry & Hard Safety Rails
    col = report.colorimetry
    neut_srgb_max = thresholds.neutral_srgb_spread_max
    neut_act_max = thresholds.neutral_actinic_rel_spread_max
    twist_max = thresholds.clipping_hue_twist_max_deg
    profile = get_process_profile(report.process)
    if profile.has_colored_coupler_mask and readout_mode == "lightbox":
        lb_r, lb_g, lb_b = col.midgray_srgb
        rb_delta = lb_r - lb_b
        neutral_check = _check(
            scope=scope,
            pillar="Colorimetry",
            name="Neutral Axis Achromaticity",
            passed=(
                col.neutral_actinic_max_rel_spread < neut_act_max
                and lb_r > lb_g > lb_b
                and rb_delta >= thresholds.c41_lightbox_orange_rb_delta_min
            ),
            measured=f"lb_R-B={rb_delta:+.3f}, act={col.neutral_actinic_max_rel_spread:.1e}",
            target=(
                f"lb R>G>B & R-B>={thresholds.c41_lightbox_orange_rb_delta_min:.2f}, "
                f"act<{neut_act_max:.0e}"
            ),
        )
    else:
        neutral_check = _check(
            scope=scope,
            pillar="Colorimetry",
            name="Neutral Axis Achromaticity",
            passed=(
                col.neutral_srgb_max_spread < neut_srgb_max
                and col.neutral_actinic_max_rel_spread < neut_act_max
            ),
            measured=(
                f"sRGB={col.neutral_srgb_max_spread:.4f}, "
                f"act={col.neutral_actinic_max_rel_spread:.1e}"
            ),
            target=f"sRGB<{neut_srgb_max:.2f}, act<{neut_act_max:.0e}",
        )
    checks.extend(
        [
            neutral_check,
            _check(
                scope=scope,
                pillar="Colorimetry",
                name="Zero Clipping Hue Twist",
                passed=col.primary_max_clipping_hue_twist_deg < twist_max,
                measured=f"{col.primary_max_clipping_hue_twist_deg:.2f} deg",
                target=f"< {twist_max:.2f} deg",
            ),
        ]
    )

    patches_by_name = _patch_srgb_by_name(report)
    if readout_mode == "scanner" and nominal_push and "White 90%" in patches_by_name:
        w90_luma = sum(patches_by_name["White 90%"]) / 3.0
        l_span = col.colorchecker_tonal_l_star_span
        w_min = thresholds.scanner_white90_min_srgb
        w_max = thresholds.scanner_white90_max_srgb
        span_min = thresholds.scanner_tonal_l_star_span_min
        checks.append(
            _check(
                scope=scope,
                pillar="Colorimetry",
                name="Scanned Tone Span",
                passed=(w_min <= w90_luma <= w_max and l_span >= span_min),
                measured=f"W90={w90_luma:.3f}, L*={l_span:.1f}",
                target=f"W90={w_min:.2f}..{w_max:.2f}, L*>={span_min:.0f}",
            )
        )

    if (
        report.neutral_axis_mode == "midgray_anchored"
        and readout_mode == "scanner"
        and nominal_push
        and {"White 90%", "Neutral 8", "Neutral 3.5"} <= set(patches_by_name)
    ):
        w90_rb, w90_grb = _channel_tint(patches_by_name["White 90%"])
        n8_rb, n8_grb = _channel_tint(patches_by_name["Neutral 8"])
        n35_rb, _ = _channel_tint(patches_by_name["Neutral 3.5"])
        hi_rb = max(abs(w90_rb), abs(n8_rb))
        hi_grb = max(abs(w90_grb), abs(n8_grb))
        midsh_rb = abs(n35_rb)
        max_c = col.neutral_max_chroma_ab
        checks.append(
            _check(
                scope=scope,
                pillar="Colorimetry",
                name="Highlight/Shadow Neutral Crossover",
                passed=(
                    hi_rb <= thresholds.crossover_highlight_rb_max
                    and hi_grb <= thresholds.crossover_highlight_grb_max
                    and midsh_rb <= thresholds.crossover_midshadow_rb_max
                    and max_c <= thresholds.crossover_neutral_chroma_max
                ),
                measured=(
                    f"hiRB={hi_rb:.3f}, hiGRB={hi_grb:.4f}, shRB={midsh_rb:.3f}, C*={max_c:.2f}"
                ),
                target=(
                    f"hiRB<={thresholds.crossover_highlight_rb_max:.3f}, "
                    f"hiGRB<={thresholds.crossover_highlight_grb_max:.3f}, "
                    f"shRB<={thresholds.crossover_midshadow_rb_max:.3f}, "
                    f"C*<={thresholds.crossover_neutral_chroma_max:.0f}"
                ),
            )
        )

    planckian = col.planckian_sweep
    if planckian is not None:
        mean_de = planckian.lut_vs_direct_mean_delta_e2000
        max_de = planckian.lut_vs_direct_max_delta_e2000
        checks.extend(
            [
                _check(
                    scope=scope,
                    pillar="Colorimetry",
                    name="Planckian b* Monotonicity",
                    passed=(
                        planckian.is_b_star_monotonic_direct and planckian.is_b_star_monotonic_lut
                    ),
                    measured=(
                        f"dir={planckian.is_b_star_monotonic_direct}, "
                        f"lut={planckian.is_b_star_monotonic_lut}"
                    ),
                    target="True / True",
                ),
                _check(
                    scope=scope,
                    pillar="Colorimetry",
                    name="Planckian LUT vs Direct",
                    passed=(
                        mean_de <= thresholds.planckian_lut_mean_de_max
                        and max_de <= thresholds.planckian_lut_max_de_max
                    ),
                    measured=f"mean={mean_de:.2f}, max={max_de:.2f} dE2000",
                    target=(
                        f"mean<={thresholds.planckian_lut_mean_de_max:.1f}, "
                        f"max<={thresholds.planckian_lut_max_de_max:.1f}"
                    ),
                ),
            ]
        )
    else:
        checks.append(
            _skip(
                scope=scope,
                pillar="Colorimetry",
                name="Planckian b* Monotonicity",
                target="True / True",
                reason="No Planckian sweep",
            )
        )

    dir_audit = col.fourth_layer_dir
    if dir_audit is not None:
        inh_max = thresholds.fourth_layer_neutral_inh_max
        red_min = thresholds.fourth_layer_cyan_red_inh_delta_min
        checks.append(
            _check(
                scope=scope,
                pillar="Colorimetry",
                name="4th-Layer Cyan DIR",
                passed=(
                    dir_audit.neutral_max_inh_abs <= inh_max
                    and dir_audit.cyan_red_inh_delta >= red_min
                ),
                measured=(
                    f"neut_inh={dir_audit.neutral_max_inh_abs:.1e}, "
                    f"cyan_dR={dir_audit.cyan_red_inh_delta:+.3f}"
                ),
                target=f"neut<={inh_max:.0e}, cyan_dR>={red_min:+.3f}",
            )
        )

    return checks


def _darkroom_gates(
    darkroom: DarkroomMatrixStockResult,
    thresholds: GateThresholds,
) -> list[GateCheckResult]:
    """Evaluate push/pull, agitation, and readout darkroom-matrix invariants for one stock."""
    scope = darkroom.stock_key
    checks: list[GateCheckResult] = []

    push_by_stop = {round(pt.push_stops, 2): pt for pt in darkroom.push_points}
    speed_tol = thresholds.darkroom_push1_speed_tol_ev
    if {-1.0, 0.0, 1.0} <= set(push_by_stop):
        pull_pt, nom_pt, push1_pt = push_by_stop[-1.0], push_by_stop[0.0], push_by_stop[1.0]
        speeds_monotonic = all(
            darkroom.push_points[i].speed_shift_ev < darkroom.push_points[i + 1].speed_shift_ev
            for i in range(len(darkroom.push_points) - 1)
        )
        passed = (
            speeds_monotonic
            and abs(push1_pt.speed_shift_ev - 1.0) <= speed_tol
            and pull_pt.gamma_midscale < nom_pt.gamma_midscale < push1_pt.gamma_midscale
        )
        checks.append(
            _check(
                scope=scope,
                pillar="Darkroom Matrix",
                name="Push/Pull Speed & Contrast",
                passed=passed,
                measured=(
                    f"+1EV speed={push1_pt.speed_shift_ev:+.2f}EV, "
                    f"gamma={pull_pt.gamma_midscale:.2f}/{nom_pt.gamma_midscale:.2f}/"
                    f"{push1_pt.gamma_midscale:.2f}"
                ),
                target=f"+1EV speed 1.0+/-{speed_tol:.2f}EV & monotonic gamma",
            )
        )

    agit_by_mode = {pt.agitation: pt for pt in darkroom.agitation_points}
    midgray_tol = thresholds.darkroom_agitation_midgray_tol_od
    if {"rotary", "intermittent", "stand"} <= set(agit_by_mode):
        rotary, intermittent, stand = (
            agit_by_mode["rotary"],
            agit_by_mode["intermittent"],
            agit_by_mode["stand"],
        )
        max_midgray_delta = max(
            abs(pt.midgray_delta_vs_rotary_od) for pt in darkroom.agitation_points
        )
        passed = (
            max_midgray_delta <= midgray_tol
            and stand.mackie_boost_over_optics_5_15
            > intermittent.mackie_boost_over_optics_5_15
            > rotary.mackie_boost_over_optics_5_15
        )
        checks.append(
            _check(
                scope=scope,
                pillar="Darkroom Matrix",
                name="Agitation Mid-Gray & Mackie",
                passed=passed,
                measured=(
                    f"max|dMid|={max_midgray_delta:.3f}OD, "
                    f"lift={rotary.mackie_boost_over_optics_5_15 * 100.0:+.1f}%/"
                    f"{intermittent.mackie_boost_over_optics_5_15 * 100.0:+.1f}%/"
                    f"{stand.mackie_boost_over_optics_5_15 * 100.0:+.1f}%"
                ),
                target=f"|dMid|<={midgray_tol:.2f}OD & stand>interm>rotary",
            )
        )

    readout_by_mode = {point.readout_mode: point for point in darkroom.readout_points}
    is_negative = get_process_profile(darkroom.process).is_negative
    if {"scanner", "lightbox"} <= set(readout_by_mode):
        scanner, lightbox = readout_by_mode["scanner"], readout_by_mode["lightbox"]
        if is_negative:
            lb_r, lb_g, lb_b = lightbox.midgray_srgb
            rb_delta = lb_r - lb_b
            orange_ok = (
                lb_r > lb_g > lb_b and rb_delta >= thresholds.c41_lightbox_orange_rb_delta_min
            )
            scanner_ok = (
                scanner.neutral_srgb_max_spread < thresholds.neutral_srgb_spread_max
                and scanner.primary_max_clipping_hue_twist_deg
                < thresholds.clipping_hue_twist_max_deg
            )
            checks.append(
                _check(
                    scope=scope,
                    pillar="Darkroom Matrix",
                    name="C-41 Scanner Neutral & Orange Lightbox",
                    passed=orange_ok and scanner_ok,
                    measured=(
                        f"scan_neut={scanner.neutral_srgb_max_spread:.4f}, lb_R-B={rb_delta:+.3f}"
                    ),
                    target=(
                        f"scan_neut<{thresholds.neutral_srgb_spread_max:.2f}, "
                        f"lb R>G>B & R-B>={thresholds.c41_lightbox_orange_rb_delta_min:.2f}"
                    ),
                )
            )
        else:
            chroma_lift_min = thresholds.darkroom_scanner_chroma_lift_min
            chroma_lift = (
                scanner.colorchecker_mean_chroma_ratio - lightbox.colorchecker_mean_chroma_ratio
            )
            rails_ok = all(
                pt.neutral_srgb_max_spread < thresholds.neutral_srgb_spread_max
                and pt.primary_max_clipping_hue_twist_deg < thresholds.clipping_hue_twist_max_deg
                for pt in (scanner, lightbox)
            )
            checks.append(
                _check(
                    scope=scope,
                    pillar="Darkroom Matrix",
                    name="Scanner vs Lightbox Lift",
                    passed=chroma_lift >= chroma_lift_min and rails_ok,
                    measured=f"dChroma={chroma_lift:+.3f}",
                    target=f">= +{chroma_lift_min:.2f} & safety rails",
                )
            )

    if darkroom.scan_ev_points:
        lumas = [pt.midgray_luma_srgb for pt in darkroom.scan_ev_points]
        monotonic = all(lumas[i] < lumas[i + 1] for i in range(len(lumas) - 1))
        max_neut = max(pt.neutral_srgb_max_spread for pt in darkroom.scan_ev_points)
        max_peak = max(pt.peak_white_srgb for pt in darkroom.scan_ev_points)
        peak_max = thresholds.darkroom_scan_ev_peak_srgb_max
        cancel_err = darkroom.scan_ev_cancel_1ev_err_srgb
        cancel_tol = thresholds.darkroom_scan_ev_cancel_tol_srgb
        cancel_ok = cancel_err is not None and cancel_err <= cancel_tol
        checks.append(
            _check(
                scope=scope,
                pillar="Darkroom Matrix",
                name="C-41 --scan-ev Monotonicity & Cancel",
                passed=(
                    monotonic
                    and max_neut < thresholds.neutral_srgb_spread_max
                    and max_peak < peak_max
                    and cancel_ok
                ),
                measured=(
                    f"mono={monotonic}, neut={max_neut:.4f}, peak={max_peak:.3f}, "
                    f"cancel1EV={cancel_err if cancel_err is not None else -1.0:.3f}"
                ),
                target=(
                    f"monotonic, neut<{thresholds.neutral_srgb_spread_max:.2f}, "
                    f"peak<{peak_max:.3f}, cancel<={cancel_tol:.2f}"
                ),
            )
        )

    return checks


def _compare_metric(value: float, operator: str, threshold: float) -> bool:
    """Evaluate a declarative numeric comparison operator."""
    if operator == ">=":
        return value >= threshold
    if operator == "<=":
        return value <= threshold
    if operator == ">":
        return value > threshold
    if operator == "<":
        return value < threshold
    if operator == "abs_le":
        return abs(value) <= threshold
    raise ValueError(f"Unsupported cross-stock gate operator '{operator}'")


def _format_rule_target(operator: str, threshold: float) -> str:
    """Format a declarative gate operator and threshold for reporting."""
    if operator == "abs_le":
        return f"|d| <= {threshold:.2f}"
    return f"{operator} {threshold:+.2f}"


def _evaluate_cross_stock_rule(
    rule: CrossStockGateRule,
    comparison: CrossStockSeparationAudit,
    *,
    nominal_push: bool,
    fast_mode: bool = False,
) -> GateCheckResult:
    """Evaluate one declarative cross-stock gate rule against a separation audit."""
    scope = f"{rule.comparison_stock} vs {rule.reference_stock}"
    val1 = float(getattr(comparison, rule.metric))
    active_threshold = (
        rule.fast_threshold if (fast_mode and rule.fast_threshold is not None) else rule.threshold
    )
    target_str = _format_rule_target(rule.operator, active_threshold)
    measured_str = f"{val1:+.3f}"

    if rule.secondary_metric and rule.secondary_operator and rule.secondary_threshold is not None:
        val2 = float(getattr(comparison, rule.secondary_metric))
        secondary_target = _format_rule_target(rule.secondary_operator, rule.secondary_threshold)
        target_str = f"{target_str}, {secondary_target}"
        measured_str = f"{val1:+.2f}, {val2:+.2f}"
        if not nominal_push:
            return _skip(
                scope=scope,
                pillar="Cross-Stock",
                name=rule.name,
                target=target_str,
                reason="Non-nominal push",
            )
        passed = _compare_metric(val1, rule.operator, active_threshold) and _compare_metric(
            val2, rule.secondary_operator, rule.secondary_threshold
        )
    else:
        if not nominal_push:
            return _skip(
                scope=scope,
                pillar="Cross-Stock",
                name=rule.name,
                target=target_str,
                reason="Non-nominal push",
            )
        passed = _compare_metric(val1, rule.operator, active_threshold)

    return _check(
        scope=scope,
        pillar="Cross-Stock",
        name=rule.name,
        passed=passed,
        measured=measured_str,
        target=target_str,
    )


def evaluate_benchmark_gates(
    suite: BenchmarkSuiteReport,
    specs: ReferenceSpecs | None = None,
) -> tuple[GateCheckResult, ...]:
    """Evaluate all datasheet, cross-stock, and darkroom quality gates for a benchmark suite."""
    ref_specs = specs if specs is not None else load_reference_specs()
    thresholds = ref_specs.gate_thresholds
    nominal_push = abs(suite.push_stops) < 1e-6
    nominal_agitation = suite.agitation == "rotary"

    checks: list[GateCheckResult] = []
    for report in suite.stocks:
        checks.extend(
            _stock_gates(
                report,
                ref_specs.datasheets.get(report.stock_key),
                thresholds,
                nominal_push=nominal_push,
                nominal_agitation=nominal_agitation,
                fast_mode=suite.fast_mode,
                readout_mode=suite.readout_mode,
            )
        )

    comp_lookup = {(c.reference_stock, c.comparison_stock): c for c in suite.cross_stock_separation}
    for rule in ref_specs.cross_stock_gates:
        comparison = comp_lookup.get((rule.reference_stock, rule.comparison_stock))
        if comparison is not None:
            checks.append(
                _evaluate_cross_stock_rule(
                    rule, comparison, nominal_push=nominal_push, fast_mode=suite.fast_mode
                )
            )

    for darkroom in suite.darkroom_matrix:
        checks.extend(_darkroom_gates(darkroom, thresholds))

    return tuple(checks)
