"""Quantitative PASS/FAIL/SKIP gate evaluation against Fujifilm datasheets and physics rails."""

from __future__ import annotations

from src.benchmark.specs import (
    BenchmarkSuiteReport,
    DarkroomMatrixStockResult,
    DatasheetReference,
    GateCheckResult,
    ReferenceSpecs,
    StockBenchmarkReport,
    load_reference_specs,
)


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


def _stock_gates(
    report: StockBenchmarkReport,
    ref: DatasheetReference | None,
    *,
    nominal_push: bool,
    nominal_agitation: bool,
    fast_mode: bool,
) -> list[GateCheckResult]:
    """Evaluate sensitometry, granularity, acutance, and colorimetry gates for one stock."""
    scope = report.stock_key
    checks: list[GateCheckResult] = []

    # Sensitometry
    fit = report.hd.datasheet_fit
    if fit is not None:
        checks.extend(
            [
                _check(
                    scope=scope,
                    pillar="Sensitometry",
                    name="H&D Datasheet RMS",
                    passed=fit.overall_rms_od <= 0.11,
                    measured=f"{fit.overall_rms_od:.3f} OD",
                    target="<= 0.11 OD",
                ),
                _check(
                    scope=scope,
                    pillar="Sensitometry",
                    name="H&D Datasheet Max Err",
                    passed=fit.overall_max_abs_od <= 0.22,
                    measured=f"{fit.overall_max_abs_od:.3f} OD",
                    target="<= 0.22 OD",
                ),
            ]
        )
    else:
        reason = "Nominal push=0 & digitized curve required"
        checks.extend(
            [
                _skip(
                    scope=scope,
                    pillar="Sensitometry",
                    name="H&D Datasheet RMS",
                    target="<= 0.11 OD",
                    reason=reason,
                ),
                _skip(
                    scope=scope,
                    pillar="Sensitometry",
                    name="H&D Datasheet Max Err",
                    target="<= 0.22 OD",
                    reason=reason,
                ),
            ]
        )

    mean_dmax = sum(report.hd.d_max_cmy) / 3.0
    if ref is not None and nominal_push:
        gamma_lo = ref.gamma_low - 0.08
        gamma_hi = ref.gamma_high + 0.08
        checks.extend(
            [
                _check(
                    scope=scope,
                    pillar="Sensitometry",
                    name="Status A Mean D_max",
                    passed=abs(mean_dmax - ref.d_max) <= 0.20,
                    measured=f"{mean_dmax:.2f} OD",
                    target=f"{ref.d_max:.2f} +/- 0.20 OD",
                ),
                _check(
                    scope=scope,
                    pillar="Sensitometry",
                    name="Mid-Scale Gamma",
                    passed=gamma_lo <= report.hd.gamma_midscale <= gamma_hi,
                    measured=f"{report.hd.gamma_midscale:.2f}",
                    target=f"{gamma_lo:.2f}..{gamma_hi:.2f}",
                ),
            ]
        )
    else:
        reason = "No datasheet ref" if ref is None else "Non-nominal push"
        checks.extend(
            [
                _skip(
                    scope=scope,
                    pillar="Sensitometry",
                    name="Status A Mean D_max",
                    measured=f"{mean_dmax:.2f} OD",
                    target="Nominal datasheet target",
                    reason=reason,
                ),
                _skip(
                    scope=scope,
                    pillar="Sensitometry",
                    name="Mid-Scale Gamma",
                    measured=f"{report.hd.gamma_midscale:.2f}",
                    target="Nominal datasheet target",
                    reason=reason,
                ),
            ]
        )

    # Narrowband modern couplers (e.g. Velvia 100's 661.5 nm X-coupler Cyan vs. 620 nm ISO 5-3
    # Status A Red filter) naturally read ~0.33-0.36 OD Status A spread at D=2.5 on a visually
    # neutral gray while neutral_srgb_max_spread stays < 0.01.
    checks.append(
        _check(
            scope=scope,
            pillar="Sensitometry",
            name="Active Channel Balance",
            passed=report.hd.max_channel_mismatch_od <= 0.40,
            measured=f"{report.hd.max_channel_mismatch_od:.3f} OD",
            target="<= 0.40 OD",
        )
    )

    # Granularity
    rms_tol = 2.00 if fast_mode else 1.25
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

    if report.granularity.selwyn_formats:
        apsc_ratio = report.granularity.selwyn_ratio_apsc_to_35mm
        ratio_645 = report.granularity.selwyn_ratio_645_to_35mm
        checks.append(
            _check(
                scope=scope,
                pillar="Granularity",
                name="Selwyn Format Scaling",
                passed=apsc_ratio > 1.15 and 0.45 < ratio_645 < 0.90,
                measured=f"apsc={apsc_ratio:.2f}x, 645={ratio_645:.2f}x",
                target="apsc>1.15, 0.45<645<0.90",
            )
        )
    else:
        checks.append(
            _skip(
                scope=scope,
                pillar="Granularity",
                name="Selwyn Format Scaling",
                target="apsc>1.15, 0.45<645<0.90",
                reason="No Selwyn format samples",
            )
        )

    # Acutance & Optics
    checks.extend(
        [
            _check(
                scope=scope,
                pillar="Acutance & Optics",
                name="Optics Energy Conservation",
                passed=report.mtf.optics_energy_conservation_err < 1e-5,
                measured=f"{report.mtf.optics_energy_conservation_err:.2e}",
                target="< 1e-05",
            ),
            _check(
                scope=scope,
                pillar="Acutance & Optics",
                name="Mackie-Line Boost (5-15 cy/mm)",
                passed=report.mtf.mackie_boost_over_optics_5_15 > 0.015,
                measured=f"{report.mtf.mackie_boost_over_optics_5_15 * 100.0:+.1f}%",
                target="> +1.5%",
            ),
        ]
    )

    if ref is not None and nominal_push and nominal_agitation:
        checks.append(
            _check(
                scope=scope,
                pillar="Acutance & Optics",
                name="MTF50 Resolution",
                passed=abs(report.mtf.mtf_50_freq_cymm - ref.mtf_50_cymm) <= 10.0,
                measured=f"{report.mtf.mtf_50_freq_cymm:.1f} cy/mm",
                target=f"{ref.mtf_50_cymm:.0f} +/- 10 cy/mm",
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

    # Colorimetry & Hard Safety Rails
    col = report.colorimetry
    checks.extend(
        [
            _check(
                scope=scope,
                pillar="Colorimetry",
                name="Neutral Axis Achromaticity",
                passed=(
                    col.neutral_srgb_max_spread < 0.04 and col.neutral_actinic_max_rel_spread < 1e-4
                ),
                measured=(
                    f"sRGB={col.neutral_srgb_max_spread:.4f}, "
                    f"act={col.neutral_actinic_max_rel_spread:.1e}"
                ),
                target="sRGB<0.04, act<1e-04",
            ),
            _check(
                scope=scope,
                pillar="Colorimetry",
                name="Zero Clipping Hue Twist",
                passed=col.primary_max_clipping_hue_twist_deg < 0.50,
                measured=f"{col.primary_max_clipping_hue_twist_deg:.2f} deg",
                target="< 0.50 deg",
            ),
        ]
    )

    planckian = col.planckian_sweep
    if planckian is not None:
        checks.append(
            _check(
                scope=scope,
                pillar="Colorimetry",
                name="Planckian b* Monotonicity",
                passed=planckian.is_b_star_monotonic_direct and planckian.is_b_star_monotonic_lut,
                measured=(
                    f"dir={planckian.is_b_star_monotonic_direct}, "
                    f"lut={planckian.is_b_star_monotonic_lut}"
                ),
                target="True / True",
            )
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

    return checks


def _darkroom_gates(darkroom: DarkroomMatrixStockResult) -> list[GateCheckResult]:
    """Evaluate push/pull, agitation, and readout darkroom-matrix invariants for one stock."""
    scope = darkroom.stock_key
    checks: list[GateCheckResult] = []

    push_by_stop = {round(pt.push_stops, 2): pt for pt in darkroom.push_points}
    if {-1.0, 0.0, 1.0} <= set(push_by_stop):
        pull_pt, nom_pt, push1_pt = push_by_stop[-1.0], push_by_stop[0.0], push_by_stop[1.0]
        speeds_monotonic = all(
            darkroom.push_points[i].speed_shift_ev < darkroom.push_points[i + 1].speed_shift_ev
            for i in range(len(darkroom.push_points) - 1)
        )
        passed = (
            speeds_monotonic
            and abs(push1_pt.speed_shift_ev - 1.0) <= 0.30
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
                target="+1EV speed 1.0+/-0.30EV & monotonic gamma",
            )
        )

    agit_by_mode = {pt.agitation: pt for pt in darkroom.agitation_points}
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
            max_midgray_delta <= 0.02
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
                target="|dMid|<=0.02OD & stand>interm>rotary",
            )
        )

    readout_by_mode = {pt.readout_mode: pt for pt in darkroom.readout_points}
    if {"scanner", "lightbox"} <= set(readout_by_mode):
        scanner, lightbox = readout_by_mode["scanner"], readout_by_mode["lightbox"]
        chroma_lift = (
            scanner.colorchecker_mean_chroma_ratio - lightbox.colorchecker_mean_chroma_ratio
        )
        rails_ok = all(
            pt.neutral_srgb_max_spread < 0.04 and pt.primary_max_clipping_hue_twist_deg < 0.50
            for pt in (scanner, lightbox)
        )
        checks.append(
            _check(
                scope=scope,
                pillar="Darkroom Matrix",
                name="Scanner vs Lightbox Lift",
                passed=chroma_lift >= 0.10 and rails_ok,
                measured=f"dChroma={chroma_lift:+.3f}",
                target=">= +0.10 & safety rails",
            )
        )

    return checks


def evaluate_benchmark_gates(
    suite: BenchmarkSuiteReport,
    specs: ReferenceSpecs | None = None,
) -> tuple[GateCheckResult, ...]:
    """Evaluate all datasheet, cross-stock, and darkroom quality gates for a benchmark suite."""
    ref_specs = specs if specs is not None else load_reference_specs()
    nominal_push = abs(suite.push_stops) < 1e-6
    nominal_agitation = suite.agitation == "rotary"

    checks: list[GateCheckResult] = []
    for report in suite.stocks:
        checks.extend(
            _stock_gates(
                report,
                ref_specs.datasheets.get(report.stock_key),
                nominal_push=nominal_push,
                nominal_agitation=nominal_agitation,
                fast_mode=suite.fast_mode,
            )
        )

    for comparison in suite.cross_stock_separation:
        if comparison.reference_stock != "provia_100f":
            continue
        if comparison.comparison_stock == "velvia_50":
            scope = "velvia_50 vs provia_100f"
            if nominal_push:
                checks.extend(
                    [
                        _check(
                            scope=scope,
                            pillar="Cross-Stock",
                            name="Velvia > Provia Chroma",
                            passed=comparison.delta_mean_chroma_ratio >= 0.06,
                            measured=f"{comparison.delta_mean_chroma_ratio:+.3f}",
                            target=">= +0.06",
                        ),
                        _check(
                            scope=scope,
                            pillar="Cross-Stock",
                            name="Velvia > Provia Contrast & D_max",
                            passed=(
                                comparison.delta_peak_gamma >= 0.20
                                and comparison.delta_d_max_visual >= 0.15
                            ),
                            measured=(
                                f"dGamma={comparison.delta_peak_gamma:+.2f}, "
                                f"dDmax={comparison.delta_d_max_visual:+.2f}"
                            ),
                            target="dGamma>=+0.20, dDmax>=+0.15",
                        ),
                        _check(
                            scope=scope,
                            pillar="Cross-Stock",
                            name="Velvia > Provia RMS Grain",
                            passed=comparison.delta_rms_granularity > 0.0,
                            measured=f"{comparison.delta_rms_granularity:+.2f}",
                            target="> 0.00",
                        ),
                    ]
                )
            else:
                checks.extend(
                    [
                        _skip(
                            scope=scope,
                            pillar="Cross-Stock",
                            name="Velvia > Provia Chroma",
                            target=">= +0.06",
                            reason="Non-nominal push",
                        ),
                        _skip(
                            scope=scope,
                            pillar="Cross-Stock",
                            name="Velvia > Provia Contrast & D_max",
                            target="dGamma>=+0.20, dDmax>=+0.15",
                            reason="Non-nominal push",
                        ),
                        _skip(
                            scope=scope,
                            pillar="Cross-Stock",
                            name="Velvia > Provia RMS Grain",
                            target="> 0.00",
                            reason="Non-nominal push",
                        ),
                    ]
                )
        elif comparison.comparison_stock == "velvia_100":
            scope = "velvia_100 vs provia_100f"
            if nominal_push:
                checks.extend(
                    [
                        _check(
                            scope=scope,
                            pillar="Cross-Stock",
                            name="Velvia 100 > Provia Chroma",
                            passed=comparison.delta_mean_chroma_ratio >= 0.06,
                            measured=f"{comparison.delta_mean_chroma_ratio:+.3f}",
                            target=">= +0.06",
                        ),
                        _check(
                            scope=scope,
                            pillar="Cross-Stock",
                            name="Velvia 100 > Provia Contrast & D_max",
                            passed=(
                                comparison.delta_peak_gamma >= 0.20
                                and comparison.delta_d_max_visual >= 0.05
                            ),
                            measured=(
                                f"dGamma={comparison.delta_peak_gamma:+.2f}, "
                                f"dDmax={comparison.delta_d_max_visual:+.2f}"
                            ),
                            target="dGamma>=+0.20, dDmax>=+0.05",
                        ),
                        _check(
                            scope=scope,
                            pillar="Cross-Stock",
                            name="Velvia 100 Fine Grain (~Provia RMS 8)",
                            passed=abs(comparison.delta_rms_granularity) <= 1.25,
                            measured=f"{comparison.delta_rms_granularity:+.2f}",
                            target="|dRMS| <= 1.25",
                        ),
                    ]
                )
            else:
                checks.extend(
                    [
                        _skip(
                            scope=scope,
                            pillar="Cross-Stock",
                            name="Velvia 100 > Provia Chroma",
                            target=">= +0.06",
                            reason="Non-nominal push",
                        ),
                        _skip(
                            scope=scope,
                            pillar="Cross-Stock",
                            name="Velvia 100 > Provia Contrast & D_max",
                            target="dGamma>=+0.20, dDmax>=+0.05",
                            reason="Non-nominal push",
                        ),
                        _skip(
                            scope=scope,
                            pillar="Cross-Stock",
                            name="Velvia 100 Fine Grain (~Provia RMS 8)",
                            target="|dRMS| <= 1.25",
                            reason="Non-nominal push",
                        ),
                    ]
                )

    for darkroom in suite.darkroom_matrix:
        checks.extend(_darkroom_gates(darkroom))

    return tuple(checks)
