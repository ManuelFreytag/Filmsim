"""ColorChecker 24, neutral-axis achromaticity, and saturated-primary gamut-clipping audit."""

from __future__ import annotations

import math
import warnings

import mlx.core as mx
import numpy as np

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import colour

from src.benchmark.sensitometry import MIDGRAY_EXPOSURE, solve_uniform_chemistry
from src.benchmark.specs import (
    ColorimetryAuditResult,
    ColorPatchAudit,
    ReferenceSpecs,
    load_reference_specs,
)
from src.benchmark.synthetic_target import COLORCHECKER_24_LINEAR_SRGB
from src.physics.chemistry import AgitationMode
from src.physics.crystals import CalibratedCrystalParams, simulate_crystals_and_dye_clouds
from src.physics.lightbox import (
    LightboxTables,
    apply_cmy_spectral_lut,
    build_spectral_densitometer,
    gamut_map_linear_rgb,
)
from src.physics.spectral import (
    D65_WHITE_XYZ,
    SRGB_TO_XYZ_D65,
    SpectralTables,
    apply_actinic_spectral_lut,
)
from src.utils.export import linear_to_srgb
from src.utils.stocks import FilmStock

_D65_WHITE_XY = colour.XYZ_to_xy(D65_WHITE_XYZ)


def _xyz_d65_to_lab(xyz: np.ndarray) -> np.ndarray:
    """Convert CIE XYZ (D65, Y=1 white) to CIE 1976 L*a*b* via `colour-science`."""
    return np.asarray(
        colour.XYZ_to_Lab(np.maximum(np.asarray(xyz, dtype=np.float64), 0.0), _D65_WHITE_XY),
        dtype=np.float64,
    )


def _linear_srgb_to_lab(linear_srgb: np.ndarray) -> np.ndarray:
    """Convert linear D65 sRGB triplets to CIE 1976 L*a*b*."""
    return _xyz_d65_to_lab(np.asarray(linear_srgb, dtype=np.float64) @ SRGB_TO_XYZ_D65.T)


def _signed_hue_diff_deg(lab_ref: np.ndarray, lab_test: np.ndarray) -> float:
    """Compute signed CIE Lab hue-angle difference `h(test) - h(ref)` wrapped to `[-180, 180]`."""
    c_ref = math.hypot(float(lab_ref[1]), float(lab_ref[2]))
    c_test = math.hypot(float(lab_test[1]), float(lab_test[2]))
    if c_ref < 1.0 or c_test < 1.0:
        return 0.0
    h_ref = math.degrees(math.atan2(float(lab_ref[2]), float(lab_ref[1])))
    h_test = math.degrees(math.atan2(float(lab_test[2]), float(lab_test[1])))
    return ((h_test - h_ref + 180.0) % 360.0) - 180.0


def measure_colorimetry_audit(
    stock: FilmStock,
    tables: SpectralTables,
    lightbox_tables: LightboxTables,
    calibrated: CalibratedCrystalParams,
    specs: ReferenceSpecs | None = None,
    patch_px: int = 48,
    samples_per_pixel: int = 12,
    seed: int = 20261215,
    push_stops: float = 0.0,
    agitation: AgitationMode = "rotary",
) -> ColorimetryAuditResult:
    """Audit neutral-axis achromaticity, 24-patch ColorChecker response, and gamut clipping.

    Evaluates every patch with isolated uniform Stage 3 inter-image chemistry (IIE) so saturated
    patches express authentic cross-layer iodide color separation without adjacent-patch bleed,
    and compares exact unclipped Beer-Lambert slide colorimetry against hard-clipped sRGB output.
    """
    ref_specs = specs if specs is not None else load_reference_specs()
    densitometer = build_spectral_densitometer(stock, lightbox_tables)

    neutral_evs = np.linspace(-3.5, 2.5, 15, dtype=np.float64)
    neutral_exposures = MIDGRAY_EXPOSURE * np.power(2.0, neutral_evs)

    patch_meta: list[tuple[str, str, np.ndarray]] = []
    for idx, val in enumerate(neutral_exposures):
        patch_meta.append(
            (f"Neutral {neutral_evs[idx]:+.2f} EV", "neutral_ramp", np.array([val, val, val]))
        )
    for idx, name in enumerate(ref_specs.colorchecker_24_names):
        cat = "colorchecker_neutral" if idx >= 18 else "colorchecker_chromatic"
        patch_meta.append((name, cat, COLORCHECKER_24_LINEAR_SRGB[idx].astype(np.float64)))
    for probe in ref_specs.saturated_primary_probes:
        patch_meta.append((probe.name, "saturated_primary", np.array(probe.rgb, dtype=np.float64)))

    n_patches = len(patch_meta)
    in_rgb_strip = np.stack([p[2] for p in patch_meta], axis=0).astype(np.float32)[None, :, :]
    actinic_patches = np.asarray(
        apply_actinic_spectral_lut(in_rgb_strip, tables, input_color_space="srgb")
    )[0]

    neutral_actinic = actinic_patches[: len(neutral_exposures)]
    neutral_actinic_rel_spread = float(
        np.max(
            (np.max(neutral_actinic, axis=1) - np.min(neutral_actinic, axis=1))
            / np.maximum(np.mean(neutral_actinic, axis=1), 1e-6)
        )
    )

    exp_strip = np.empty((patch_px, n_patches * patch_px, 3), dtype=np.float32)
    dev_strip = np.empty((patch_px, n_patches * patch_px), dtype=np.float32)
    inh_strip = np.empty((patch_px, n_patches * patch_px, 3), dtype=np.float32)

    for idx in range(n_patches):
        dev_val, inh_val = solve_uniform_chemistry(
            actinic_patches[idx],
            stock,
            calibrated.base_sensitivities_rgb,
            pixel_pitch_um=5.76,
            push_stops=push_stops,
            agitation=agitation,
        )
        x0, x1 = idx * patch_px, (idx + 1) * patch_px
        exp_strip[:, x0:x1, :] = actinic_patches[idx]
        dev_strip[:, x0:x1] = dev_val
        inh_strip[:, x0:x1, :] = inh_val

    cmy_mx = simulate_crystals_and_dye_clouds(
        actinic_exposure=mx.array(exp_strip),
        dev_activity=mx.array(dev_strip),
        iodide_inhibition=mx.array(inh_strip),
        stock=stock,
        calibrated=calibrated,
        origin_x_um=6000.0,
        origin_y_um=6000.0,
        pixel_pitch_um=5.76,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
    )
    unclipped_disp_mx = apply_cmy_spectral_lut(cmy_mx, lightbox_tables)
    lin_disp_mx = gamut_map_linear_rgb(unclipped_disp_mx, color_space="srgb")
    cmy_strip = np.array(cmy_mx, dtype=np.float32, copy=True)
    lin_disp_strip = np.array(lin_disp_mx, dtype=np.float32, copy=True)
    del cmy_mx, unclipped_disp_mx, lin_disp_mx
    mx.clear_cache()

    srgb_strip = linear_to_srgb(lin_disp_strip)
    margin = max(2, patch_px // 8)

    neutral_srgb_spreads: list[float] = []
    neutral_chromas: list[float] = []
    midgray_srgb = (0.0, 0.0, 0.0)
    reported_patches: list[ColorPatchAudit] = []

    for idx, (name, cat, in_rgb) in enumerate(patch_meta):
        x0 = idx * patch_px + margin
        x1 = (idx + 1) * patch_px - margin
        mean_cmy = np.mean(cmy_strip[margin : patch_px - margin, x0:x1, :], axis=(0, 1))
        mean_lin_disp = np.mean(lin_disp_strip[margin : patch_px - margin, x0:x1, :], axis=(0, 1))
        mean_srgb = np.mean(srgb_strip[margin : patch_px - margin, x0:x1, :], axis=(0, 1))

        unclipped_srgb, unclipped_xyz = densitometer.unclipped_lightbox_srgb_and_xyz(mean_cmy)
        unclipped_srgb_1d = unclipped_srgb[0]
        clipped_lin_1d = np.clip(mean_lin_disp.astype(np.float64), 0.0, 1.0)

        lab_in = _linear_srgb_to_lab(in_rgb)
        lab_unclipped = _xyz_d65_to_lab(unclipped_xyz[0])
        lab_out = _linear_srgb_to_lab(clipped_lin_1d)

        chroma_in = math.hypot(float(lab_in[1]), float(lab_in[2]))
        chroma_out = math.hypot(float(lab_out[1]), float(lab_out[2]))

        if cat == "neutral_ramp":
            neutral_srgb_spreads.append(float(np.max(mean_srgb) - np.min(mean_srgb)))
            neutral_chromas.append(chroma_out)
            continue

        if name == "Neutral 5 (18%)":
            midgray_srgb = (float(mean_srgb[0]), float(mean_srgb[1]), float(mean_srgb[2]))

        is_out_of_gamut = bool(np.any(unclipped_srgb_1d < -1e-4) or np.any(unclipped_srgb_1d > 1.0))
        de2000 = float(colour.delta_E(lab_in, lab_out, method="CIE 2000"))

        reported_patches.append(
            ColorPatchAudit(
                name=name,
                category=cat,
                input_linear_srgb=(float(in_rgb[0]), float(in_rgb[1]), float(in_rgb[2])),
                output_linear_display_rgb=(
                    float(mean_lin_disp[0]),
                    float(mean_lin_disp[1]),
                    float(mean_lin_disp[2]),
                ),
                output_srgb_encoded=(float(mean_srgb[0]), float(mean_srgb[1]), float(mean_srgb[2])),
                unclipped_slide_linear_srgb=(
                    float(unclipped_srgb_1d[0]),
                    float(unclipped_srgb_1d[1]),
                    float(unclipped_srgb_1d[2]),
                ),
                cmy_net_density=(float(mean_cmy[0]), float(mean_cmy[1]), float(mean_cmy[2])),
                delta_e_2000=de2000,
                hue_shift_deg=_signed_hue_diff_deg(lab_in, lab_out),
                clipping_hue_twist_deg=_signed_hue_diff_deg(lab_unclipped, lab_out),
                chroma_in=chroma_in,
                chroma_out=chroma_out,
                is_out_of_srgb_gamut=is_out_of_gamut,
            )
        )

    cc_all = [p for p in reported_patches if p.category.startswith("colorchecker")]
    cc_chrom = [p for p in reported_patches if p.category == "colorchecker_chromatic"]
    primaries = [p for p in reported_patches if p.category == "saturated_primary"]

    cc_hue_abs = [abs(p.hue_shift_deg) for p in cc_chrom]
    cc_chroma_ratios = [p.chroma_out / max(p.chroma_in, 1e-6) for p in cc_chrom]
    prim_hue_abs = [abs(p.hue_shift_deg) for p in primaries]
    prim_clip_twists = [abs(p.clipping_hue_twist_deg) for p in primaries]

    return ColorimetryAuditResult(
        neutral_ramp_exposures=tuple(float(v) for v in neutral_exposures),
        neutral_actinic_max_rel_spread=neutral_actinic_rel_spread,
        neutral_srgb_max_spread=float(max(neutral_srgb_spreads)),
        neutral_max_chroma_ab=float(max(neutral_chromas)),
        midgray_srgb=midgray_srgb,
        colorchecker_mean_delta_e2000=float(np.mean([p.delta_e_2000 for p in cc_all])),
        colorchecker_mean_chroma_ratio=float(np.mean(cc_chroma_ratios)),
        colorchecker_mean_abs_hue_shift_deg=float(np.mean(cc_hue_abs)),
        colorchecker_max_abs_hue_shift_deg=float(max(cc_hue_abs)),
        colorchecker_gamut_clip_rate=float(
            sum(1 for p in cc_all if p.is_out_of_srgb_gamut) / len(cc_all)
        ),
        primary_max_abs_hue_shift_deg=float(max(prim_hue_abs)),
        primary_max_clipping_hue_twist_deg=float(max(prim_clip_twists)),
        primary_gamut_clip_rate=float(
            sum(1 for p in primaries if p.is_out_of_srgb_gamut) / len(primaries)
        ),
        patches=tuple(reported_patches),
    )
