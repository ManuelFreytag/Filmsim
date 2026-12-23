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
    SpectralUpsamplingAuditResult,
    SpectralUpsamplingSetAudit,
    load_reference_specs,
)
from src.benchmark.synthetic_target import COLORCHECKER_24_LINEAR_SRGB
from src.physics.chemistry import AgitationMode
from src.physics.crystals import CalibratedCrystalParams, simulate_crystals_and_dye_clouds
from src.physics.lightbox import (
    LightboxTables,
    apply_cmy_spectral_lut,
    gamut_map_linear_rgb,
)
from src.physics.spectral import (
    D65_WHITE_XYZ,
    SRGB_TO_XYZ_D65,
    XYZ_D65_TO_REC2020,
    SpectralTables,
    _cie_cmfs_and_illuminant,
    apply_actinic_spectral_lut,
)
from src.utils.export import linear_to_srgb
from src.utils.stocks import FilmStock

_D65_WHITE_XY = colour.XYZ_to_xy(D65_WHITE_XYZ)

_PMC_SKIN_FOLIAGE_KEYS: tuple[str, ...] = (
    "Caucasian",
    "Oriental",
    "South Asian",
    "African",
    "Yellow Green",
    "Green Apple",
    "Summer Grass",
    "Bluish Green",
)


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


def _develop_actinic_patches(
    actinic_patches: np.ndarray,
    stock: FilmStock,
    lightbox_tables: LightboxTables,
    calibrated: CalibratedCrystalParams,
    *,
    patch_px: int,
    samples_per_pixel: int,
    seed: int,
    origin_um: float,
    push_stops: float,
    agitation: AgitationMode,
) -> np.ndarray:
    """Develop a list of `(N, 3)` actinic exposure patches through Stages 3-5 into linear sRGB."""
    n_patches = actinic_patches.shape[0]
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
        origin_x_um=origin_um,
        origin_y_um=origin_um,
        pixel_pitch_um=5.76,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
    )
    unclipped_mx = apply_cmy_spectral_lut(cmy_mx, lightbox_tables)
    lin_disp_mx = gamut_map_linear_rgb(unclipped_mx, color_space="srgb")
    lin_disp = np.array(lin_disp_mx, dtype=np.float32, copy=True)
    del cmy_mx, unclipped_mx, lin_disp_mx
    mx.clear_cache()

    margin = max(2, patch_px // 8)
    means = np.empty((n_patches, 3), dtype=np.float64)
    for idx in range(n_patches):
        x0 = idx * patch_px + margin
        x1 = (idx + 1) * patch_px - margin
        means[idx] = np.mean(lin_disp[margin : patch_px - margin, x0:x1, :], axis=(0, 1))
    return np.clip(means, 0.0, 1.0)


def _audit_reflectance_dataset(
    dataset_name: str,
    patch_names: list[str],
    reflectances: np.ndarray,
    stock: FilmStock,
    tables: SpectralTables,
    lightbox_tables: LightboxTables,
    calibrated: CalibratedCrystalParams,
    obs_d65: np.ndarray,
    sens_taking_norm: np.ndarray,
    *,
    patch_px: int,
    samples_per_pixel: int,
    seed: int,
    push_stops: float,
    agitation: AgitationMode,
) -> SpectralUpsamplingSetAudit:
    """Compare direct 36-band actinic exposure vs RGB-upsampled exposure on one dataset."""
    xyz_d65 = reflectances @ obs_d65
    rgb_rec2020 = np.maximum(xyz_d65 @ XYZ_D65_TO_REC2020.T, 0.0).astype(np.float32)

    e_direct = np.maximum(reflectances @ sens_taking_norm.T, 1e-9).astype(np.float32)
    e_upsampled = np.asarray(
        apply_actinic_spectral_lut(rgb_rec2020[None, :, :], tables, input_color_space="rec2020"),
        dtype=np.float32,
    )[0]

    abs_stops = np.abs(
        np.log2(
            np.maximum(e_upsampled.astype(np.float64), 1e-9)
            / np.maximum(e_direct.astype(np.float64), 1e-9)
        )
    )
    mean_rgb = tuple(float(v) for v in np.mean(abs_stops, axis=0))
    rms_rgb = tuple(float(v) for v in np.sqrt(np.mean(abs_stops * abs_stops, axis=0)))
    max_rgb = tuple(float(v) for v in np.max(abs_stops, axis=0))

    lin_direct = _develop_actinic_patches(
        e_direct,
        stock,
        lightbox_tables,
        calibrated,
        patch_px=patch_px,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
        origin_um=7000.0,
        push_stops=push_stops,
        agitation=agitation,
    )
    lin_up = _develop_actinic_patches(
        e_upsampled,
        stock,
        lightbox_tables,
        calibrated,
        patch_px=patch_px,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
        origin_um=7000.0,
        push_stops=push_stops,
        agitation=agitation,
    )

    lab_direct = _linear_srgb_to_lab(lin_direct)
    lab_up = _linear_srgb_to_lab(lin_up)
    de2000 = np.asarray(colour.delta_E(lab_direct, lab_up, method="CIE 2000"), dtype=np.float64)
    worst_idx = int(np.argmax(de2000))

    return SpectralUpsamplingSetAudit(
        dataset_name=dataset_name,
        n_patches=len(patch_names),
        mean_abs_stop_err_rgb=(mean_rgb[0], mean_rgb[1], mean_rgb[2]),
        rms_stop_err_rgb=(rms_rgb[0], rms_rgb[1], rms_rgb[2]),
        max_abs_stop_err_rgb=(max_rgb[0], max_rgb[1], max_rgb[2]),
        mean_abs_stop_err=float(np.mean(abs_stops)),
        rms_stop_err=float(np.sqrt(np.mean(abs_stops * abs_stops))),
        max_abs_stop_err=float(np.max(abs_stops)),
        pipeline_mean_delta_e2000=float(np.mean(de2000)),
        pipeline_rms_delta_e2000=float(np.sqrt(np.mean(de2000 * de2000))),
        pipeline_max_delta_e2000=float(de2000[worst_idx]),
        worst_patch_name=patch_names[worst_idx],
        worst_patch_delta_e2000=float(de2000[worst_idx]),
    )


def measure_spectral_upsampling_ground_truth(
    stock: FilmStock,
    tables: SpectralTables,
    lightbox_tables: LightboxTables,
    calibrated: CalibratedCrystalParams,
    *,
    patch_px: int = 32,
    samples_per_pixel: int = 8,
    seed: int = 20261215,
    push_stops: float = 0.0,
    agitation: AgitationMode = "rotary",
) -> SpectralUpsamplingAuditResult:
    """Measure Stage 1 spectral upsampling error against measured reflectance ground truth.

    Evaluates direct 36-band actinic exposure (`R * I_D55 * S`) vs RGB-upsampled exposure on
    both the 24-patch `ColorChecker N Ohta` and the 8-patch held-out `PMC` skin+foliage set,
    passing paired strips through identical Stage 3-5 crystal coordinates so grain cancels out.
    """
    shape_36 = colour.SpectralShape(380, 730, 10)
    cmfs_36, taking_spd, d65_spd = _cie_cmfs_and_illuminant(stock.illuminant)
    obs_d65 = (d65_spd[:, None] * cmfs_36) / float(np.sum(d65_spd * cmfs_36[:, 1]))

    sens_taking = tables.sensitivity_curves_rgb.astype(np.float64) * taking_spd[None, :]
    sens_taking_norm = sens_taking / np.sum(sens_taking, axis=1, keepdims=True)

    cc_sds = colour.SDS_COLOURCHECKERS["ColorChecker N Ohta"]
    cc_names = list(cc_sds.keys())
    cc_refl = np.stack([cc_sds[k].copy().align(shape_36).values for k in cc_names], axis=0)

    pmc_sds = colour.SDS_COLOURCHECKERS["PMC"]
    sf_names = list(_PMC_SKIN_FOLIAGE_KEYS)
    sf_refl = np.stack([pmc_sds[k].copy().align(shape_36).values for k in sf_names], axis=0)

    cc_audit = _audit_reflectance_dataset(
        "ColorChecker N Ohta (24)",
        cc_names,
        cc_refl,
        stock,
        tables,
        lightbox_tables,
        calibrated,
        obs_d65,
        sens_taking_norm,
        patch_px=patch_px,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
        push_stops=push_stops,
        agitation=agitation,
    )
    sf_audit = _audit_reflectance_dataset(
        "PMC Skin & Foliage (8)",
        sf_names,
        sf_refl,
        stock,
        tables,
        lightbox_tables,
        calibrated,
        obs_d65,
        sens_taking_norm,
        patch_px=patch_px,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
        push_stops=push_stops,
        agitation=agitation,
    )
    return SpectralUpsamplingAuditResult(
        upsampler_id=tables.upsampler_id,
        lut_sha256=tables.lut_sha256,
        colorchecker_24=cc_audit,
        skin_foliage_heldout=sf_audit,
    )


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
    unclipped_disp_strip = np.array(unclipped_disp_mx, dtype=np.float32, copy=True)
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
        mean_cmy = np.mean(
            cmy_strip[margin : patch_px - margin, x0:x1, :], axis=(0, 1), dtype=np.float64
        )
        mean_unclipped = np.mean(
            unclipped_disp_strip[margin : patch_px - margin, x0:x1, :],
            axis=(0, 1),
            dtype=np.float64,
        )
        mean_lin_disp = np.mean(
            lin_disp_strip[margin : patch_px - margin, x0:x1, :], axis=(0, 1), dtype=np.float64
        )
        mean_srgb = np.mean(
            srgb_strip[margin : patch_px - margin, x0:x1, :], axis=(0, 1), dtype=np.float64
        )

        clipped_lin_1d = np.clip(mean_lin_disp, 0.0, 1.0)

        lab_in = _linear_srgb_to_lab(in_rgb)
        lab_unclipped = _linear_srgb_to_lab(mean_unclipped)
        lab_out = _linear_srgb_to_lab(clipped_lin_1d)

        chroma_in = math.hypot(float(lab_in[1]), float(lab_in[2]))
        chroma_out = math.hypot(float(lab_out[1]), float(lab_out[2]))

        if cat == "neutral_ramp":
            neutral_srgb_spreads.append(float(np.max(mean_srgb) - np.min(mean_srgb)))
            neutral_chromas.append(chroma_out)
            continue

        if name == "Neutral 5 (18%)":
            midgray_srgb = (float(mean_srgb[0]), float(mean_srgb[1]), float(mean_srgb[2]))

        is_out_of_gamut = bool(np.any(mean_unclipped < -1e-4) or np.any(mean_unclipped > 1.0))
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
                    float(mean_unclipped[0]),
                    float(mean_unclipped[1]),
                    float(mean_unclipped[2]),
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

    spectral_upsampling = measure_spectral_upsampling_ground_truth(
        stock,
        tables,
        lightbox_tables,
        calibrated,
        patch_px=min(patch_px, 32),
        samples_per_pixel=min(samples_per_pixel, 8),
        seed=seed,
        push_stops=push_stops,
        agitation=agitation,
    )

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
        spectral_upsampling=spectral_upsampling,
    )
