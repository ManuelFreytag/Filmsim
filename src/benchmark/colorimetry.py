"""ColorChecker 24, neutral-axis achromaticity, and saturated-primary gamut-clipping audit."""

from __future__ import annotations

import math
import warnings
from dataclasses import replace

import mlx.core as mx
import numpy as np

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import colour

from src.benchmark.it8 import measure_dye_space_it8_check
from src.benchmark.sensitometry import (
    MIDGRAY_EXPOSURE,
    develop_uniform_patch_strip,
    solve_uniform_chemistry,
)
from src.benchmark.specs import (
    ColorimetryAuditResult,
    ColorPatchAudit,
    FourthLayerDIRAuditResult,
    MemoryColorSectorAudit,
    PlanckianSweepAuditResult,
    PlanckianTemperaturePoint,
    ReferenceSpecs,
    SpectralUpsamplingAuditResult,
    SpectralUpsamplingSectorError,
    SpectralUpsamplingSetAudit,
    load_reference_specs,
)
from src.physics.chemistry import AgitationMode
from src.physics.crystals import CalibratedCrystalParams
from src.physics.readout import (
    ReadoutTables,
    apply_cmy_spectral_lut,
    gamut_map_linear_rgb,
)
from src.physics.spectral import (
    SpectralTables,
    _cie_cmfs_and_illuminant,
    apply_actinic_spectral_lut,
)
from src.utils.colorimetry import (
    D65_WHITE_XYZ,
    SRGB_TO_XYZ_D65,
    XYZ_D65_TO_REC2020,
    bradford_cat_matrix,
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


def _develop_actinic_patches(
    actinic_patches: np.ndarray,
    stock: FilmStock,
    readout_tables: ReadoutTables,
    calibrated: CalibratedCrystalParams,
    *,
    patch_px: int,
    samples_per_pixel: int,
    seed: int,
    origin_um: float,
    push_stops: float,
    agitation: AgitationMode,
    scan_ev: float = 0.0,
) -> np.ndarray:
    """Develop a list of `(N, 3|4)` actinic exposure patches through Stages 3-5 into linear sRGB."""
    n_patches = actinic_patches.shape[0]
    cmy_mx = develop_uniform_patch_strip(
        actinic_patches,
        stock,
        calibrated,
        patch_px=patch_px,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
        origin_um=origin_um,
        pixel_pitch_um=5.76,
        push_stops=push_stops,
        agitation=agitation,
    )
    unclipped_mx = apply_cmy_spectral_lut(cmy_mx, readout_tables, scan_ev=scan_ev)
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


def _compute_sector_breakdown(
    *,
    patch_names: list[str],
    abs_stops: np.ndarray,
    de2000: np.ndarray,
    sector_order: list[str],
    patch_to_sector: dict[str, str],
) -> tuple[SpectralUpsamplingSectorError, ...]:
    """Aggregate Stage 1 spectral upsampling stop and dE2000 errors by memory-color sector."""
    buckets: dict[str, list[int]] = {}
    for idx, name in enumerate(patch_names):
        sector = patch_to_sector.get(name.strip().lower())
        if sector is not None:
            buckets.setdefault(sector, []).append(idx)

    results: list[SpectralUpsamplingSectorError] = []
    for sector in sector_order:
        indices = buckets.get(sector)
        if not indices:
            continue
        sec_stops = abs_stops[indices]
        sec_de = de2000[indices]
        worst_local = int(np.argmax(sec_de))
        worst_idx = indices[worst_local]
        results.append(
            SpectralUpsamplingSectorError(
                sector=sector,
                n_patches=len(indices),
                rms_stop_err=float(np.sqrt(np.mean(sec_stops * sec_stops))),
                max_abs_stop_err=float(np.max(sec_stops)),
                pipeline_mean_delta_e2000=float(np.mean(sec_de)),
                pipeline_max_delta_e2000=float(sec_de[worst_local]),
                worst_patch_name=patch_names[worst_idx],
            )
        )
    return tuple(results)


def _audit_reflectance_dataset(
    dataset_name: str,
    *,
    patch_names: list[str],
    reflectances: np.ndarray,
    stock: FilmStock,
    tables: SpectralTables,
    lightbox_tables: ReadoutTables,
    calibrated: CalibratedCrystalParams,
    obs_d65: np.ndarray,
    sens_taking_norm: np.ndarray,
    illuminant: str = "D65",
    sector_order: list[str] | None = None,
    patch_to_sector: dict[str, str] | None = None,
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

    abs_stops_all = np.abs(
        np.log2(
            np.maximum(e_upsampled.astype(np.float64), 1e-9)
            / np.maximum(e_direct.astype(np.float64), 1e-9)
        )
    )
    abs_stops_rgb = abs_stops_all[:, :3]
    mean_rgb = tuple(float(v) for v in np.mean(abs_stops_rgb, axis=0))
    rms_rgb = tuple(float(v) for v in np.sqrt(np.mean(abs_stops_rgb * abs_stops_rgb, axis=0)))
    max_rgb = tuple(float(v) for v in np.max(abs_stops_rgb, axis=0))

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

    sectors = (
        _compute_sector_breakdown(
            patch_names=patch_names,
            abs_stops=abs_stops_all,
            de2000=de2000,
            sector_order=sector_order,
            patch_to_sector=patch_to_sector,
        )
        if sector_order and patch_to_sector
        else ()
    )

    return SpectralUpsamplingSetAudit(
        dataset_name=dataset_name,
        n_patches=len(patch_names),
        mean_abs_stop_err_rgb=(mean_rgb[0], mean_rgb[1], mean_rgb[2]),
        rms_stop_err_rgb=(rms_rgb[0], rms_rgb[1], rms_rgb[2]),
        max_abs_stop_err_rgb=(max_rgb[0], max_rgb[1], max_rgb[2]),
        mean_abs_stop_err=float(np.mean(abs_stops_all)),
        rms_stop_err=float(np.sqrt(np.mean(abs_stops_all * abs_stops_all))),
        max_abs_stop_err=float(np.max(abs_stops_all)),
        pipeline_mean_delta_e2000=float(np.mean(de2000)),
        pipeline_rms_delta_e2000=float(np.sqrt(np.mean(de2000 * de2000))),
        pipeline_max_delta_e2000=float(de2000[worst_idx]),
        worst_patch_name=patch_names[worst_idx],
        worst_patch_delta_e2000=float(de2000[worst_idx]),
        illuminant=illuminant,
        sector_breakdown=sectors,
    )


def measure_spectral_upsampling_ground_truth(
    stock: FilmStock,
    tables: SpectralTables,
    lightbox_tables: ReadoutTables,
    calibrated: CalibratedCrystalParams,
    *,
    specs: ReferenceSpecs | None = None,
    patch_px: int = 32,
    samples_per_pixel: int = 8,
    seed: int = 20261215,
    push_stops: float = 0.0,
    agitation: AgitationMode = "rotary",
) -> SpectralUpsamplingAuditResult:
    """Measure Stage 1 spectral upsampling error against measured reflectance ground truth.

    Evaluates direct 36-band actinic exposure vs RGB-upsampled exposure on `ColorChecker N Ohta`
    (under D65, Illuminant A tungsten, and narrowband FL11) plus the held-out `PMC` skin+foliage
    set, breaking down errors by memory-color sector with matched crystal coordinates so grain
    cancels out.
    """
    ref_specs = specs if specs is not None else load_reference_specs()
    cc_sector_order = list(ref_specs.memory_color_sectors.keys())
    cc_sector_lookup = {
        name.strip().lower(): sector
        for sector, names in ref_specs.memory_color_sectors.items()
        for name in names
    }
    pmc_sector_order = ["skin_tones", "foliage"]

    shape_36 = colour.SpectralShape(380, 730, 10)
    cmfs_36, taking_spd, d65_spd = _cie_cmfs_and_illuminant(stock.taking_illuminant)
    obs_d65 = (d65_spd[:, None] * cmfs_36) / float(np.sum(d65_spd * cmfs_36[:, 1]))

    sens_raw = tables.sensitivity_curves.astype(np.float64)
    sens_taking = sens_raw * taking_spd[None, :]
    sens_taking_norm = sens_taking / np.sum(sens_taking, axis=1, keepdims=True)

    cc_sds = colour.SDS_COLOURCHECKERS["ColorChecker N Ohta"]
    cc_names = list(cc_sds.keys())
    cc_refl = np.stack([cc_sds[k].copy().align(shape_36).values for k in cc_names], axis=0)

    pmc_sds = colour.SDS_COLOURCHECKERS["PMC"]
    pmc_sector_lookup = {
        name.strip().lower(): sector for name, sector in ref_specs.pmc_skin_foliage_sectors.items()
    }
    sf_names = list(ref_specs.pmc_skin_foliage_sectors.keys())
    sf_refl = np.stack([pmc_sds[k].copy().align(shape_36).values for k in sf_names], axis=0)

    cc_audit = _audit_reflectance_dataset(
        "ColorChecker N Ohta (24)",
        patch_names=cc_names,
        reflectances=cc_refl,
        stock=stock,
        tables=tables,
        lightbox_tables=lightbox_tables,
        calibrated=calibrated,
        obs_d65=obs_d65,
        sens_taking_norm=sens_taking_norm,
        illuminant="D65",
        sector_order=cc_sector_order,
        patch_to_sector=cc_sector_lookup,
        patch_px=patch_px,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
        push_stops=push_stops,
        agitation=agitation,
    )
    sf_audit = _audit_reflectance_dataset(
        "PMC Skin & Foliage (8)",
        patch_names=sf_names,
        reflectances=sf_refl,
        stock=stock,
        tables=tables,
        lightbox_tables=lightbox_tables,
        calibrated=calibrated,
        obs_d65=obs_d65,
        sens_taking_norm=sens_taking_norm,
        illuminant="D65",
        sector_order=pmc_sector_order,
        patch_to_sector=pmc_sector_lookup,
        patch_px=patch_px,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
        push_stops=push_stops,
        agitation=agitation,
    )

    non_d65_audits: list[SpectralUpsamplingSetAudit] = []
    for illum_key, label in (("A", "Illum A (2856K)"), ("FL11", "FL11 (Narrowband)")):
        illum_spd = colour.SDS_ILLUMINANTS[illum_key].copy().align(shape_36).values
        illum_obs = (illum_spd[:, None] * cmfs_36) / float(np.sum(illum_spd * cmfs_36[:, 1]))
        white_xyz = np.sum(illum_obs, axis=0)
        white_xyz = white_xyz / max(float(white_xyz[1]), 1e-12)
        cat_to_d65 = bradford_cat_matrix(white_xyz, D65_WHITE_XYZ)
        obs_illum_d65 = illum_obs @ cat_to_d65.T

        sens_illum = sens_raw * illum_spd[None, :]
        sens_illum_norm = sens_illum / np.sum(sens_illum, axis=1, keepdims=True)
        non_d65_audits.append(
            _audit_reflectance_dataset(
                f"ColorChecker N Ohta (24) @ {label}",
                patch_names=cc_names,
                reflectances=cc_refl,
                stock=stock,
                tables=tables,
                lightbox_tables=lightbox_tables,
                calibrated=calibrated,
                obs_d65=obs_illum_d65,
                sens_taking_norm=sens_illum_norm,
                illuminant=label,
                sector_order=cc_sector_order,
                patch_to_sector=cc_sector_lookup,
                patch_px=patch_px,
                samples_per_pixel=samples_per_pixel,
                seed=seed,
                push_stops=push_stops,
                agitation=agitation,
            )
        )

    return SpectralUpsamplingAuditResult(
        upsampler_id=tables.upsampler_id,
        lut_sha256=tables.lut_sha256,
        colorchecker_24=cc_audit,
        skin_foliage_heldout=sf_audit,
        non_d65_illuminants=tuple(non_d65_audits),
    )


def _max_polyline_bend_deg(
    ab_points: np.ndarray, temperatures_k: tuple[float, ...]
) -> tuple[float, float]:
    """Compute maximum interior turning angle (degrees) along a 2D CIE `(a*, b*)` trajectory."""
    max_angle = 0.0
    max_temp = temperatures_k[0]
    for idx in range(1, len(temperatures_k) - 1):
        seg_prev = ab_points[idx] - ab_points[idx - 1]
        seg_next = ab_points[idx + 1] - ab_points[idx]
        len_prev = math.hypot(float(seg_prev[0]), float(seg_prev[1]))
        len_next = math.hypot(float(seg_next[0]), float(seg_next[1]))
        if len_prev < 1e-6 or len_next < 1e-6:
            continue
        cos_a = max(-1.0, min(1.0, float(np.dot(seg_prev, seg_next)) / (len_prev * len_next)))
        angle = math.degrees(math.acos(cos_a))
        if angle > max_angle:
            max_angle = angle
            max_temp = temperatures_k[idx]
    return max_angle, max_temp


def _taking_illuminant_kelvin(taking_illuminant: str) -> float:
    """Resolve a stock's taking illuminant tag (e.g. `'D55'`, `'3200K'`) to Kelvin."""
    key = taking_illuminant.strip().upper()
    if key.endswith("K"):
        try:
            kelvin = float(key[:-1])
        except ValueError:
            kelvin = 0.0
        if kelvin > 0.0:
            return kelvin
    if key == "D65":
        return 6500.0
    if key == "D50":
        return 5000.0
    return 5500.0


def measure_planckian_sweep(
    stock: FilmStock,
    tables: SpectralTables,
    readout_tables: ReadoutTables,
    calibrated: CalibratedCrystalParams,
    *,
    temperatures_k: tuple[float, ...] | None = None,
    reference_white_k: float | None = None,
    patch_px: int = 32,
    samples_per_pixel: int = 8,
    seed: int = 20261215,
    push_stops: float = 0.0,
    agitation: AgitationMode = "rotary",
    scan_ev: float = 0.0,
) -> PlanckianSweepAuditResult:
    """Sweep blackbody illuminants (2700 K–12000 K) anchored to `stock.taking_illuminant`.

    Compares direct 36-band emulsion exposure against Stage 1 RGB-upsampled LUT exposure under
    `--wb daylight` adaptation (reference white -> D65 neutral), checking smooth warm-to-cool
    progression, reference neutrality, and absence of chromaticity kinks.
    """
    resolved_ref_k = (
        float(reference_white_k)
        if reference_white_k is not None
        else _taking_illuminant_kelvin(stock.taking_illuminant)
    )
    active_temperatures_k = (
        temperatures_k
        if temperatures_k is not None
        else load_reference_specs().planckian_temperatures_k
    )
    shape_36 = colour.SpectralShape(380, 730, 10)
    cmfs_36, _, _ = _cie_cmfs_and_illuminant(stock.illuminant)
    bb_ref = colour.sd_blackbody(resolved_ref_k, shape=shape_36).values.astype(np.float64)
    cmfs_norm = cmfs_36 / float(np.sum(bb_ref * cmfs_36[:, 1]))
    white_ref_xyz = bb_ref @ cmfs_norm
    cat_ref_to_d65 = bradford_cat_matrix(white_ref_xyz, D65_WHITE_XYZ)

    sens_raw = tables.sensitivity_curves.astype(np.float64)
    ref_actinic = bb_ref @ sens_raw.T

    n_temps = len(active_temperatures_k)
    n_ch = sens_raw.shape[0]
    e_direct = np.empty((n_temps, n_ch), dtype=np.float32)
    rgb_rec2020 = np.empty((n_temps, 3), dtype=np.float32)

    for idx, temp_k in enumerate(active_temperatures_k):
        spd_t = colour.sd_blackbody(temp_k, shape=shape_36).values.astype(np.float64)
        y_t = float(np.sum(spd_t * cmfs_norm[:, 1]))
        spd_y018 = spd_t * (MIDGRAY_EXPOSURE / max(y_t, 1e-12))
        e_direct[idx] = np.maximum((spd_y018 @ sens_raw.T) / ref_actinic, 1e-9).astype(np.float32)

        xyz_t = spd_y018 @ cmfs_norm
        xyz_d65 = xyz_t @ cat_ref_to_d65.T
        rgb_rec2020[idx] = np.maximum(xyz_d65 @ XYZ_D65_TO_REC2020.T, 0.0).astype(np.float32)

    e_lut = np.asarray(
        apply_actinic_spectral_lut(rgb_rec2020[None, :, :], tables, input_color_space="rec2020"),
        dtype=np.float32,
    )[0]

    lin_direct = _develop_actinic_patches(
        e_direct,
        stock,
        readout_tables,
        calibrated,
        patch_px=patch_px,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
        origin_um=8500.0,
        push_stops=push_stops,
        agitation=agitation,
        scan_ev=scan_ev,
    )
    lin_lut = _develop_actinic_patches(
        e_lut,
        stock,
        readout_tables,
        calibrated,
        patch_px=patch_px,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
        origin_um=8500.0,
        push_stops=push_stops,
        agitation=agitation,
        scan_ev=scan_ev,
    )

    srgb_direct = linear_to_srgb(lin_direct.astype(np.float32))
    srgb_lut = linear_to_srgb(lin_lut.astype(np.float32))
    lab_direct = _linear_srgb_to_lab(lin_direct)
    lab_lut = _linear_srgb_to_lab(lin_lut)
    de2000 = np.asarray(colour.delta_E(lab_direct, lab_lut, method="CIE 2000"), dtype=np.float64)

    points = tuple(
        PlanckianTemperaturePoint(
            temperature_k=float(temp_k),
            direct_srgb=(
                float(srgb_direct[idx, 0]),
                float(srgb_direct[idx, 1]),
                float(srgb_direct[idx, 2]),
            ),
            lut_srgb=(
                float(srgb_lut[idx, 0]),
                float(srgb_lut[idx, 1]),
                float(srgb_lut[idx, 2]),
            ),
            direct_lab=(
                float(lab_direct[idx, 0]),
                float(lab_direct[idx, 1]),
                float(lab_direct[idx, 2]),
            ),
            lut_lab=(
                float(lab_lut[idx, 0]),
                float(lab_lut[idx, 1]),
                float(lab_lut[idx, 2]),
            ),
            lut_vs_direct_delta_e2000=float(de2000[idx]),
        )
        for idx, temp_k in enumerate(active_temperatures_k)
    )

    ref_idx = int(np.argmin([abs(t - resolved_ref_k) for t in active_temperatures_k]))
    neut_direct_c = math.hypot(float(lab_direct[ref_idx, 1]), float(lab_direct[ref_idx, 2]))
    neut_lut_c = math.hypot(float(lab_lut[ref_idx, 1]), float(lab_lut[ref_idx, 2]))
    neut_lut_spread = float(np.max(srgb_lut[ref_idx]) - np.min(srgb_lut[ref_idx]))

    direct_bend, direct_bend_t = _max_polyline_bend_deg(lab_direct[:, 1:3], active_temperatures_k)
    lut_bend, lut_bend_t = _max_polyline_bend_deg(lab_lut[:, 1:3], active_temperatures_k)

    # Un-inverted C-41 lightbox negatives have reversed warm/cool b* polarity
    inverted_polarity = stock.is_negative and readout_tables.readout_mode == "lightbox"
    b_diff_direct = np.diff(lab_direct[:, 2])
    b_diff_lut = np.diff(lab_lut[:, 2])
    is_mono_direct = bool(np.all(b_diff_direct > 0.0 if inverted_polarity else b_diff_direct < 0.0))
    is_mono_lut = bool(np.all(b_diff_lut > 0.0 if inverted_polarity else b_diff_lut < 0.0))

    return PlanckianSweepAuditResult(
        temperatures_k=tuple(float(t) for t in active_temperatures_k),
        reference_white_k=resolved_ref_k,
        points=points,
        neutral_5500k_direct_chroma_ab=neut_direct_c,
        neutral_5500k_lut_chroma_ab=neut_lut_c,
        neutral_5500k_lut_srgb_spread=neut_lut_spread,
        direct_max_bend_deg=direct_bend,
        direct_max_bend_temp_k=direct_bend_t,
        lut_max_bend_deg=lut_bend,
        lut_max_bend_temp_k=lut_bend_t,
        lut_vs_direct_mean_delta_e2000=float(np.mean(de2000)),
        lut_vs_direct_max_delta_e2000=float(np.max(de2000)),
        is_b_star_monotonic_direct=is_mono_direct,
        is_b_star_monotonic_lut=is_mono_lut,
    )


def _compute_sector_audits(
    patches: list[ColorPatchAudit],
    memory_color_sectors: dict[str, tuple[str, ...]],
    patch_l_stars: dict[str, tuple[float, float]],
) -> tuple[MemoryColorSectorAudit, ...]:
    """Aggregate hue, chroma, and tonal L* behavior over declarative memory-color sectors."""
    by_name = {p.name.strip().lower(): p for p in patches if p.category == "colorchecker_chromatic"}
    audits: list[MemoryColorSectorAudit] = []
    for sector, names in memory_color_sectors.items():
        matched = [by_name[n.strip().lower()] for n in names if n.strip().lower() in by_name]
        if not matched:
            continue
        chroma_ratios = [p.chroma_out / max(p.chroma_in, 1e-6) for p in matched]
        hue_shifts = [p.hue_shift_deg for p in matched]
        l_pairs = [patch_l_stars[p.name.strip().lower()] for p in matched]
        l_out = [l_dst for _, l_dst in l_pairs]
        delta_l = [l_dst - l_src for l_src, l_dst in l_pairs]
        audits.append(
            MemoryColorSectorAudit(
                sector=sector,
                n_patches=len(matched),
                mean_chroma_ratio=float(np.mean(chroma_ratios)),
                mean_hue_shift_deg=float(np.mean(hue_shifts)),
                mean_abs_hue_shift_deg=float(np.mean([abs(h) for h in hue_shifts])),
                mean_delta_l_star=float(np.mean(delta_l)),
                tonal_l_star_span=float(max(l_out) - min(l_out)),
            )
        )
    return tuple(audits)


def measure_fourth_layer_dir_audit(
    stock: FilmStock,
    tables: SpectralTables,
    readout_tables: ReadoutTables,
    calibrated: CalibratedCrystalParams,
    *,
    patch_px: int = 32,
    samples_per_pixel: int = 8,
    seed: int = 20261215,
    push_stops: float = 0.0,
    agitation: AgitationMode = "rotary",
    scan_ev: float = 0.0,
) -> FourthLayerDIRAuditResult | None:
    """Verify 4th cyan-layer DIR chemistry: neutral invariance and cyan Red/Green inhibition."""
    if not stock.has_fourth_layer:
        return None

    probes = np.array([[0.18, 0.18, 0.18], [0.02, 0.45, 0.55]], dtype=np.float32)
    actinic = np.asarray(
        apply_actinic_spectral_lut(probes[None, :, :], tables, input_color_space="srgb"),
        dtype=np.float32,
    )[0]

    stock_off = replace(
        stock, chemistry=replace(stock.chemistry, cyan_4th_dir_weights=(0.0, 0.0, 0.0))
    )
    _, inh_neut_on = solve_uniform_chemistry(
        actinic[0],
        stock=stock,
        base_sensitivities_rgb=calibrated.base_sensitivities_rgb,
        push_stops=push_stops,
        agitation=agitation,
    )
    _, inh_cyan_on = solve_uniform_chemistry(
        actinic[1],
        stock=stock,
        base_sensitivities_rgb=calibrated.base_sensitivities_rgb,
        push_stops=push_stops,
        agitation=agitation,
    )
    _, inh_cyan_off = solve_uniform_chemistry(
        actinic[1],
        stock=stock_off,
        base_sensitivities_rgb=calibrated.base_sensitivities_rgb,
        push_stops=push_stops,
        agitation=agitation,
    )

    lin_on = _develop_actinic_patches(
        actinic,
        stock,
        readout_tables,
        calibrated,
        patch_px=patch_px,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
        origin_um=9200.0,
        push_stops=push_stops,
        agitation=agitation,
        scan_ev=scan_ev,
    )
    lin_off = _develop_actinic_patches(
        actinic,
        stock_off,
        readout_tables,
        calibrated,
        patch_px=patch_px,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
        origin_um=9200.0,
        push_stops=push_stops,
        agitation=agitation,
        scan_ev=scan_ev,
    )
    srgb_on = linear_to_srgb(lin_on.astype(np.float32))
    srgb_off = linear_to_srgb(lin_off.astype(np.float32))
    lab_on = _linear_srgb_to_lab(lin_on)
    lab_off = _linear_srgb_to_lab(lin_off)
    cyan_de = float(colour.delta_E(lab_on[1], lab_off[1], method="CIE 2000"))

    return FourthLayerDIRAuditResult(
        neutral_max_srgb_delta=float(np.max(np.abs(srgb_on[0] - srgb_off[0]))),
        neutral_max_inh_abs=float(np.max(np.abs(inh_neut_on))),
        cyan_fourth_layer_to_red_ratio=float(actinic[1, 3] / max(float(actinic[1, 0]), 1e-6)),
        cyan_red_inh_delta=float(inh_cyan_on[0] - inh_cyan_off[0]),
        cyan_green_inh_delta=float(inh_cyan_on[1] - inh_cyan_off[1]),
        cyan_srgb_delta_e2000=cyan_de,
    )


def measure_colorimetry_audit(
    stock: FilmStock,
    tables: SpectralTables,
    readout_tables: ReadoutTables,
    calibrated: CalibratedCrystalParams,
    *,
    specs: ReferenceSpecs | None = None,
    patch_px: int = 48,
    samples_per_pixel: int = 12,
    seed: int = 20261215,
    push_stops: float = 0.0,
    agitation: AgitationMode = "rotary",
    scan_ev: float = 0.0,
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
        patch_meta.append(
            (name, cat, ref_specs.colorchecker_24_linear_srgb[idx].astype(np.float64))
        )
    for probe in ref_specs.saturated_primary_probes:
        patch_meta.append((probe.name, "saturated_primary", np.array(probe.rgb, dtype=np.float64)))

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

    cmy_mx = develop_uniform_patch_strip(
        actinic_patches,
        stock,
        calibrated,
        patch_px=patch_px,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
        origin_um=6000.0,
        pixel_pitch_um=5.76,
        push_stops=push_stops,
        agitation=agitation,
    )
    unclipped_disp_mx = apply_cmy_spectral_lut(cmy_mx, readout_tables, scan_ev=scan_ev)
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
    patch_l_stars: dict[str, tuple[float, float]] = {}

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
        patch_l_stars[name.strip().lower()] = (float(lab_in[0]), float(lab_out[0]))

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
                unclipped_linear_srgb=(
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
    cc_l_stars = [patch_l_stars[p.name.strip().lower()][1] for p in cc_all]
    tonal_l_star_span = float(max(cc_l_stars) - min(cc_l_stars)) if cc_l_stars else 0.0
    sector_audits = _compute_sector_audits(
        reported_patches, ref_specs.memory_color_sectors, patch_l_stars
    )
    prim_hue_abs = [abs(p.hue_shift_deg) for p in primaries]
    prim_clip_twists = [abs(p.clipping_hue_twist_deg) for p in primaries]

    spectral_upsampling = measure_spectral_upsampling_ground_truth(
        stock,
        tables,
        readout_tables,
        calibrated,
        specs=ref_specs,
        patch_px=min(patch_px, 32),
        samples_per_pixel=min(samples_per_pixel, 8),
        seed=seed,
        push_stops=push_stops,
        agitation=agitation,
    )
    planckian_sweep = measure_planckian_sweep(
        stock,
        tables,
        readout_tables,
        calibrated,
        patch_px=min(patch_px, 32),
        samples_per_pixel=min(samples_per_pixel, 8),
        seed=seed,
        push_stops=push_stops,
        agitation=agitation,
        scan_ev=scan_ev,
    )
    dye_space_check = measure_dye_space_it8_check(stock, readout_tables)
    fourth_layer_dir = measure_fourth_layer_dir_audit(
        stock,
        tables,
        readout_tables,
        calibrated,
        patch_px=min(patch_px, 32),
        samples_per_pixel=min(samples_per_pixel, 8),
        seed=seed,
        push_stops=push_stops,
        agitation=agitation,
        scan_ev=scan_ev,
    )

    if stock.neutral_axis_mode == "midgray_anchored":
        mid_spread = float(max(midgray_srgb) - min(midgray_srgb))
        reported_neutral_spread = mid_spread
    else:
        reported_neutral_spread = float(max(neutral_srgb_spreads))

    return ColorimetryAuditResult(
        neutral_ramp_exposures=tuple(float(v) for v in neutral_exposures),
        neutral_actinic_max_rel_spread=neutral_actinic_rel_spread,
        neutral_srgb_max_spread=reported_neutral_spread,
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
        colorchecker_tonal_l_star_span=tonal_l_star_span,
        sector_audits=sector_audits,
        planckian_sweep=planckian_sweep,
        dye_space_check=dye_space_check,
        fourth_layer_dir=fourth_layer_dir,
    )
