"""Optional external IT8.7/1 CGATS.5 dye-space cross-check (user-cached, never vendored)."""

from __future__ import annotations

import hashlib
import math
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import colour

from src.benchmark.specs import DyeSpaceIT8CheckResult
from src.physics.readout import ReadoutTables, build_spectral_densitometer
from src.physics.spectral_luts import filmsim_cache_dir
from src.utils.colorimetry import (
    D65_WHITE_XYZ,
    bradford_cat_matrix,
)
from src.utils.stocks import DyeSpaceReferenceSpec, FilmStock

_D50_WHITE_XYZ = np.array([0.96422, 1.00000, 0.82521], dtype=np.float64)
_D50_WHITE_XY = colour.XYZ_to_xy(_D50_WHITE_XYZ)
_D65_WHITE_XY = colour.XYZ_to_xy(D65_WHITE_XYZ)
_LN10 = math.log(10.0)


def default_it8_cache_dir() -> Path:
    """Return the user cache directory for optional local IT8 target files."""
    return filmsim_cache_dir("it8_targets")


def resolve_it8_target_file(
    ref: DyeSpaceReferenceSpec | None,
    *,
    target_path: str | Path | None = None,
) -> tuple[Path, str] | None:
    """Locate and SHA-256 verify an optional local or cached IT8 reference file."""
    expected_sha = ref.sha256.lower() if (ref is not None and ref.sha256) else None

    if target_path is not None:
        resolved = Path(target_path).expanduser()
        if not resolved.is_file():
            raise FileNotFoundError(f"IT8 target file not found: {resolved}")
    elif ref is not None:
        resolved = default_it8_cache_dir() / f"{ref.target_id}.txt"
        if not resolved.is_file():
            return None
    else:
        return None

    with resolved.open("rb") as handle:
        actual_sha = hashlib.file_digest(handle, "sha256").hexdigest()
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for IT8 file '{resolved}': expected {expected_sha}, got {actual_sha}"
        )
    return resolved, actual_sha


def parse_cgats_it8_file(
    path: Path,
    default_illuminant: str = "D50",
) -> tuple[list[str], np.ndarray, str]:
    """Parse an ANSI CGATS.5 / IT8.7/1 file and return `(sample_ids, xyz_d65, illuminant)`."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    illuminant = default_illuminant.upper()
    data_format: list[str] = []
    rows: list[list[str]] = []
    in_format = False
    in_data = False

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        upper = line.upper()
        if not in_format and not in_data and "ILLUMINATION" in upper:
            if "D65" in upper:
                illuminant = "D65"
            elif "D50" in upper:
                illuminant = "D50"
        if upper == "BEGIN_DATA_FORMAT":
            in_format = True
            continue
        if upper == "END_DATA_FORMAT":
            in_format = False
            continue
        if upper == "BEGIN_DATA":
            in_data = True
            continue
        if upper == "END_DATA":
            in_data = False
            continue

        if in_format:
            data_format.extend(line.split())
        elif in_data:
            rows.append(line.split())

    if not data_format or not rows:
        raise ValueError(f"CGATS file '{path}' is missing BEGIN_DATA_FORMAT or BEGIN_DATA rows")

    col_idx = {name.upper(): idx for idx, name in enumerate(data_format)}
    id_col = col_idx.get("SAMPLE_ID")
    has_xyz = all(k in col_idx for k in ("XYZ_X", "XYZ_Y", "XYZ_Z"))
    has_lab = all(k in col_idx for k in ("LAB_L", "LAB_A", "LAB_B"))
    if not has_xyz and not has_lab:
        raise ValueError(f"CGATS file '{path}' must contain XYZ_X/Y/Z or LAB_L/A/B columns")

    sample_ids: list[str] = []
    values: list[list[float]] = []
    n_cols = len(data_format)
    for row in rows:
        if len(row) < n_cols:
            continue
        sample_id = (
            row[id_col].strip('"') if id_col is not None else f"P{len(sample_ids)}"
        )
        sample_ids.append(sample_id)
        if has_xyz:
            values.append(
                [
                    float(row[col_idx["XYZ_X"]]),
                    float(row[col_idx["XYZ_Y"]]),
                    float(row[col_idx["XYZ_Z"]]),
                ]
            )
        else:
            values.append(
                [
                    float(row[col_idx["LAB_L"]]),
                    float(row[col_idx["LAB_A"]]),
                    float(row[col_idx["LAB_B"]]),
                ]
            )

    arr = np.asarray(values, dtype=np.float64)
    if has_xyz:
        xyz_src = arr / 100.0 if float(np.max(arr[:, 1])) > 2.0 else arr
    else:
        src_xy = _D65_WHITE_XY if illuminant == "D65" else _D50_WHITE_XY
        xyz_src = np.asarray(colour.Lab_to_XYZ(arr, src_xy), dtype=np.float64)

    if illuminant == "D65":
        xyz_d65 = xyz_src
    else:
        cat = bradford_cat_matrix(_D50_WHITE_XYZ, D65_WHITE_XYZ)
        xyz_d65 = xyz_src @ cat.T

    return sample_ids, np.maximum(xyz_d65, 0.0), illuminant


def _convex_hull_area_2d(points_ab: np.ndarray) -> float:
    """Compute the 2D convex-hull area of `(N, 2)` CIE `(a*, b*)` points, or 0 if degenerate."""
    if points_ab.shape[0] < 3:
        return 0.0
    try:
        return float(ConvexHull(points_ab).volume)
    except QhullError:
        return 0.0


def measure_dye_space_it8_check(
    stock: FilmStock,
    lightbox_tables: ReadoutTables,
    *,
    target_path: str | Path | None = None,
) -> DyeSpaceIT8CheckResult | None:
    """Cross-check digitized CMY dyes, neutral balance, and gamut against an optional IT8 target.

    Returns `None` cleanly when the stock declares no `dye_space_reference` (e.g. C-41 negatives
    or B&W stocks) or when the target file is not present in the local user cache.
    """
    ref = stock.dye_space_reference
    resolved = resolve_it8_target_file(ref, target_path=target_path)
    if resolved is None:
        return None
    file_path, actual_sha = resolved

    default_illum = ref.illuminant if ref is not None else "D50"
    sample_ids, xyz_ref, _ = parse_cgats_it8_file(file_path, default_illuminant=default_illum)
    densitometer = build_spectral_densitometer(stock, lightbox_tables)

    d_min = densitometer.d_min_spectrum.astype(np.float64)
    dyes = densitometer.weighted_dyes.astype(np.float64)
    flare = float(densitometer.viewing_flare)
    illum_cmfs_d65 = (densitometer.illum_cmfs @ densitometer.cat_to_d65.T).astype(np.float64)

    def _predict_xyz(u_vec: np.ndarray) -> np.ndarray:
        d_spec = d_min + u_vec @ dyes
        trans = np.power(10.0, -d_spec) + flare
        return trans @ illum_cmfs_d65

    def _jac_xyz(u_vec: np.ndarray) -> np.ndarray:
        d_spec = d_min + u_vec @ dyes
        t_pure = np.power(10.0, -d_spec)
        # (3_xyz, 3_dye)
        return illum_cmfs_d65.T @ (-_LN10 * t_pure[:, None] * dyes.T)

    def _residual_rgb(u_vec: np.ndarray, target_xyz: np.ndarray) -> np.ndarray:
        return _predict_xyz(u_vec) - target_xyz

    def _jacobian_rgb(u_vec: np.ndarray, _target_xyz: np.ndarray) -> np.ndarray:
        return _jac_xyz(u_vec)

    def _residual_neutral(u_scalar: np.ndarray, target_xyz: np.ndarray) -> np.ndarray:
        return _predict_xyz(np.array([u_scalar[0], u_scalar[0], u_scalar[0]])) - target_xyz

    n_patches = len(sample_ids)
    xyz_fit = np.empty((n_patches, 3), dtype=np.float64)
    u_init = np.array([0.35, 0.35, 0.35], dtype=np.float64)
    for idx in range(n_patches):
        target = xyz_ref[idx]
        sol = least_squares(
            _residual_rgb,
            u_init,
            jac=_jacobian_rgb,
            args=(target,),
            bounds=(0.0, 1.35),
            ftol=1e-6,
            xtol=1e-6,
            max_nfev=40,
        )
        xyz_fit[idx] = _predict_xyz(sol.x)

    lab_ref = np.asarray(colour.XYZ_to_Lab(xyz_ref, _D65_WHITE_XY), dtype=np.float64)
    lab_fit = np.asarray(
        colour.XYZ_to_Lab(np.maximum(xyz_fit, 0.0), _D65_WHITE_XY), dtype=np.float64
    )
    de_all = np.asarray(colour.delta_E(lab_ref, lab_fit, method="CIE 2000"), dtype=np.float64)

    neutral_indices = [
        i
        for i, sid in enumerate(sample_ids)
        if (token := sid.strip().upper()).startswith("GS") or token in ("DMIN", "DMAX")
    ]
    if neutral_indices:
        neutral_xyz_fit = np.empty((len(neutral_indices), 3), dtype=np.float64)
        for j, idx in enumerate(neutral_indices):
            target = xyz_ref[idx]
            sol_1d = least_squares(
                _residual_neutral,
                np.array([0.35], dtype=np.float64),
                args=(target,),
                bounds=(0.0, 1.35),
                ftol=1e-6,
                xtol=1e-6,
                max_nfev=30,
            )
            neutral_xyz_fit[j] = _predict_xyz(np.full(3, float(sol_1d.x[0]), dtype=np.float64))
        lab_neut_ref = lab_ref[neutral_indices]
        lab_neut_fit = np.asarray(
            colour.XYZ_to_Lab(np.maximum(neutral_xyz_fit, 0.0), _D65_WHITE_XY), dtype=np.float64
        )
        neutral_de = float(np.mean(colour.delta_E(lab_neut_ref, lab_neut_fit, method="CIE 2000")))
        neutral_max_c = float(np.max(np.hypot(lab_neut_fit[:, 1], lab_neut_fit[:, 2])))
    else:
        neutral_de = 0.0
        neutral_max_c = 0.0

    # Sample the 6 boundary faces directly via Beer-Lambert transmission so the dye gamut
    # envelope stays invariant to Stage 5 readout mode (scanner vs. lightbox).
    n_grid = lightbox_tables.cmy_density_lut.shape[0]
    u_max = float(lightbox_tables.cmy_lut_max_density) / float(densitometer.net_dmax)
    axis_vals = np.linspace(0.0, u_max, n_grid, dtype=np.float64)
    grid_a, grid_b = np.meshgrid(axis_vals, axis_vals, indexing="ij")
    flat_a = grid_a.ravel()
    flat_b = grid_b.ravel()
    zeros = np.zeros_like(flat_a)
    maxes = np.full_like(flat_a, u_max)
    boundary_u = np.concatenate(
        [
            np.stack([zeros, flat_a, flat_b], axis=1),
            np.stack([maxes, flat_a, flat_b], axis=1),
            np.stack([flat_a, zeros, flat_b], axis=1),
            np.stack([flat_a, maxes, flat_b], axis=1),
            np.stack([flat_a, flat_b, zeros], axis=1),
            np.stack([flat_a, flat_b, maxes], axis=1),
        ],
        axis=0,
    )
    boundary_d = d_min[None, :] + boundary_u @ dyes
    boundary_xyz = np.maximum((np.power(10.0, -boundary_d) + flare) @ illum_cmfs_d65, 0.0)
    boundary_lab = np.asarray(colour.XYZ_to_Lab(boundary_xyz, _D65_WHITE_XY), dtype=np.float64)

    model_area = _convex_hull_area_2d(boundary_lab[:, 1:3])
    it8_area = _convex_hull_area_2d(lab_ref[:, 1:3])
    gamut_ratio = (model_area / it8_area) if it8_area > 1e-6 else 1.0

    target_id = ref.target_id if ref is not None else file_path.stem
    standard = ref.standard if ref is not None else "IT8.7/1"
    return DyeSpaceIT8CheckResult(
        target_id=target_id,
        standard=standard,
        source_path=str(file_path),
        sha256=actual_sha,
        n_patches=n_patches,
        n_neutral_patches=len(neutral_indices),
        neutral_mean_delta_e2000=neutral_de,
        neutral_max_chroma_ab=neutral_max_c,
        dye_reconstruction_mean_delta_e2000=float(np.mean(de_all)),
        dye_reconstruction_p95_delta_e2000=float(np.percentile(de_all, 95.0)),
        gamut_area_ratio=float(gamut_ratio),
        within_3de_fraction=float(np.mean(de_all <= 3.0)),
    )
