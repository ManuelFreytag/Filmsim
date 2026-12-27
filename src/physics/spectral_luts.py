"""TOML-sidecar 2D chromaticity spectral LUT loader, verified cache, and coordinate math."""

from __future__ import annotations

import hashlib
import os
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

SpectralLUTKind = Literal["reflectance", "irradiance"]

DEFAULT_SPECTRAL_UPSAMPLER = "arctic2026"
SPECTRAL_LUT_ALIASES: dict[str, str] = {
    "arctic2026": "arctic2026beta04",
    "athanor": "athanor2027",
}

_LUT_MIRROR_COMMIT = "87c2db56de7529396bba6f9ff225ab1cdcde3036"  # v1.0.0
_LUT_MIRROR_RAW_BASE = (
    f"https://raw.githubusercontent.com/ManuelFreytag/filmsim-spectral-luts/{_LUT_MIRROR_COMMIT}"
)


@dataclass(frozen=True)
class RemoteSpectralLUTSpec:
    """Pinned CC BY-SA 4.0 spectral LUT bundle mirrored for runtime user-cache download."""

    identifier: str
    toml_filename: str
    files: dict[str, str]

    def asset_url(self, filename: str) -> str:
        """Return the pinned raw mirror URL for one file in this bundle."""
        return f"{_LUT_MIRROR_RAW_BASE}/{self.identifier}/{filename}"


REMOTE_SPECTRAL_LUTS: dict[str, RemoteSpectralLUTSpec] = {
    "arctic2026beta04": RemoteSpectralLUTSpec(
        identifier="arctic2026beta04",
        toml_filename="arctic2026beta04_reflectance_xy_tc.toml",
        files={
            "arctic2026beta04_reflectance_xy_tc.toml": (
                "4bbc5183fb86a767d53c3851bffb02500a494f77bc9a8c1f447fbd2c05371d0e"
            ),
            "arctic2026beta04_reflectance_xy_tc.npy": (
                "cf5b3dafad6470cdd3981038149374c967820654b94142332808681d364083a6"
            ),
            "SPEKTRAFILM_LICENSE.txt": (
                "76d629501783ae52e8d63aee1e054c1e1a9713b9fe7d36fb306e25b1d14b24e9"
            ),
        },
    ),
    "athanor2027": RemoteSpectralLUTSpec(
        identifier="athanor2027",
        toml_filename="athanor2027_reflectance_xy_tc.toml",
        files={
            "athanor2027_reflectance_xy_tc.toml": (
                "45b7318f4efb645b03769b4557506d9e74d7e203525daddbc04d9045a709d0b0"
            ),
            "athanor2027_reflectance_xy_tc.npy": (
                "cad1014ffcd85a538ec6ccfe9fb51deca47a7cec4aa7f02340238c67018b7723"
            ),
            "LICENSE-DATA.md": "76b261e0779820761a7cd4f644e087eee1c30ae368f832a75eee76bff6eeed82",
        },
    ),
}


@dataclass(frozen=True)
class LoadedSpectralLUT:
    """Validated, boundary-padded 2D chromaticity spectral LUT ready for cubic sampling."""

    identifier: str
    kind: SpectralLUTKind
    wavelengths_nm: np.ndarray
    spectra_2d: np.ndarray
    observer: str = "CIE 1931 2 Degree Standard Observer"
    scene_illuminant: str | None = None
    midgray: float = 0.184


def filmsim_cache_dir(subdir: str) -> Path:
    """Return a user cache subdirectory under `FILMSIM_CACHE_DIR` / `XDG_CACHE_HOME`."""
    if env_dir := os.environ.get("FILMSIM_CACHE_DIR"):
        return Path(env_dir).expanduser() / subdir
    if xdg_cache := os.environ.get("XDG_CACHE_HOME"):
        return Path(xdg_cache).expanduser() / "filmsim" / subdir
    return Path.home() / ".cache" / "filmsim" / subdir


def default_spectral_lut_cache_dir() -> Path:
    """Return the user cache directory for runtime-fetched spectral LUT datasets."""
    return filmsim_cache_dir("spectral_luts")


def _ensure_asset(url: str, expected_sha256: str, target_path: Path) -> Path:
    """Ensure `target_path` exists and matches `expected_sha256`, downloading if absent."""
    if target_path.is_file():
        with target_path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected_sha256:
            raise ValueError(
                f"SHA-256 mismatch for cached spectral LUT file '{target_path}': "
                f"expected {expected_sha256}, got {actual}. Remove the corrupted file and retry."
            )
        return target_path

    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            payload = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            f"Failed to download spectral LUT asset '{target_path.name}' from {url}: {exc}. "
            "Retry with network access, set FILMSIM_CACHE_DIR to a populated cache, "
            "or pass a local .toml spectral LUT descriptor path."
        ) from exc

    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch while downloading '{target_path.name}' from {url}: "
            f"expected {expected_sha256}, got {actual}"
        )

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.name}.{os.getpid()}.tmp"
    try:
        tmp_path.write_bytes(payload)
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return target_path


def ensure_spectral_lut_cached(identifier: str, cache_dir: Path | None = None) -> Path:
    """Ensure a built-in pinned spectral LUT is cached locally and SHA-256 verified."""
    canonical = SPECTRAL_LUT_ALIASES.get(identifier, identifier)
    spec = REMOTE_SPECTRAL_LUTS.get(canonical)
    if spec is None:
        valid = ", ".join(sorted(set(REMOTE_SPECTRAL_LUTS) | set(SPECTRAL_LUT_ALIASES)))
        raise ValueError(f"Unknown remote spectral LUT '{identifier}'. Available: {valid}")

    root = cache_dir if cache_dir is not None else default_spectral_lut_cache_dir()
    target_dir = root / spec.identifier
    for filename, sha256 in spec.files.items():
        _ensure_asset(spec.asset_url(filename), sha256, target_dir / filename)
    return target_dir / spec.toml_filename


def _resolve_toml_path(upsampler: str | Path, cache_dir: Path | None = None) -> Path:
    """Resolve a built-in name/alias, local `.toml` file, or single-`.toml` directory to a path."""
    candidate = Path(upsampler).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    if candidate.is_dir():
        tomls = sorted(candidate.glob("*.toml"))
        if len(tomls) != 1:
            raise ValueError(
                f"Expected exactly 1 .toml spectral LUT descriptor in '{candidate}', "
                f"found {len(tomls)}"
            )
        return tomls[0].resolve()

    if isinstance(upsampler, str):
        key = upsampler.strip()
        canonical = SPECTRAL_LUT_ALIASES.get(key, key)
        if canonical in REMOTE_SPECTRAL_LUTS:
            return ensure_spectral_lut_cached(canonical, cache_dir=cache_dir)

    choices = ", ".join(
        f"'{name}'" for name in sorted(set(SPECTRAL_LUT_ALIASES) | set(REMOTE_SPECTRAL_LUTS))
    )
    raise ValueError(
        f"Unknown spectral upsampler '{upsampler}'. Choose one of {choices} "
        "or pass a path to a local .toml spectral LUT descriptor."
    )


@lru_cache(maxsize=8)
def _load_spectral_lut_cached(resolved: Path, _mtime_ns: int, _size: int) -> LoadedSpectralLUT:
    """Parse, validate, and boundary-pad a local `.toml` spectral LUT descriptor."""
    raw = tomllib.loads(resolved.read_text(encoding="utf-8"))
    for key in ("identifier", "file", "kind"):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise ValueError(
                f"Spectral LUT descriptor '{resolved}' missing non-empty string '{key}'"
            )

    kind: SpectralLUTKind = raw["kind"]
    if kind not in ("reflectance", "irradiance"):
        raise ValueError(
            f"Spectral LUT descriptor '{resolved}' has unsupported kind '{kind}' "
            "(expected 'reflectance' or 'irradiance')"
        )

    array_sec = raw.get("array")
    if not isinstance(array_sec, dict):
        raise ValueError(f"Spectral LUT descriptor '{resolved}' missing [array] table")
    lut_size, bands = int(array_sec["lut_size"]), int(array_sec["bands"])
    if lut_size < 4 or bands < 2:
        raise ValueError(
            f"Spectral LUT '{resolved}' requires lut_size >= 4 and bands >= 2, "
            f"got lut_size={lut_size}, bands={bands}"
        )

    shape_raw = array_sec.get("spectral_shape")
    if not isinstance(shape_raw, list) or len(shape_raw) != 3:
        raise ValueError(
            f"Spectral LUT '{resolved}' spectral_shape must be [start, end, interval], "
            f"got {shape_raw}"
        )
    wl_start, wl_end, wl_step = float(shape_raw[0]), float(shape_raw[1]), float(shape_raw[2])
    if wl_step <= 0.0 or wl_end <= wl_start:
        raise ValueError(
            f"Spectral LUT '{resolved}' invalid spectral_shape [{wl_start}, {wl_end}, {wl_step}]"
        )
    expected_bands = int(round((wl_end - wl_start) / wl_step)) + 1
    if expected_bands != bands:
        raise ValueError(
            f"Spectral LUT '{resolved}' spectral_shape implies {expected_bands} bands, "
            f"but [array].bands is {bands}"
        )

    scene_illuminant: str | None = None
    midgray = 0.184
    if kind == "reflectance":
        refl_sec = raw.get("reflectance")
        if not isinstance(refl_sec, dict):
            raise ValueError(
                f"Reflectance spectral LUT descriptor '{resolved}' missing [reflectance] table"
            )
        scene_illuminant = str(refl_sec.get("scene_illuminant", "")).strip()
        if not scene_illuminant:
            raise ValueError(
                f"Reflectance spectral LUT descriptor '{resolved}' missing scene_illuminant"
            )
        midgray = float(refl_sec.get("midgray", 0.0))
        if midgray <= 0.0:
            raise ValueError(
                f"Reflectance spectral LUT descriptor '{resolved}' midgray must be > 0, "
                f"got {midgray}"
            )

    npy_path = (resolved.parent / raw["file"].strip()).resolve()
    if not npy_path.is_file():
        raise FileNotFoundError(
            f"Spectral LUT binary '{npy_path}' referenced by '{resolved}' does not exist"
        )

    arr = np.load(npy_path, allow_pickle=False)
    expected_shape = (lut_size, lut_size, bands)
    if arr.shape != expected_shape:
        raise ValueError(
            f"Spectral LUT '{npy_path}' shape {arr.shape} does not match expected {expected_shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Spectral LUT '{npy_path}' contains NaN or Inf values")

    arr_f64 = arr.astype(np.float64, copy=False)
    valid_mask = np.sum(arr_f64, axis=-1) > 0.0
    if not np.any(valid_mask):
        raise ValueError(f"Spectral LUT '{npy_path}' has no non-zero valid cells")

    if np.all(valid_mask):
        spectra_2d = arr_f64.copy()
    else:
        nearest_idx = distance_transform_edt(
            ~valid_mask, return_distances=False, return_indices=True
        )
        spectra_2d = arr_f64[nearest_idx[0], nearest_idx[1]]

    return LoadedSpectralLUT(
        identifier=raw["identifier"].strip(),
        kind=kind,
        wavelengths_nm=np.linspace(wl_start, wl_end, bands, dtype=np.float64),
        spectra_2d=spectra_2d,
        observer=str(array_sec.get("observer", "CIE 1931 2 Degree Standard Observer")),
        scene_illuminant=scene_illuminant,
        midgray=midgray,
    )


def load_spectral_lut(
    upsampler: str | Path,
    *,
    cache_dir: Path | None = None,
) -> LoadedSpectralLUT:
    """Resolve, validate, and nearest-valid pad a 2D chromaticity spectral LUT.

    Accepts a built-in LUT name/alias (`"arctic2026"`, `"athanor"`), a local `.toml` sidecar, or a
    directory containing a single `.toml` sidecar. Out-of-locus zero cells are padded via Euclidean
    distance transform so 2D cubic B-spline interpolation stays smooth across wide-gamut primaries.
    """
    resolved = _resolve_toml_path(upsampler, cache_dir=cache_dir)
    stat = resolved.stat()
    return _load_spectral_lut_cached(resolved, stat.st_mtime_ns, stat.st_size)


def xyz_to_tc_b(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert CIE XYZ `(..., 3)` to square `[0, 1]^2` chromaticity `tc` and `b = X+Y+Z`."""
    arr = np.asarray(xyz, dtype=np.float64)
    brightness = np.sum(arr, axis=-1)
    safe_b = np.maximum(brightness, 1e-12)
    one_minus_x = np.maximum(1.0 - arr[..., 0] / safe_b, 1e-12)
    u = np.clip(one_minus_x * one_minus_x, 0.0, 1.0)
    v = np.clip((arr[..., 1] / safe_b) / one_minus_x, 0.0, 1.0)
    return np.stack([u, v], axis=-1), brightness


def resample_spectral_grid(
    spectra: np.ndarray,
    src_wl: np.ndarray,
    dst_wl: np.ndarray,
) -> np.ndarray:
    """Linearly resample spectral arrays along the last axis from `src_wl` to `dst_wl`."""
    arr = np.asarray(spectra, dtype=np.float64)
    src = np.asarray(src_wl, dtype=np.float64)
    dst = np.asarray(dst_wl, dtype=np.float64)
    if src.shape == dst.shape and np.allclose(src, dst, atol=1e-9):
        return arr.copy()

    clamped = np.clip(dst, src[0], src[-1])
    hi = np.clip(np.searchsorted(src, clamped, side="right"), 1, src.size - 1)
    lo = hi - 1
    alpha = (clamped - src[lo]) / np.maximum(src[hi] - src[lo], 1e-12)
    return (1.0 - alpha) * np.take(arr, lo, axis=-1) + alpha * np.take(arr, hi, axis=-1)


def sample_lut_cubic_2d(table_2d: np.ndarray, tc: np.ndarray) -> np.ndarray:
    """Evaluate a `(N, N, C)` LUT at normalized `[0, 1]^2` coordinates via 2D cubic B-splines."""
    lut = np.asarray(table_2d, dtype=np.float64)
    tc_arr = np.asarray(tc, dtype=np.float64)
    orig_prefix = tc_arr.shape[:-1]
    flat_tc = np.clip(tc_arr.reshape(-1, 2), 0.0, 1.0)

    max_idx = float(lut.shape[0] - 1)
    coords = np.stack([flat_tc[:, 0] * max_idx, flat_tc[:, 1] * max_idx], axis=0)
    n_channels = lut.shape[-1]
    out = np.empty((flat_tc.shape[0], n_channels), dtype=np.float64)
    for ch in range(n_channels):
        out[:, ch] = map_coordinates(lut[:, :, ch], coords, order=3, mode="nearest")
    return out.reshape((*orig_prefix, n_channels))
