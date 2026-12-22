# Changelog

All notable changes to `filmsim` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow [PEP 440](https://peps.python.org/pep-0440/) (for example `0.1.0a1`, `0.1.0a2`, `0.1.0b1`, `0.1.0rc1`, `0.1.0`) with matching annotated Git tags (`v<version>`).

`filmsim` is currently in **alpha**; APIs, CLI flags, stock parameters, and physics outputs may still change between alpha releases.

## [Unreleased]

## [0.1.0a1] - 2026-12-22

### Added
- Physics-based E-6 color reversal (slide) film pipeline on Apple Silicon (**MLX + inline JIT Metal kernels**), exposed via `E6Pipeline`, `DevelopConfig`, `DevelopResult`, and the `filmsim` CLI (`develop`, `stocks`, `test-target`, `benchmark`).
- Two datasheet-referenced Fujichrome stocks: `provia_100f` (`RDP III`, ISO 100) and `velvia_50` (`RVP 50`, ISO 50), with digitized 36-band spectral sensitivity and dye density curves (`stocks/*.yaml`).
- TOML-sidecar 2D chromaticity spectral LUT loader (`src/physics/spectral_luts.py`) with SHA-256 verified user-cache downloads from the pinned `filmsim-spectral-luts` mirror repository (`arctic2026` and `athanor` CC BY-SA 4.0 presets, or local `.toml` descriptors) and `--upsampler` CLI/pipeline configuration.
- Wide-gamut Rec.2020 spectral path, hue-preserving gamut mapping, and sRGB / Display-P3 ICC-embedded 16-bit TIFF and JPEG export (`--color-space`, `--no-tiff`, `--no-jpg`, `--max-dim`, `--out`).
- Spatial Poisson crystal counts, `photon_threshold` wiring, RMS granularity calibration, and 0.14 µm/px Grain Microscope export (`--microscope`, `--microscope-xy`).
- E-6 First-Developer darkroom controls: push/pull processing (`--push`) and agitation regimes (`--agitation rotary|intermittent|stand`), plus exposure/WB helpers (`--format`, `--ev`, `--wb`, `--auto-exposure`, `--no-fuji-dr`, `--samples`).
- Quantitative benchmark suite (`uv run filmsim benchmark`) with 14-stop synthetic sensitometric target, Stage 1 spectral upsampling ground-truth audits (`ColorChecker 24` and held-out skin/foliage spectra), and pytest regression test suite.
- MIT `LICENSE` and user documentation in `README.md` and `docs/`.

### Changed
- Replaced the 64³ 3D Jakob-Hanika spectral upsampling LUT in `src/physics/spectral.py` with 2D chromaticity cubic B-spline sensitization LUTs.
- Refactored `src/` into a flat package layout grouping `src/physics/` and `src/utils/`, moved the synthetic target into `src/benchmark/`, and extracted Stage 5 lightbox readout into `src/physics/lightbox.py`.
- Introduced the `E6Pipeline` class and replaced the standalone `develop_file` / `develop_linear_rgb` helpers.
- Updated dimension naming and sequential stage labels across the pipeline modules.
- Removed local agent settings and checklists from version control (`.gitignore`).

### Fixed
- Resolved memory issues during development and stabilized test execution.
- Removed unused dead YAML key from stock definitions.

[Unreleased]: https://github.com/ManuelFreytag/Filmsim/compare/v0.1.0a1...HEAD
[0.1.0a1]: https://github.com/ManuelFreytag/Filmsim/releases/tag/v0.1.0a1
