# Release History

A user-friendly history of `filmsim` releases — what's new, what improved for your photos, and anything you need to know before updating.

Releases use [PEP 440](https://peps.python.org/pep-0440/) version numbers (such as `0.1.0a1`, `0.1.0a2`, `0.1.0b1`, `0.1.0rc1`, `0.1.0`) with matching Git tags (`v<version>`).

`filmsim` is currently in **alpha**, so film looks, defaults, and command-line options may still evolve between releases.

## [Unreleased]

## [0.1.0a3] - 2026-12-28

Adds **Fujichrome Velvia 100 (`velvia_100`)** alongside Provia 100F and Velvia 50, makes everyday exports simpler and faster with JPEG-by-default `--export`, and makes `filmsim` easier to install and check from the command line.

### Highlights
- **New film stock — Fujichrome Velvia 100 (`velvia_100`):** A punchy, ultra-saturated daylight slide film with finer grain than Velvia 50, bolder contrast, deep skies, and vivid reds—tuned so skin tones and reds stay balanced instead of shifting overly orange.
- **Simpler exports (`--export`):** Choose `--export jpg` (new default), `--export tiff`, or `--export both` when developing photos or rendering test targets. Everyday runs save disk space and time, while 16-bit TIFFs are still one flag away.
- **Easier standalone install & `--version`:** You can now install `filmsim` cleanly as a standalone command-line tool and check your installed version with `filmsim --version`.

### Improvements & Fixes
- Passing `--microscope-xy` now enables the Grain Microscope automatically—no need to also pass `--microscope`.
- Test-target runs now keep all generated files together inside your chosen `--out` folder instead of writing into `samples/`.
- Cleaner terminal output and faster, more informative `filmsim benchmark` reports (including optional `--darkroom-matrix` comparisons for push/pull, agitation, and scanner vs. lightbox).
- Friendlier error messages if a numeric option like `--max-dim` or `--samples` is invalid.

### Good to Know
- **CLI change:** `--no-tiff` and `--no-jpg` have been replaced by `--export` (`jpg`, `tiff`, or `both`), and `filmsim develop` / `filmsim test-target` now save JPEG only by default. Pass `--export both` to restore the old behavior.
- **Velvia 100 look:** Because Velvia 100 is naturally punchier and higher-contrast than Velvia 50, it can look quite vivid under the default `--readout scanner` setting. Try `--readout lightbox` for a calmer, more restrained look.

## [0.1.0a2] - 2026-12-25

Photos developed with `provia_100f` and `velvia_50` now look much closer to real scanned slides—with deeper blacks, cleaner highlights, richer color, and more natural skin tones.

### Highlights
- **Film scanner look by default (`--readout`):** `filmsim` now simulates a dedicated RGB film scanner (`--readout scanner`, default) instead of an open viewing table, fixing washed-out colors and milky shadows while keeping clean whites. Pass `--readout lightbox` if you prefer the original viewing-table look.
- **Improved Provia 100F (`provia_100f`):** Cleaner neutral whites and grays, deeper shadows, and natural everyday color without feeling flat.
- **Improved Velvia 50 (`velvia_50`):** Stronger shadow contrast, crisper local edge punch, and vivid greens, blues, and reds while keeping skin tones more natural.
- **More natural grain and sharpness:** Fine-tuned grain texture and optical softness so photos feel less digitally sharp and stay closer to each film's real-world look across `apsc`, `35mm`, and `645`.

### Fixes
- Fixed brightness handling when loading 16-bit sRGB and Display-P3 TIFF files.
- Fixed edge-case Fujifilm metadata parsing, input validation for `--samples`, and missing color profiles on test-target microscope images.
- Expanded `filmsim benchmark` with additional color, grain, halation, and tone-curve checks.

### Good to Know
- Because `--readout scanner` is now the default and both film profiles were recalibrated, re-developing photos from `0.1.0a1` will produce noticeably deeper contrast and updated color. Use `--readout lightbox` to compare against the previous viewing-table readout.

## [0.1.0a1] - 2026-12-22

The first alpha release of `filmsim` — a local Apple Silicon desktop tool that simulates real analog E-6 slide film physics instead of applying digital presets or grain overlays.

### Highlights
- **Two Fujichrome slide film stocks** calibrated to manufacturer datasheets:
  - **Provia 100F (`provia_100f`)** — balanced, true-to-life color and ultra-fine grain for everyday photography, travel, and portraits.
  - **Velvia 50 (`velvia_50`)** — bold contrast, deep shadows, and vivid color separation built for landscapes and golden hour.
- **Full analog film look on Apple Silicon:** Develops RAW photos directly on your Mac using simulated light wavelengths, emulsion scatter and halation, chemical edge micro-contrast, and procedural silver-halide grain.
- **Virtual darkroom controls:**
  - Switch physical film sizes (`--format apsc`, `35mm`, or `645`) to scale grain texture and perceived detail.
  - Experiment with push/pull processing (`--push`) and tank agitation (`--agitation rotary`, `intermittent`, or `stand`) for punchier contrast and natural edge pop.
  - Dial in exposure (`--ev`), auto-metering (`--auto-exposure`), white balance (`--wb as-shot`, `daylight`, or `auto`), and automatic Fujifilm `DR200`/`DR400` brightness recovery (`--no-fuji-dr` to disable).
- **Grain Microscope:** Save a close-up view of simulated sub-micron dye clouds from any spot in your photo (`--microscope` and `--microscope-xy`).
- **Color-managed export & fast previews:** Export ICC-profiled 16-bit TIFF and JPEG files in sRGB or wide-gamut Display-P3 (`--color-space srgb` or `p3`) with smooth color roll-off, plus batch and draft options (`--max-dim`, `--samples`, `--no-tiff`, `--no-jpg`, `--out`).
- **Spectral color presets:** Choose between `arctic2026` (default) and `athanor` spectral profiles—or supply your own `.toml` file—with `--upsampler`.
- **Built-in test & inspection tools:** List stocks (`filmsim stocks`), render a 14-stop synthetic test target (`filmsim test-target`), and run datasheet checks (`filmsim benchmark`).

### Good to Know
- On first use, `filmsim` downloads and verifies the selected spectral color preset (`arctic2026` by default) and caches it locally (override the folder with `FILMSIM_CACHE_DIR`).
- Developed with an MIT license and accompanied by quick-start recipes and guides in `README.md` and `docs/`.

[Unreleased]: https://github.com/ManuelFreytag/Filmsim/compare/v0.1.0a3...HEAD
[0.1.0a3]: https://github.com/ManuelFreytag/Filmsim/compare/v0.1.0a2...v0.1.0a3
[0.1.0a2]: https://github.com/ManuelFreytag/Filmsim/compare/v0.1.0a1...v0.1.0a2
[0.1.0a1]: https://github.com/ManuelFreytag/Filmsim/releases/tag/v0.1.0a1
