# 04. Multi-Agent Implementation & Collaboration Checklist

This document is the operational handoff blueprint for subagents (or human contributors) extending `filmsim`. It records the **measurement-first engineering rules**, **environment constraints on this Apple M2 Pro machine**, **file-ownership boundaries**, and **prioritized atomic checklists** with quantitative acceptance criteria.

> **Current Strategic Priority:** Adopt a **measurement-first verification mindset** and **nail E-6 color reversal slide film (`provia_100f` & `velvia_50`) first** before expanding scope to C-41/RA-4 negatives, B&W stocks, or a desktop GUI.

---

## 1. Subagent Orientation & Environment Rules (Read First)

### Measurement-First Rule (See Root `AGENTS.md`)
- **Measure → Change → Verify:** Never tune spectral, crystal, optics, or chemistry parameters solely by eyeballing a single photo. Capture quantitative before/after metrics (H&D curves, $D_{\min}/D_{\max}$, gamma, ISO 10508 RMS granularity, slanted-edge MTF, ColorChecker / neutral-axis colorimetry) against Fujifilm datasheets (`AF3-036E` & `AF3-0221E2`).
- **Fix root physics, not symptoms:** Prefer measured datasheet inputs and physical mechanisms over empirical fudge factors or post-hoc digital curves.
- **Context hygiene:** Delegate `pytest`, `ruff`, CLI renders, numeric checks, and visual QA of output images to the `test-runner` subagent.

### Hardware & Toolchain Context
- **Host Machine:** Apple M2 Pro (`Mac14,9`, 12-core CPU, M2 Pro GPU, 16 GB Unified Memory).
- **Package/Env Manager:** `uv` (`Python 3.13.13` inside `.venv/`). **Never use bare `pip` or system `python3`.**
- **GPU Compute Backend:** Apple **MLX** (`mlx==0.32.5` / `mlx-metal`) using **runtime JIT Metal kernels** (`mx.fast.metal_kernel`).
  - *Note:* Full `Xcode.app` (`xcrun metal`) is **not** installed on this machine. Runtime Metal compilation via `mx.fast.metal_kernel` works out of the box without Xcode.
- **macOS Sandbox & GPU Access Note for Agents:**
  - `uv run --no-sync ruff check .` and `uv run --no-sync ruff format --check .` run cleanly inside standard Seatbelt sandboxes.
  - Importing `mlx.core` opens the Apple Metal IOKit GPU device (`Device(gpu, 0)`). Inside a Seatbelt-sandboxed shell, macOS blocks IOKit GPU access with `ImportError: [metal::load_device] No Metal device available`. When running `pytest` or `filmsim` CLI commands that execute GPU code, request unsandboxed execution (`BypassSandbox: true`) after trying sandboxed first per platform rules.
  - Pass `--offline` or `--no-sync` to `uv run` so commands never hit the network unnecessarily.

### Mandatory Engineering Gates (Before Marking Any Task Done)
Every subagent must satisfy all three checks before completing its task:
```bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --offline pytest
```
Follow repository Python standards:
- Line length `<= 100` characters (`[tool.ruff]` in `pyproject.toml`).
- Every module, class, function, and method must have a proportional docstring (one-line summary for simple callables; concise invariants/physics notes for complex ones).
- Prefer flat control flow, explicit physical units in variable names (`_um`, `_nm`, `_ev`, `_cmy`, `_srgb`), and deliberate abstractions.

---

## 2. Prioritized Roadmap & File-Ownership Topology

Execute **Phase 1 (Measurement Harness)** first so every **Phase 2 (E-6 High-Impact Physics Upgrades)** task is verified quantitatively against datasheets. **Phase 3 (Scope Expansion)** stays deferred until `provia_100f` and `velvia_50` pass all Phase 1 & 2 acceptance criteria.

```mermaid
flowchart TD
    Base["Verified Baseline (E-6 Pipeline + X-S20 RAF Ingest)"]
    Base --> P1["Phase 1 (P0): Measurement-First Verification Harness (WS-M)"]
    P1 --> E1["Phase 2A: Tabulated 36-Band Datasheet Curves (WS-E1)"]
    P1 --> E2["Phase 2B: Wide-Gamut Rec.2020 Spectral Path & Soft Gamut Map (WS-E2)"]
    P1 --> E3["Phase 2C: True Poisson Crystal Counts & photon_threshold (WS-E3)"]
    E1 --> E4["Phase 2D: E-6 Darkroom Controls (Push/Pull, Agitation) & Cleanup (WS-E4)"]
    E2 --> E4
    E3 --> E4
    E4 --> Gate{"E-6 Quantitative Gate Passed?"}
    Gate --> D1["Phase 3 (Deferred): Data-Driven Spectral Upsampling, Per-Channel H&D, Scanner Readout, C-41/B&W, Splatting, GUI"]
```

| Workstream | Priority | Primary Owned Files (Create / Edit Freely) | Shared Touchpoints (Additive Only) | Parallel Notes |
| :--- | :--- | :--- | :--- | :--- |
| **WS-M: Measurement & Datasheet QA Harness** | **P0 (First)** | `benchmarks/reference_specs.yaml`, `src/benchmark/*`, `tests/test_sensitometry.py` | `benchmark` subcommand in `src/cli.py`, `SpectralDensitometer` in `src/physics/spectral.py` | Build first to establish quantitative baselines |
| **WS-E1: Digitized 36-Band Datasheet Spectra** | **P1** | `stocks/provia_100f.yaml`, `stocks/velvia_50.yaml`, `tests/test_spectral_upsampling.py` | Tabulated curve loader in `src/utils/stocks.py` & `src/physics/spectral.py` | High color-fidelity payoff |
| **WS-E2: Wide-Gamut Rec.2020 Spectral & Gamut Path** | **P1** | `src/utils/raw_loader.py`, `src/physics/spectral.py`, `tests/test_raw_fuji.py` | `src/pipeline.py` / `src/utils/export.py` output encoding / P3 export flag | Coordinate with WS-E1 on `spectral.py` |
| **WS-E3: True Poisson Crystals & `photon_threshold`** | **P1** | `src/physics/crystals.py`, `src/physics/chemistry.py`, `tests/test_pipeline.py` | Crystal packing retune in `stocks/provia_100f.yaml` & `stocks/velvia_50.yaml` | Fixes shadow/midtone RMS variance & Provia/Velvia RMS ordering |
| **WS-E4: E-6 Darkroom Controls & YAML Cleanup** | **P2** | `src/physics/chemistry.py`, `src/cli.py` | `DevelopConfig` in `src/pipeline.py`, unused YAML cleanup in `stocks/*.yaml` | Light touch after E1–E3 lock in core E-6 |
| **Phase 3 (Deferred): Spectral Upsampling, Per-Channel H&D, Scanner, C-41/B&W, Splatting, GUI** | **Deferred** | `c41_print.py`, `crystals_splat_metal.py`, `session.py`, `app.py` | `--upsampler` Stage 1 LUT & `--readout` Stage 6 LUT in `spectral.py`, per-channel sublayers in `stocks.py` | Only start after E-6 passes WS-M datasheet gate |

> **Contract Rule for Shared Files (`stocks.py`, `pipeline.py`, `cli.py`):**
> All new dataclass fields on `FilmStock` or `DevelopConfig` **must have backwards-compatible defaults** so existing YAML files and tests continue passing without modification.

---

## 3. Atomic Task Checklist (Biggest Bang for the Buck First)

### Phase 1 (P0) — Measurement-First Verification Harness (`WS-M`)
*Goal: Establish objective, automated sensitometry, granularity, acutance, and colorimetric benchmarks against Fujifilm `AF3-036E` (Provia 100F) and `AF3-0221E2` (Velvia 50) before tuning or upgrading physics.*

- [x] **WS-M.1 — Virtual Sensitometer, ISO 10508 RMS Micro-Densitometer & Slanted-Edge MTF**
  - **Files:** `benchmarks/reference_specs.yaml`, `src/benchmark/` (`specs.py`, `sensitometry.py`, `acutance.py`, `colorimetry.py`, `synthetic_target.py`, `reporting.py`, `__init__.py`), `tests/test_sensitometry.py`, `src/cli.py` (`uv run filmsim benchmark`).
  - **Measurements to Implement:**
    1. **Per-Channel H&D Characteristic Curves:** Expose a 41-step $\log_{10} H$ wedge (`-3.0` to `+1.5` rel. log exposure), measure CMY optical densities ($D_C, D_M, D_Y$) and visual luminance density, and report $D_{\min}$, $D_{\max}$, mid-scale gamma ($\gamma$), and exposure latitude (stops between $D=0.3$ and $D=2.5$).
    2. **ISO 10508 Diffuse RMS Granularity:** Render a high-resolution (`0.25 µm/px`) uniform patch exposed to net optical density $D = 1.00$, convolve with a **$48.0\,\mu\text{m}$ diameter circular micro-densitometer aperture**, and report $\text{RMS} = 1000 \cdot \sigma_D$ alongside Selwyn scaling checks across `apsc` / `35mm` / `645`.
    3. **Slanted-Edge MTF (ISO 12233):** Measure spatial frequency response from `1` to `120 cy/mm`, quantifying both the low-frequency **First-Developer Mackie-line adjacency boost** (`5–15 cy/mm`) and high-frequency roll-off (`50%` MTF frequency).
    4. **Synthetic ColorChecker & Neutral-Axis Audit:** Evaluate 24-patch linear ColorChecker + neutral ramp for neutral-axis max channel spread, hue-angle shift under saturated primaries, and sRGB gamut-clipping rate.
  - **Acceptance Criteria:** `uv run --offline filmsim benchmark --stock all` writes a reproducible JSON + Markdown report (`output/sensitometry_report.md` / `.json`) plus lightweight SVG H&D and MTF plots (no heavy GUI deps). `tests/test_sensitometry.py` runs fast smoke invariants in CI.

---

### Phase 2 (P1–P2) — High-Leverage E-6 Slide Film Upgrades
*Goal: Close the colorimetric and statistical gap to real Provia 100F & Velvia 50 using the biggest-bang-for-the-buck physical fixes—verified before/after via `WS-M`.*

- [x] **WS-E1 — Digitized 36-Band Datasheet Spectral Curves (`380–730 nm`)**
  - **Files:** `src/utils/stocks.py`, `src/physics/spectral.py`, `stocks/provia_100f.yaml`, `stocks/velvia_50.yaml`, `tests/test_spectral_upsampling.py`.
  - **Why Biggest Bang:** Replaces synthetic dual-asymmetric Gaussian approximations with real digitized spectral sensitivity $S_{R,G,B}(\lambda)$, CMY dye extinction $\epsilon_{C,M,Y}(\lambda)$, and base+fog $D_{\min}(\lambda)$ tables from Fujifilm `AF3-036E` and `AF3-0221E2` (keeping Gaussian parameterization as a backwards-compatible fallback).
  - **Acceptance Criteria:** Tabulated 36-band curves load cleanly, pass neutral coupler balancing (`D=1.0` achromatic within `1e-4`), and `WS-M` ColorChecker output shows distinct Provia vs. Velvia spectral separation (deeper Velvia red/green separation and cobalt blues) directly from measured curves.

- [x] **WS-E2 — Wide-Gamut Ingest (`Rec.2020`), Wide-Gamut Jakob-Hanika LUT & Hue-Preserving Output Gamut Mapping**
  - **Files:** `src/utils/raw_loader.py`, `src/physics/spectral.py`, `src/pipeline.py`, `src/utils/export.py`, `src/cli.py`, `tests/test_raw_fuji.py`, `tests/test_spectral_upsampling.py`.
  - **Why Biggest Bang:** Currently `rawpy` decodes to `ColorSpace.sRGB` and clips wide-gamut camera colors *before* spectral upsampling, while final output hard-clips linear sRGB to `[0, 1]` (twisting hues on saturated Velvia slides).
  - **Implementation:**
    1. Decode camera RAWs in wide-gamut linear space (`rawpy.ColorSpace.XYZ` → linear `Rec.2020`, keeping full non-negative gamut) and bake the $64^3$ Jakob-Hanika spectral LUT over Rec.2020 primaries (preserving exact neutral diagonal `R == G == B`).
    2. Replace hard `[0, 1]` sRGB clipping in `pipeline.py` with smooth, hue-preserving chromaticity compression into sRGB for JPEG/standard TIFF, and add an optional `--color-space p3` flag for wide-gamut Display-P3 16-bit TIFF export.
  - **Acceptance Criteria:** Wide-gamut synthetic primaries outside sRGB (e.g., deep emerald/cyan/crimson) no longer clip prior to exposure or twist hue on output; neutral gray invariants remain exact; `WS-M` gamut-clipping audit improves measurably.

- [x] **WS-E3 — True Spatial Poisson Crystal Counts & `photon_threshold` Wiring**
  - **Files:** `src/physics/crystals.py`, `src/physics/chemistry.py`, `stocks/provia_100f.yaml`, `stocks/velvia_50.yaml`, `tests/test_pipeline.py`, `tests/test_sensitometry.py`.
  - **Why Biggest Bang:** Fixes the remaining core statistical approximation in the crystal engine:
    1. **True Poisson cell counts:** Replace deterministic fixed `n_cryst` per cell with a deterministic per-cell `Poisson(lambda)` count draw in Metal (restoring authentic low-frequency grain variance, shadow grain structure, and Newson et al. 2017 Poisson statistics), and calibrate Velvia/Provia crystal packing density against ISO 10508 RMS targets.
    2. **Wire `photon_threshold`:** Consume `stock.crystals.photon_threshold` from YAML in both `crystals.py` (Metal kernel) and `chemistry.py` instead of hardcoding `4`.
  - **Acceptance Criteria:** `WS-M` confirms Provia 100F lands near datasheet `RMS ≈ 8` (`D_max ≈ 3.55`) and Velvia 50 near `RMS ≈ 9` (`D_max ≈ 3.80`, strictly above Provia 100F), with Selwyn format scaling and neutral invariants preserved.

- [x] **WS-E4 — E-6 Darkroom Controls (`--push`, `--agitation`) & Schema Cleanup**
  - **Files:** `src/physics/chemistry.py`, `src/pipeline.py`, `src/cli.py`, `stocks/provia_100f.yaml`, `stocks/velvia_50.yaml`, `tests/test_pipeline.py`, `tests/test_sensitometry.py`.
  - **Implementation:**
    1. Expose existing 2D PDE parameters as physical darkroom CLI controls: `--push` (`-1.0` to `+2.0` stops modulating First-Dev time/exhaustion) and `--agitation` (`rotary` / `intermittent` / `stand` modulating `agitation_rate` for subtle vs. pronounced Mackie-line micro-contrast).
    2. Remove unused `display_gamma_adaptation` key from `stocks/*.yaml` (dead config currently ignored by `stocks.py`).
  - **Acceptance Criteria:** `--push +1` increases effective speed/contrast measurably in `WS-M`; `--agitation stand` measurably boosts `5–15 cy/mm` slanted-edge MTF overshoot without shifting neutral mid-gray; all tests pass.

---

### Phase 3 (Deferred Until E-6 Quantitative Gate Passes)

Keep these workstreams out of active implementation until `provia_100f` and `velvia_50` pass `WS-M` + `WS-E1..E4`:

- [ ] **Deferred — Data-Driven Natural-Spectra Upsampling (`--upsampler jakob2019|natural` in `spectral.py`, `pipeline.py`, `cli.py`, `src/benchmark/colorimetry.py`)**
  - Add an optional Stage 1 upsampler trained/fitted against measured real-world reflectance datasets (inspired by Spektrafilm’s `arctic2026` approach: ColorChecker, NIST human skin capturing the ~550–570 nm hemoglobin dip, natural foliage/chlorophyll red-edge spectra, and realistic lens UV/IR roll-off) as a clean drop-in replacement for the purely mathematical Jakob & Hanika (2019) smoothness prior. Swaps only the pre-baked $64^3$ `rgb_to_actinic_lut` (preserving exact neutral `R == G == B` and unbounded HDR scaling, zero change to Stages 2–6), validated in `WS-M` by comparing upsampled vs. direct ground-truth 36-band actinic exposure and $\Delta E_{00}$ on measured skin, foliage, and ColorChecker spectra.
- [ ] **Deferred — Per-Channel Sub-Layer Emergent H&D Fitting (`crystals.py`, `chemistry.py`, `stocks.py`)**
  - Optional per-channel (`red` / `green` / `blue`) sub-layer weights/sensitivities in `CrystalSpec` and offline fitting against digitized R/G/B H&D curves (most valuable once expanding to C-41 color negatives with intentional channel crossover; Provia/Velvia already track datasheets within `< 0.09 OD`).
- [ ] **Deferred — Frontier/Noritsu Narrowband LED Scanner Readout (`--readout lightbox|scanner` in `spectral.py`, `pipeline.py`, `cli.py`)**
  - Optional Stage 6 3D LUT readout mode swapping broad D55 lightbox + CIE CMFs for narrowband Frontier/Noritsu RGB LED film-scanner spectra (zero change to Stages 1–5).
- [ ] **Deferred — C-41 Color Negative (+ RA-4 Paper) & B&W Acros II (`c41_print.py`, `superia_400`, `pro_400h`, `reala_100`, `acros_100_ii`)**
  - Forward crystal development (`u.w < p_dev`), DIR couplers in color developer, orange colored-coupler mask + Fujicolor Crystal Archive RA-4 two-stage spectral cascade, Fujifilm 4th cyan-sensitive layer, and B&W metallic silver Boolean disk occlusion mode.
- [ ] **Deferred — Metal Shared-Memory Tile Splatting & `DarkroomSession` Cache (`crystals_splat_metal.py`, `session.py`)**
  - Threadgroup SRAM dye-cloud splatting ($\ge 4\times$ faster 26 MP exports while matching `crystals.py` within `0.02` OD) + dirty-stage Unified Memory cache (`< 5 ms` Stage D readout tweaks).
- [ ] **Deferred — Interactive Desktop Darkroom UI & 60fps Grain Microscope (`app.py`)**
  - Single-window GPU viewer (`dearpygui` or `imgui-bundle` + `wgpu`) backed by `DarkroomSession` with live draggable Grain Microscope loupe and CMY optical-density histograms.

---

## 4. Quick Handoff Commands for Any Incoming Agent

```bash
# 1. Inspect available stocks
uv run --offline filmsim stocks

# 2. Run fast linter & formatter checks (works inside sandbox)
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .

# 3. Run physics test suite on Apple M2 Pro Metal GPU (requires Metal GPU device access)
uv run --offline pytest

# 4. Run quantitative sensitometry, RMS granularity & MTF benchmark (once WS-M.1 lands)
uv run --offline filmsim benchmark --stock all

# 5. Generate & develop the 14-stop synthetic HDR target + Grain Microscope crops
uv run --offline filmsim test-target --stock all

# 6. Develop user X-S20 .RAF photos placed in samples/
uv run --offline filmsim develop samples/ --stock all --microscope
```
