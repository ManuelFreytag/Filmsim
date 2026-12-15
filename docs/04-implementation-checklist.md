# 04. Multi-Agent Implementation & Collaboration Checklist

This document is the operational handoff blueprint for subagents (or human contributors) extending `filmsim`. It records the **exact verified baseline**, **environment constraints on this Apple M2 Pro machine**, **file-ownership boundaries** to prevent merge conflicts during parallel subagent execution, and **atomic task checklists** with acceptance criteria.

---

## 1. Subagent Orientation & Environment Rules (Read First)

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

## 2. Completed Baseline Inventory (`[x]` Verified Working)

The core **E-6 Color Reversal (Fujichrome Provia 100F & Velvia 50)** pipeline is implemented, formatted, and passing all physics tests:

- [x] **Research & Architectural Specs** (`docs/README.md`, `docs/01-film-physics-and-prior-art.md`, `docs/02-physics-and-compute-engines.md`, `docs/03-poc-architecture-and-tradeoffs.md`).
- [x] **Project Packaging & Dependencies** (`pyproject.toml`, `uv.lock` with `mlx`, `rawpy`, `colour-science`, `scipy`, `tifffile`, `pillow`, `pyyaml`, `ruff`, `pytest`).
- [x] **Stock Datasheet Loader & Fujichrome E-6 YAMLs** (`src/filmsim/stocks.py`, `stocks/provia_100f.yaml` [RDP III / AF3-036E], `stocks/velvia_50.yaml` [RVP 50 / AF3-0221E2]).
- [x] **X-S20 `.RAF` & HDR Image Loader** (`src/filmsim/raw_loader.py`): Linear `rawpy` (LibRaw 0.22+ 3-pass Markesteijn for 6x6 X-Trans CMOS 4), automatic macOS `sips` CoreImage fallback for lossy-compressed `.RAF`s, EV compensation, and optional center-weighted auto-exposure.
- [x] **36-Band ($380\text{–}730\text{ nm}$) Spectral Engine** (`src/filmsim/spectral.py`): Smooth D65 reflectance basis upsampling, layer spectral sensitization matrix, Gauss-Newton neutral coupler balancer, and $64^3$ Beer-Lambert CMY + unwanted side-absorptions + D55 lightbox 3D LUT.
- [x] **2D GPU FFT Intra-Emulsion Optics** (`src/filmsim/optics.py`): Reflect-padded frequency-domain Mie turbidity MTF (`Gaussian OTF`) + wide-angle exponential film-base halation (`Hankel 2D OTF`).
- [x] **2D Reaction-Diffusion E-6 First-Developer Chemistry** (`src/filmsim/chemistry.py`): Continuum solver for lateral First-Developer exhaustion (Mackie-line acutance) and cross-layer iodide inter-image inhibition (Velvia color purity).
- [x] **Procedural Multi-Billion Crystal & Dye-Cloud Metal Kernel** (`src/filmsim/crystals_metal.py`): Tiled `mx.fast.metal_kernel` using `PCG4D` cellular Poisson point process (`0 B` crystal RAM), 3 crystal speed tiers (Slow/Medium/Fast), 4-photon quantum threshold, E-6 reversal dye cloud formation, analytical Gaussian sub-aperture pre-filtering (Selwyn resolution independence), and automatic 48x48 GPU self-calibration of `D_max` and 18% middle-gray sensitivity.
- [x] **Pipeline Orchestrator, Metal Trilinear 3D LUT & Grain Microscope** (`src/filmsim/pipeline.py`): Full 6-stage pipeline + sub-micron ($0.12\text{–}0.14\,\mu\text{m/px}$) Grain Microscope renderer + 16-bit deflate TIFF / 96%-quality JPEG exporter.
- [x] **Synthetic 14-Stop HDR Target, `samples/` Drop Folder, CLI & Physics Tests** (`src/filmsim/synthetic_target.py`, `samples/README.md`, `src/filmsim/cli.py`, `tests/test_pipeline.py` — 5/5 passing).

---

## 3. Parallel Workstream Topology & File-Ownership Boundaries

To run multiple subagents concurrently (using `workspace: "share"` or `"branch"`), assign each subagent **one workstream** below. File ownership is partitioned so workstreams touch disjoint files wherever possible.

```mermaid
flowchart TD
    Base["Verified Baseline (E-6 Provia 100F + Velvia 50 CLI)"]
    Base --> WS1["Workstream 1: X-S20 RAF EXIF, DR200/400 & Daylight WB"]
    Base --> WS2["Workstream 2: C-41 Negative + RA-4 Print & B&W Acros"]
    Base --> WS3["Workstream 3: Metal Threadgroup Tile-Splatting & Session Cache"]
    Base --> WS5["Workstream 5: ISO Sensitometry, RMS=8/9 & MTF Verification Suite"]
    WS3 --> WS4["Workstream 4: Interactive Desktop Darkroom UI + 60fps Loupe"]
```

| Workstream | Primary Owned Files (Create / Edit Freely) | Shared Touchpoints (Additive Changes Only) | Can Run in Parallel With |
| :--- | :--- | :--- | :--- |
| **WS1: X-S20 `.RAF` & Spectral Input Fidelity** | `src/filmsim/exif_fuji.py` *(new)*, `src/filmsim/raw_loader.py`, `tests/test_raw_fuji.py` *(new)* | `DevelopConfig` in `pipeline.py`, flags in `cli.py` | WS2, WS3, WS5 |
| **WS2: C-41 Negative (+ RA-4 Paper) & B&W Acros** | `src/filmsim/c41_print.py` *(new)*, `stocks/superia_400.yaml`, `stocks/pro_400h.yaml`, `stocks/reala_100.yaml`, `stocks/acros_100_ii.yaml`, `tests/test_c41_bw.py` *(new)* | `FilmStock` optional fields in `stocks.py`, `process` branch in `crystals_metal.py` & `pipeline.py` | WS1, WS3, WS5 |
| **WS3: Metal Tile-Splatting & Interactive Cache** | `src/filmsim/crystals_splat_metal.py` *(new)*, `src/filmsim/session.py` *(new)*, `tests/test_splat_session.py` *(new)* | Optional `kernel_mode` field on `DevelopConfig` | WS1, WS2, WS5 |
| **WS4: Interactive Desktop Darkroom UI** | `src/filmsim/app.py` *(new)*, `tests/test_app_headless.py` *(new)* | `pyproject.toml` (`dearpygui` or `wgpu`+`imgui-bundle`), `ui` subcommand in `cli.py` | WS1, WS2, WS5 *(best after WS3 `session.py`)* |
| **WS5: Quantitative Sensitometry & Datasheet QA** | `src/filmsim/sensitometry.py` *(new)*, `tests/test_sensitometry.py` *(new)* | `benchmark` subcommand in `cli.py` | WS1, WS2, WS3, WS4 |

> **Contract Rule for Shared Files (`stocks.py`, `pipeline.py`, `cli.py`):**
> All new dataclass fields on `FilmStock` or `DevelopConfig` **must have backwards-compatible defaults** so existing YAML files (`provia_100f.yaml`, `velvia_50.yaml`) and `tests/test_pipeline.py` continue passing without modification.

---

## 4. Atomic Task Checklist by Workstream

### Workstream 1 — Fujifilm X-S20 `.RAF` Fidelity, DR Modes & Daylight WB
*Goal: Eliminate exposure/color discrepancies when comparing physics-developed X-S20 `.RAF` files directly against out-of-camera X-S20 Film Simulation `.JPG`s.*

- [ ] **WS1.1 — Parse Fujifilm `DR100` / `DR200` / `DR400` & `RawExposureBias` Metadata**
  - **Files:** `src/filmsim/exif_fuji.py` *(new)*, `src/filmsim/raw_loader.py`, `tests/test_raw_fuji.py` *(new)*.
  - **Context:** When the X-S20 shoots in `DR200` or `DR400` (often triggered automatically by `DR Auto`), the camera underexposes the raw sensor by `-1.0 EV` (`DR200`) or `-2.0 EV` (`DR400`) to protect highlights and records the offset in Fujifilm MakerNotes (`DevelopmentDynamicRange` / `RawExposureBias`). Without reading this tag, `DR400` `.RAF`s develop 1–2 stops too dark unless `--auto-exposure` is passed.
  - **Implementation:** Inspect `.RAF` header / TIFF IFD / MakerNote bytes (or `rawpy` metadata / lightweight binary tag parser—no external `exiftool` binary dependency required) to detect Fujifilm exposure bias and apply exact $+1.0$ or $+2.0$ EV linear restoration automatically when `honor_fuji_dr=True` (default).
  - **Acceptance Criteria:** Unit test with synthetic/mocked `.RAF` MakerNote headers verifies `DR100 -> 0.0 EV`, `DR200 -> +1.0 EV`, `DR400 -> +2.0 EV` gain adjustment.

- [ ] **WS1.2 — Fixed Daylight (5500K) Slide White-Balance Option (`--wb as-shot | daylight | auto`)**
  - **Files:** `src/filmsim/raw_loader.py`, `src/filmsim/cli.py`, `tests/test_raw_fuji.py`.
  - **Context:** Real Provia 100F and Velvia 50 are *daylight-balanced* (5500K) emulsions: shooting under warm golden-hour sun or tungsten lamps without an 80A cooling filter produces iconic warm amber casts, whereas `use_camera_wb=True` neutralizes the illuminant if the X-S20 was set to Auto WB.
  - **Implementation:** Support `wb_mode: Literal["as-shot", "daylight", "auto"] = "as-shot"`. In `"daylight"` mode, decode `rawpy` using camera daylight multipliers (`use_camera_wb=False, use_auto_wb=False, user_wb=...` derived from `raw.daylight_whitebalance`).
  - **Acceptance Criteria:** CLI accepts `--wb {as-shot,daylight,auto}`; tests verify `"as-shot"` remains default and `"daylight"` preserves scene color-temperature shifts.

- [ ] **WS1.3 — Full $64^3$ Jakob & Hanika (2019) Spectral Upsampling Input LUT**
  - **Files:** `src/filmsim/spectral.py`, `tests/test_spectral_upsampling.py` *(new)*.
  - **Context:** Currently Stage 1 uses a smooth 3-lobe reflectance basis ($3 \times 3$ linear actinic projection). Upgrading Stage 1 to a prebaked $64^3$ 3D LUT using `colour-science` reflectance recovery (`Meng 2015` or `Jakob & Hanika 2019` sigmoid spectra) improves metamerism accuracy for extreme saturated narrowband colors (neon signs, tail lights, deep violet flowers) while keeping neutral grays exact.
  - **Acceptance Criteria:** Neutral axis `R == G == B` maps to `E_R == E_G == E_B` within `1e-4`; GPU trilinear LUT execution adds `< 3 ms` on a 26 MP frame.

---

### Workstream 2 — Additional Fujifilm Processes & Stocks (C-41 + RA-4 Print & B&W Acros)
*Goal: Expand beyond E-6 slide film so the user can compare physics simulations against X-S20's **Classic Neg.**, **PRO Neg.**, **Reala Ace**, and **ACROS** modes.*

- [ ] **WS2.1 — C-41 Color Negative + Fujicolor Crystal Archive RA-4 Print / Scanner Stage**
  - **Files:** `src/filmsim/c41_print.py` *(new)*, `src/filmsim/crystals_metal.py`, `src/filmsim/pipeline.py`, `tests/test_c41_bw.py` *(new)*.
  - **Physics Differences from E-6:**
    1. **Forward Crystal Development:** In `crystals_metal.py`, add an `int_params[4]` process flag (`0 = E-6 reversal` where `u.w >= p_dev` forms dye; `1 = C-41 negative` where `u.w < p_dev` forms dye!).
    2. **DIR Couplers in Color Developer:** In C-41, oxidized color developer releases DIR inhibitors directly proportional to dye formation, creating edge Mackie lines and inter-layer color correction.
    3. **Orange Colored-Coupler Mask & Two-Stage Spectral Cascade:** C-41 negatives have high blue/green minimum density ($D_{\min} \approx [0.22, 0.58, 0.88]$) because colored couplers self-mask dye side-absorptions; bake the Stage 6 $64^3$ 3D LUT by passing transmitted enlarger light $T_{\text{neg}}(\lambda)$ through **Fujicolor Crystal Archive RA-4 paper** sensitometry (or virtual Fujifilm Frontier LED scanner inversion with auto black/white point).
  - **Acceptance Criteria:** Increasing scene exposure *increases* negative `cmy_optical_density` and *increases* final printed/scanned positive sRGB luminance monotonically; 18% gray calibrates to neutral sRGB middle gray.

- [ ] **WS2.2 — Fujifilm 4th-Color-Layer C-41 Stock Datasheets (`superia_400`, `pro_400h`, `reala_100`)**
  - **Files:** `stocks/superia_400.yaml`, `stocks/pro_400h.yaml`, `stocks/reala_100.yaml`, `src/filmsim/spectral.py`.
  - **Context:** Fujifilm's signature C-41 stocks (**Superia X-TRA 400** $\leftrightarrow$ X-S20 *Classic Neg.*; **Pro 400H** $\leftrightarrow$ X-S20 *PRO Neg.*; **Superia Reala 100** $\leftrightarrow$ X-S20 *Reala Ace*) use Fujifilm's patented **4th Cyan-Sensitive Layer** peaking around $500\text{–}510\text{ nm}$ (blue-green gap) that releases DIR inhibitors into the Red/Magenta layers to prevent fluorescent green casts and render distinct cyan-emerald shadows vs. warm skin tones.
  - **Implementation:** Model the 4th cyan-sensitive spectral lobe in Stage 1 spectral sensitization (`spectral.py`) feeding differential inter-layer inhibition into the Red/Green channels without expanding the 3-channel crystal buffer.
  - **Acceptance Criteria:** All 3 stocks load cleanly via `filmsim stocks`, pass neutral-gray calibration, and `superia_400` exhibits coarser ISO-400 RMS granularity than `reala_100`.

- [ ] **WS2.3 — B&W Metallic Silver Boolean Disk Mode + `acros_100_ii.yaml` (X-S20 ACROS)**
  - **Files:** `stocks/acros_100_ii.yaml` *(new)*, `src/filmsim/crystals_metal.py`, `src/filmsim/pipeline.py`, `tests/test_c41_bw.py`.
  - **Physics:** Unlike translucent chromogenic dye clouds, developed B&W crystals form opaque filamentary metallic silver grains (**Boolean occlusion model**: a sub-pixel ray hitting any developed silver grain of radius $r_{\text{Ag}}$ has transmittance `0`, otherwise `1` + gelatin base density, followed by optical condenser/diffuser enlarger print onto silver-gelatin Grade 2/3 paper!). Model **Fujifilm Neopan 100 Acros II**'s orthopanchromatic red drop-off above $630\text{ nm}$ and Super-Fine-$\Sigma$ crystal distribution.
  - **Acceptance Criteria:** `uv run filmsim develop <raf> --stock acros_100_ii` produces a monochrome 16-bit output with emergent H&D curve, strong Mackie-line micro-contrast, and fine highlight-to-midtone grain transition matching X-S20's famous nonlinear ACROS grain character.

---

### Workstream 3 — Metal Shared-Memory Tile Splatting & Interactive Session Cache
*Goal: Cut full 26.1 MP X-S20 `.RAF` render times from ~2–3s down to <0.35s and enable <25 ms slider updates for an interactive GUI.*

- [ ] **WS3.1 — Threadgroup Shared-Memory Dye-Cloud Splatting Kernel (`crystals_splat_metal.py`)**
  - **Files:** `src/filmsim/crystals_splat_metal.py` *(new)*, `tests/test_splat_session.py` *(new)*.
  - **Context:** Our baseline pixel-wise gather kernel (`crystals_metal.py`) is stateless and supports arbitrary $0.12\,\mu\text{m/px}$ microscope zoom, but at full-frame scan pitch ($5.77\,\mu\text{m/px}$) neighboring sub-pixel rays redundantly regenerate overlapping virtual micro-cells.
  - **Implementation:** Write a tile-cooperative `mx.fast.metal_kernel` where each $16 \times 16$ threadgroup allocates a `threadgroup float` shared-memory sub-grid (fitting comfortably inside Apple M2 Pro's 32 KB threadgroup SRAM), generates each overlapping $1.6\,\mu\text{m}$ cell's crystals **once**, splats Gaussian CMY dye clouds into SRAM, integrates Beer-Lambert `exp2(-3.3219 * d)` across sub-pixels, and writes effective CMY density. Keep `crystals_metal.py` as the exact reference and Grain Microscope renderer!
  - **Acceptance Criteria:** Statistical mean and RMS standard deviation across a 10-step exposure wedge match `crystals_metal.py` within `0.02` optical density units while running $\ge 4\times$ faster on a $6240 \times 4160$ array.

- [ ] **WS3.2 — Stateful `DarkroomSession` Multi-Stage Cache (`session.py`)**
  - **Files:** `src/filmsim/session.py` *(new)*, `tests/test_splat_session.py`.
  - **Implementation:** Encapsulate dirty-stage invalidation on Unified Memory arrays:
    - Changing *RAW file*: runs Stage A (`raw_loader`) and builds both full-res and 2K proxy buffers.
    - Changing *EV / halation / agitation*: re-runs Stages B & C on the 2K proxy (`4 spp`, target `< 25 ms`), queuing `24 spp` convergence on idle.
    - Changing *Lightbox / Scanner / Print exposure or color balance*: re-runs **only Stage D** (`_apply_cmy_spectral_lut`) on cached `cmy_density` in `< 5 ms`.
    - Panning/zooming *Grain Microscope*: calls `render_grain_microscope_patch` on cached `actinic_opt`, `dev_act`, `iodide_inh` (`512x512`, `< 8 ms`).
  - **Acceptance Criteria:** Unit test verifies Stage B/C kernels are not re-invoked when only Stage D lightbox parameters change, and microscope queries complete in `< 15 ms` on M2 Pro.

---

### Workstream 4 — Interactive Desktop Darkroom UI & Live 60fps Grain Microscope
*Goal: Provide a fluid local desktop GUI on macOS without web/Electron serialization overhead (depends on or integrates cleanly with WS3.2 `DarkroomSession`).*

- [ ] **WS4.1 — Single-Window GPU Darkroom Viewer (`src/filmsim/app.py`)**
  - **Files:** `src/filmsim/app.py` *(new)*, `pyproject.toml`, `src/filmsim/cli.py`, `tests/test_app_headless.py` *(new)*.
  - **Recommended Stack:** `dearpygui` or `imgui-bundle` + `wgpu`/`rendercanvas` (verify prebuilt `cp313-macosx_arm64` wheel installs cleanly via `uv add`).
  - **Features:**
    - File picker / `samples/` browser for `.RAF` files.
    - Stock dropdown (`Provia 100F`, `Velvia 50`, plus any WS2 stocks), Film Format selector (`35mm`, `APS-C`, `645`), EV slider (`-3..+3 EV`), Halation toggle/multiplier, Agitation (Stand $\leftrightarrow$ Rotary) slider, and Lightbox flare/exposure trim.
    - RGB optical-density histogram (`C`, `M`, `Y` density distributions).
    - "Export Full-Res 16-bit TIFF / JPEG" button running tiled full-RAW export with progress indicator.

- [ ] **WS4.2 — Draggable Live 60fps Grain Microscope Loupe**
  - **Files:** `src/filmsim/app.py`.
  - **Features:** Clicking or hovering over any region of the main photo updates a $512 \times 512$ Grain Microscope panel with a continuous magnification slider from `1x` ($5.77\,\mu\text{m/px}$) down to `50x` ($0.11\,\mu\text{m/px}$), displaying physical scale bar in micrometers (e.g. `|-- 10 µm --|`) and local mean CMY optical densities.
  - **Acceptance Criteria:** `uv run filmsim ui` launches cleanly on macOS; headless view-model / controller tests pass in `pytest`.

---

### Workstream 5 — Quantitative Sensitometry & Datasheet Verification Harness
*Goal: Prove mathematically and empirically that the emergent physics matches Fujifilm's published AF3-036E (Provia 100F) and AF3-0221E2 (Velvia 50) engineering curves.*

- [ ] **WS5.1 — Virtual Sensitometer, ISO 10508 Micro-Densitometer & Slanted-Edge MTF (`sensitometry.py`)**
  - **Files:** `src/filmsim/sensitometry.py` *(new)*, `tests/test_sensitometry.py` *(new)*, `src/filmsim/cli.py` (`uv run filmsim benchmark`).
  - **Measurements to Implement:**
    1. **H&D Characteristic Curve Extractor:** Expose a 41-step $\log_{10} H$ wedge (`-3.0` to `+1.5` log-lux-seconds rel), measure Status-A / CMY optical densities $D_C, D_M, D_Y$, and compute mid-scale gamma ($\gamma$), dynamic range latitude, $D_{\min}$, and $D_{\max}$.
    2. **ISO 10508 Diffuse RMS Granularity:** Render a high-resolution ($0.25\,\mu\text{m/px}$) uniform patch exposed to net optical density $D = 1.00$, convolve with an exact **$48.0\,\mu\text{m}$ diameter circular micro-densitometer aperture**, and report $\text{RMS} = 1000 \cdot \sigma_D$ (asserting Provia 100F lands near datasheet `RMS = 8` and Velvia 50 near `RMS = 9`).
    3. **Slanted-Edge MTF (ISO 12233):** Measure spatial frequency response from `1` to `120 cycles/mm`, verifying both the low-frequency **>103% First-Developer Mackie-line chemical adjacency boost** (`5–15 cycles/mm`) and high-frequency emulsion MTF roll-off (`50%` response near `40–55 cycles/mm`).
  - **Acceptance Criteria:** `uv run filmsim benchmark --stock all` outputs a clean markdown/JSON sensitometric report to `output/sensitometry_report.md` (and optional SVG curve plots without heavy GUI deps), and `tests/test_sensitometry.py` enforces physical bounds in CI.

---

## 5. Quick Handoff Commands for Any Incoming Agent

```bash
# 1. Inspect available stocks
uv run --offline filmsim stocks

# 2. Run fast linter & formatter checks (works inside sandbox)
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .

# 3. Run physics test suite on Apple M2 Pro Metal GPU (requires Metal GPU device access)
uv run --offline pytest

# 4. Generate & develop the 14-stop synthetic HDR target + 0.12 µm/px Grain Microscope triptychs
uv run --offline filmsim test-target --stock all

# 5. Develop user X-S20 .RAF photos placed in samples/
uv run --offline filmsim develop samples/ --stock all --microscope
```
