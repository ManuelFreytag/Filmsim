# `filmsim` Technical Documentation

This directory collects both the **current user & engine guides** for `filmsim` and the **original physics research and architecture notes** that shaped the simulator.

`filmsim` is a physics-based analog film simulator running on **Apple Silicon (Apple MLX + inline JIT Metal kernels)**. Rather than applying digital tone curves or grain overlays, it models optical scattering, chemical reaction-diffusion, procedural silver-halide ($\text{AgBrI}$) microcrystals, and Beer-Lambert CMY dye transmission across both **E-6 color reversal (slide)** and **C-41 color negative** emulsions.

---

## Implemented 5-Stage Pipeline

```mermaid
flowchart LR
    RAW["Camera RAW (.RAF/.DNG/etc.)"] --> S1["1. Linear RAW & Spectral Sensitization (raw_loader.py + spectral.py)"]
    S1 --> S2["2. Optical MTF & Halation (optics.py — MLX 2D FFT)"]
    S2 --> S3["3. Developer & DIR Chemistry (chemistry.py — MLX 2D PDE)"]
    S3 --> S4["4. AgBrI Crystal & CMY Dye Clouds (crystals.py — exact Metal / campbell)"]
    S4 --> S5["5. Beer-Lambert Readout & Export (readout/ — scanner / lightbox → JPEG or 16-bit TIFF)"]
```

1. **Stage 1 — Linear RAW & 36-Band Spectral Sensitization (`raw_loader.py`, `spectral.py`):** Decodes linear scene-referred RGB onto a physical film gate (`apsc`, `35mm`, `645`), reconstructs 36-band spectra ($380\text{–}730\text{ nm}$) using runtime-cached, SHA-256-verified reflectance LUTs (`arctic2026`, `athanor`), and integrates against independently digitized manufacturer spectral sensitivities (including Fujifilm's 4th cyan-sensitive DIR layer on supported C-41 stocks).
2. **Stage 2 — Optical Transport (`optics.py`):** 2D FFT emulsion turbidity scattering (MTF) and multi-layer film-base reflection (**halation**), including EXIF-aware specular halation recovery for remjet-off stocks.
3. **Stage 3 — Reaction-Diffusion Chemistry (`chemistry.py`):** 2D PDE developer exhaustion across high-contrast boundaries (Eberhard effect / Mackie lines modulated by `--agitation` and `--push`) plus inter-layer DIR inhibitor coupling.
4. **Stage 4 — Silver-Halide Crystals & CMY Dye Clouds (`crystals.py`):** Two engines selectable via `--grain-engine`:
   - `exact` *(default)*: Procedural cellular Poisson Monte Carlo Metal kernel simulating billions of virtual crystals on the fly in $O(1)$ memory, plus optional `--microscope` sub-micron ($0.14\,\mu\text{m/px}$) crops.
   - `campbell`: Fast $O(1)$ per-pixel shot-noise approximation for rapid drafts and fine-grain previews.
5. **Stage 5 — Film Readout & Color-Managed Export (`readout/`, `export.py`):** Fused Metal Beer-Lambert readout modeling either a narrowband Frontier/Noritsu-class RGB LED scanner (`--readout scanner`, with C-41 orange-mask inversion and `--scan-ev` printer-light control) or a broadband D55 viewing table (`--readout lightbox`), exporting ICC-profiled Display-P3 or sRGB JPEGs and optional 16-bit TIFFs.

### Why Apple MLX + Inline Metal?

Traditional mechanical physics engines (Box2D, Bullet, PhysX, MuJoCo) solve rigid-body collisions for $10^3\text{–}10^6$ moving objects, whereas a single 35mm frame contains **~10–15 billion stationary silver-halide microcrystals**. Film physics instead combines 2D FFT optics, 2D reaction-diffusion PDEs, and stateless procedural Monte Carlo kernels. **Python + Apple MLX** provides Unified Memory tensor ops and GPU FFTs alongside inline JIT-compiled Metal Shading Language (`mx.fast.metal_kernel`) without requiring a separate native build toolchain, paired directly with Python's RAW and color-science ecosystem (`rawpy`, `colour-science`, `scipy`).

---

## Documentation Index

### Current Engine & Stock Guides

| Document | Contents |
| :--- | :--- |
| **[04-grain-engines.md](./04-grain-engines.md)** | Stage 4 grain engines (`--grain-engine exact` vs. `campbell`): why both exist, $O(1)$ Campbell shot-noise math, performance/quality tradeoffs, and when to use each mode. |
| **[05-film-stock-quirks.md](./05-film-stock-quirks.md)** | Plain-English guide to implementation quirks, datasheet-vs-modeled parameters, and practical CLI nuances across all 6 bundled stocks (`provia_100f`, `velvia_50`, `velvia_100`, `pro_400h`, `eterna_500t`, `superia_400`). |

### Original Research & Design Notes

| Document | Contents |
| :--- | :--- |
| **[01-film-physics-and-prior-art.md](./01-film-physics-and-prior-art.md)** | Deconstructing silver-halide emulsion physics, why static LUTs/curves fall short, physical equations across emulsion stages, and open-source prior art (`spektrafilm`, `Filmulator`, Newson et al. 2017, `zyoung11/FE`, `vkdt`). |
| **[02-physics-and-compute-engines.md](./02-physics-and-compute-engines.md)** | Why rigid-body engines fail for photographic emulsions, Apple Silicon Unified Memory workload profiling, macOS GPU traps, and a head-to-head comparison of 7 compute engines (MLX+Metal, `wgpu-py`, Taichi, NVIDIA Warp, Rust+`wgpu`, Swift+Metal, C++/Vulkan). |
| **[03-poc-architecture-and-tradeoffs.md](./03-poc-architecture-and-tradeoffs.md)** | Original POC architecture tradeoffs (preview vs. export, spectral vs. RGB, pixel-gather vs. threadgroup tile-splatting, GUI options), Metal crystal kernel sketch, and early bootstrap roadmap. |
