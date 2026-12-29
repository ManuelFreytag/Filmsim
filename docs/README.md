# Physics-Based Film Simulation for Desktop: Research & POC Architecture

This directory documents how physics-based photographic emulsion simulations (such as [Aanalog's AaronFilm](https://www.aanalog.co/products/#aaronfilm), `spektrafilm`/`agx-emulsion`, and `Filmulator`) work under the hood, which simulation/compute engine best fits a local desktop Proof of Concept (POC), and how to architect an interactive RAW darkroom application on your machine right now.

---

## Executive Summary (TL;DR)

### 1. Which "Physics Engine" Works Best?

**Do not use a traditional mechanical/particle physics engine** (Box2D, Rapier, Bullet, PhysX, MuJoCo). Those engines solve Newtonian kinematics and collision detection (`F = ma`, BVH trees) for $10^3\text{–}10^6$ moving bodies. In real photographic film:
- A single 35mm frame contains **~10–15 billion stationary silver halide ($\text{AgX}$) microcrystals** suspended in gelatin across 3–9 emulsion layers.
- Storing 14.7 billion explicit crystal particles in RAM would require **>235 GB of memory**.
- Instead, film physics combines **three continuum & stochastic GPU compute regimes**:
  1. **Optical Transport (2D FFT Convolutions):** Emulsion turbidity scattering (MTF) and multi-layer film-base reflection (**halation**).
  2. **Chemical Development Kinetics (2D Reaction-Diffusion PDEs):** Lateral developer exhaustion (Eberhard effect / Mackie lines) and inter-layer DIR-coupler inhibition (analog color separation).
  3. **Stochastic Photochemistry & Crystal Geometry (Procedural Cellular Poisson Monte Carlo):** Generating billions of virtual crystals *on-the-fly in GPU registers* (`O(1)` memory) using deterministic cell-seeded counter PRNGs (`Philox`/`PCG`), 4-photon quantum latent-image thresholds, and Beer-Lambert CMY dye-cloud transmission.

**Recommended Engine for Your Machine (Apple M2 Pro, 16 GB Unified Memory):**
1. **Primary Choice — Python + [Apple MLX](https://github.com/ml-explore/mlx) with Inline JIT Metal Kernels (`mx.fast.metal_kernel`):**
   - Runs natively on your M2 Pro GPU with **zero-copy Unified Memory** (~200 GB/s bandwidth), ships precompiled `arm64` wheels for modern Python (managed cleanly via your installed `uv`), provides built-in GPU 2D FFTs (`mx.fft.rfft2`) and tensor ops for optics/PDE diffusion, and JIT-compiles custom **Metal Shading Language (MSL)** kernels in memory at runtime for the billion-crystal Monte Carlo loop—**without requiring Xcode.app** (`xcrun metal` is currently absent on this machine).
   - Gives direct access to Python's RAW and color-science ecosystem (`rawpy`/`LibRaw`, `colour-science`, and published Kodak/Fuji datasheet curves from `spektrafilm`).
2. **Best Cross-Platform Runner-Up — Python + `wgpu-py` (WebGPU Compute Shaders over Metal):**
   - Self-contained binary wheel (`wgpu-native`) that compiles WGSL compute shaders to Metal at runtime and can render directly to a desktop viewport without round-tripping through CPU memory, while remaining portable to Linux/Windows NVIDIA desktops later.

*(Why common GPU alternatives fail or lag on this Mac: **CUDA** does not run on Apple Silicon; **OpenGL/`ModernGL`** is frozen at OpenGL 4.1 on macOS and lacks compute shaders entirely; stock **NVIDIA Warp** is CPU-only on macOS without third-party plugins; **Taichi** lags on Python 3.13/3.14 wheels and treats Metal as Tier-2; **Native Swift/Xcode** currently hits a CommandLineTools SDK mismatch on this system unless full Xcode is installed.)*

---

### 2. Recommended Local POC Architecture

A **Hybrid Python + MLX/Metal Darkroom Pipeline** with a **Dual-Tier Interactive Viewport**:

```mermaid
flowchart LR
    RAW["Camera RAW (.CR3/.ARW/.RAF/.DNG)"] --> Ing["1. Demosaic & Spectral Sensitization (rawpy + spectral matrix)"]
    Ing --> Opt["2. Optical MTF & Halation (MLX 2D FFT)"]
    Opt --> Chem["3. Developer & DIR Diffusion (MLX 2D PDE Stencil)"]
    Chem --> Cryst["4. Procedural AgX Crystal & Dye-Cloud Kernel (MLX Custom Metal Kernel)"]
    Cryst --> Scan["5. Beer-Lambert & Virtual Scanner / Print (3D Spectral LUT)"]
    Scan --> UI["Interactive Viewport + 60fps Grain Microscope + 16-bit TIFF Export"]
```

- **Why desktop crushes an iPhone implementation:** Beyond faster sustained GPU throughput without mobile thermal throttling, 16 GB of Unified Memory lets you run **true multi-layer reaction-diffusion chemistry** (developer exhaustion + DIR inter-image color effects), **datasheet-accurate 36-band spectral dye absorption** ($380\text{–}730\text{ nm}$), and **9-sublayer emulsions** (Fast/Mid/Slow silver halide crystal distributions per R/G/B channel) on full 24–60 MP camera RAWs.
- **Interactive without waiting 2 seconds per slider move:**
  - *Fit-to-screen view* runs optics + PDE + fast 4-sample stochastic (or analytic moments) preview at 2K proxy resolution in **~20–35 ms**, progressively refining to 32+ samples when sliders pause.
  - *"Grain Microscope" loupe* evaluates the exact sub-micron cellular Poisson crystal kernel *only* on the visible $512 \times 512$ crop at **60 fps**, allowing continuous zoom down to $0.2\,\mu\text{m/pixel}$ where individual developed crystals and overlapping CMY dye clouds are visible.
  - *Full-RAW export* processes $2048 \times 2048$ tiles (<2 GB peak VRAM) into 16-bit Display-P3 / ProPhoto TIFFs in ~0.8–2.5 seconds.

---

## Documentation Index

| Document | Contents |
| :--- | :--- |
| **[01-film-physics-and-prior-art.md](./01-film-physics-and-prior-art.md)** | Deconstructing AaronFilm's "~14.7 billion crystals", why LUTs/curves fail, the 6 physical stages of silver-halide & C-41 color film, mathematical equations, and open-source prior art (`spektrafilm`, `Filmulator`, Newson et al. 2017, `zyoung11/FE`, `vkdt`). |
| **[02-physics-and-compute-engines.md](./02-physics-and-compute-engines.md)** | Why rigid-body physics engines fail, workload profiling on your Apple M2 Pro (16 GB UMA), macOS GPU traps, and a head-to-head comparison of 7 compute engines (MLX+Metal, `wgpu-py`, Taichi, NVIDIA Warp, Rust+`wgpu`, Swift+Metal, C++/Vulkan). |
| **[03-poc-architecture-and-tradeoffs.md](./03-poc-architecture-and-tradeoffs.md)** | Complete local POC architecture, 4 core engineering tradeoffs (preview vs. export, spectral vs. RGB, pixel-gather vs. threadgroup tile-splatting, GUI options), an ~80-line Metal crystal kernel sketch, `uv` bootstrap commands, and a 4-step build roadmap. |
| **[04-grain-engines.md](./04-grain-engines.md)** | Stage 4 grain engines (`--grain-engine exact` vs. `campbell`): why both exist, $O(1)$ Campbell math, performance/quality tradeoffs, and when to use each mode. |
| **[05-film-stock-quirks.md](./05-film-stock-quirks.md)** | Transparent guide to implementation quirks, datasheet-vs-modeled parameters, and practical shooting/CLI nuances across every bundled film stock (`provia_100f`, `velvia_50`, `velvia_100`, `pro_400h`, `eterna_500t`). |
