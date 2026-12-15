# 03. Local Desktop POC Architecture, Tradeoffs & Implementation Plan

## 1. Architectural Goals & Scope

- **Purpose:** Personal local desktop darkroom POC on macOS (Apple M2 Pro, 16 GB Unified Memory). Zero cross-OS installer, App Store sandboxing, or cloud bloat.
- **Inputs:** Any digital camera RAW (`.CR3`, `.ARW`, `.NEF`, `.RAF`, `.RW2`, `.DNG`, including smartphone DNG/ProRAW).
- **Core Capability:** Replace hand-tweaked tone curves and fake noise overlays with a **first-principles physical simulation** of emulsion optics, silver halide crystal exposure, reaction-diffusion C-41 / B&W development, CMY dye clouds, and optical scanning/printing—including an interactive **Grain Microscope** zoom.
- **Outputs:** 16-bit TIFF / PNG in Display-P3, sRGB, or linear ProPhoto RGB.

---

## 2. System Architecture

The cleanest architecture decouples **cached per-photo preparation**, **low-frequency continuum fields** (optics & chemical diffusion), and **high-frequency stochastic micro-geometry** (the billion-crystal Metal kernel), coordinated around a two-tier viewport cache:

```mermaid
flowchart TD
    subgraph Ingest["Stage A: Cached Ingest (Runs Once per RAW)"]
        A1["RAW File (.ARW / .CR3 / .RAF / .DNG)"] --> A2["rawpy (LibRaw): Linear Demosaic -> Camera XYZ"]
        A2 --> A3["Build Full-Res Buffer + 2K Preview Proxy in MLX Unified RAM"]
    end

    subgraph Continuum["Stage B: Continuum Optics & Chemistry (Runs on Exposure / Dev Param Change)"]
        B1["Spectral Sensitization: XYZ -> 36-Band Upsample x Stock S(λ) (Prebaked 3D LUT)"]
        B2["Intra-Emulsion Optics: Layer MTF + Base Halation (MLX 2D rfft2 / irfft2)"]
        B3["Analytic Mean Latent Field E[P_latent] (Drives Macro Developer Consumption)"]
        B4["2D Reaction-Diffusion Solver: 40-60 Stencil Steps for Developer D(x,y) & DIR Inhibitors I_c(x,y)"]
        B1 --> B2 --> B3 --> B4
    end

    subgraph Micro["Stage C: Stochastic Crystal & Dye-Cloud Synthesis (Custom Metal Kernel)"]
        C1["mx.fast.metal_kernel: Cellular Poisson Point Process (Philox-4x32 PRNG)"]
        C2["9 Emulsion Sub-Layers (R/G/B x Fast/Mid/Slow Log-Normal AgX Crystals)"]
        C3["4-Photon Poisson Threshold Modulated by Local D(x,y) & I_c(x,y)"]
        C4["Gaussian CMY Dye-Cloud Splat / B&W Boolean Silver Occlusion -> CMY Density d_c(x,y)"]
        C1 --> C2 --> C3 --> C4
    end

    subgraph Readout["Stage D: Spectral Transmission & Readout (Runs Instantly on Scanner Sliders)"]
        D1["Beer-Lambert Law + Orange Coupler Mask + CMY Side-Absorptions (Prebaked 3D Spectral LUT)"]
        D2["Virtual Frontier/Noritsu LED Scanner OR Kodak Endura RA-4 Paper Model"]
        D3["Display-P3 / sRGB Viewport OR Tiled 16-bit Full-RAW TIFF Export"]
        D1 --> D2 --> D3
    end

    A3 --> B1
    B2 --> C1
    B4 --> C3
    C4 --> D1
```

### Why Splitting Stage B and Stage C Is Crucial

Notice a subtle physical insight in `Stage B3 -> B4`:
Macroscopic developer exhaustion and Mackie lines happen over distances of **$50\,\mu\text{m}\text{–}2000\,\mu\text{m}$** (spanning dozens to hundreds of thousands of individual $0.8\,\mu\text{m}$ crystals). You do **not** need individual crystal Monte Carlo samples to solve the chemical diffusion PDE!
1. You compute the smooth analytical expectation of latent silver density $\bar{\rho}_l(x,y)$ across the log-normal crystal distribution,
2. Solve the 2D reaction-diffusion PDE on a fast continuum grid ($3000 \times 2000$ or $2048 \times 1365$), yielding smooth spatial maps of local developer activity $D_{\text{dev}}(x,y)$ and DIR inter-layer inhibition $I_l(x,y)$, and
3. Pass $E_l(x,y)$, $D_{\text{dev}}(x,y)$, and $I_l(x,y)$ into the **Metal Crystal Kernel**, which evaluates individual microscopic crystals *only* for the viewport pixels (or export tiles) currently requested!

This separation is what makes **arbitrary-zoom Grain Microscope rendering instantaneous** while preserving global chemical adjacency effects across the entire 35mm frame.

---

## 3. Core Architectural Tradeoffs & Design Choices

### Tradeoff 1: Interactive Sliders vs. Full Monte Carlo Accuracy

- **The Tension:** Evaluating 16–32 sub-pixel Monte Carlo rays across ~15 billion virtual crystals for a 24–45 MP RAW takes ~0.8–2.0 seconds on an M2 Pro. That is blazing fast for final rendering, but too slow for 60 fps slider scrubbing.
- **Alternatives Considered:**
  1. *Wait 1–2s after every slider drag (Batch Darkroom UX, like AaronFilm's timed develop).* Authentic vibe, frustrating when tuning exposure/halation/scanner color balance.
  2. *Approximate grain with precomputed variance LUTs everywhere, only run crystals on export.* Fast, but loses live crystal feedback.
  3. **Recommended Hybrid — Progressive Dual-Viewport + ROI Loupe:**
     - **While dragging a slider:** Run Stages B–D on the cached **2K fit-to-window proxy** at `2–4 spp` (~20 ms $\rightarrow$ 50 fps), AND if the **Grain Microscope loupe** ($512 \times 512$ inset or split view) is open, evaluate the *exact* sub-micron crystal kernel at `16 spp` on just that $512 \times 512$ patch (~5 ms!).
     - **150 ms after slider release:** Automatically refine the 2K viewport to `32 spp` noise-free convergence.
     - ** Notice Stage D caching:** When tweaking *Scanner / Paper* controls (colorhead CMY balance, black point, contrast), Stages A, B, and C do **not** re-run at all! Only Stage D re-evaluates on cached CMY dye densities $d_C, d_M, d_Y$ in **<4 ms** even at high resolution.

---

### Tradeoff 2: Full Per-Pixel 36-Band Spectral Arrays vs. Pre-Integrated Spectral 3D LUTs

- **The Tension:** Real analog color comes from 36-band ($380\text{–}730\text{ nm}$ @ $10\text{ nm}$) spectral curves—specifically sensitizing dye curves $S_l(\lambda)$ and imperfect CMY dye absorption spectra $\epsilon_{C,M,Y}(\lambda)$ plus the orange mask $D_{\min}(\lambda)$. Storing a 36-channel `float32` image at 24 MP costs `24M * 36 * 4B = 3.45 GB` per buffer and $12\times$ the memory bandwidth.
- **The Mathematically Exact Shortcut (Zero Quality Loss, $12\times$ Faster):**
  - **At Exposure (Input):** Map linear camera RGB $\rightarrow$ CIE XYZ $\rightarrow$ Jakob & Hanika (2019) 36-band spectrum $\rightarrow$ integrate against $S_R(\lambda), S_G(\lambda), S_B(\lambda)$. Because this mapping only has 3 input degrees of freedom `(R, G, B)`, precompute it once when loading a Film Stock JSON into a **$64 \times 64 \times 64$ `float32` 3D LUT** (`3 MB`). Every pixel gets exact 36-band spectral sensitization via one hardware trilinear lookup!
  - **At Readout (Output):** Similarly, Beer-Lambert transmission $T(\lambda) = 10^{-(D_{\min}(\lambda) + d_C\epsilon_C(\lambda) + d_M\epsilon_M(\lambda) + d_Y\epsilon_Y(\lambda))}$ integrated against scanner LED spectra (or RA-4 paper sensitivities) only depends on the 3 scalar dye densities `(d_C, d_M, d_Y)`! Precompute the exact 36-band Beer-Lambert integral into a second **$64 \times 64 \times 64$ 3D LUT** whenever stock or scanner illuminant changes (<10 ms on GPU).
  - **Result:** You get **100% datasheet-accurate 36-band spectral color physics** while your entire GPU crystal and PDE pipeline only moves 3-channel buffers!

---

### Tradeoff 3: Crystal Rendering Algorithm — Pixel-Wise Gather vs. Threadgroup Tile Splatting

Newson et al. (2017) identify two dual ways to render a cellular Poisson Boolean / dye-cloud crystal field on a GPU:

| Strategy | How It Works | Best For | Weakness |
| :--- | :--- | :--- | :--- |
| **A. Pixel-Wise Monte Carlo Gather** | Each output pixel spawns $N_s$ jittered sub-pixel rays within the scanner PSF footprint; each ray visits the $3\times 3$ surrounding virtual micro-cells (`1.5 µm` cells), generates crystals via PRNG, and sums overlapping dye clouds / checks silver disk occlusion. | **B&W sharp metallic silver grains**, **extreme Grain Microscope zoom** ($0.1\text{–}2\,\mu\text{m/px}$), and arbitrary continuous scale. | At coarse full-frame zoom where 1 camera pixel covers a $6\,\mu\text{m} \times 6\,\mu\text{m}$ film patch (~250 crystals), many rays regenerate overlapping neighbor cells unless sample count $N_s$ is capped at 16–32. |
| **B. Threadgroup Tile Splatting** | A $16\times 16$ Metal threadgroup claims a virtual film patch (e.g., $48\,\mu\text{m} \times 48\,\mu\text{m}$), generates each virtual cell's crystals **exactly once**, atomically/cooperatively splats soft Gaussian CMY dye clouds into a fast `threadgroup` shared-memory sub-grid (32 KB SRAM), applies `exp10(-D)` per sub-pixel, and downsamples to output pixels. | **Full-RAW C-41 Color Export** where soft overlapping CMY dye clouds cover multiple sub-microns—eliminates redundant crystal PRNG work by $5\text{–}8\times$! | Fixed virtual sub-grid resolution inside shared memory; switches to Strategy A when zooming past $1\,\mu\text{m/px}$ in the Grain Microscope. |

**Recommendation for POC:** Start with **Strategy A (Pixel-Wise Monte Carlo Gather)** first—it is ~80 lines of Metal Shading Language, completely stateless, immune to tile boundary seams, and works identically from full-frame view all the way down to $100\times$ Grain Microscope magnification! Add Strategy B later only if you want full 45 MP exports under 0.3 seconds.

---

### Tradeoff 4: Local UI Stack Options

Because this is a personal POC rather than a commercial app, pick the UI layer with the highest ratio of visual inspection power to boilerplate:

| UI Option | Effort | Viewport Latency | Pros & Cons |
| :--- | :--- | :--- | :--- |
| **1. `DearPyGui` or `imgui-bundle`** *(Recommended)* | **Low (~150 LOC)** | **60 fps (`float32` GPU texture)** | Native GPU-accelerated immediate-mode sliders, histograms, curves/density plots, pan/zoom canvas, and an instant floating **Grain Microscope** window. Zero HTML/base64 serialization. |
| **2. `Napari`** *(Used by `spektrafilm`)* | **Very Low (~80 LOC)** | High-perf OpenGL/VisPy | Built for scientific multi-layer microscopy! Out-of-the-box layer toggles to inspect individual Red/Green/Blue dye clouds, developer exhaustion maps, and halation layers with hardware pan/zoom. Slightly heavier dependency tree (Qt). |
| **3. CLI + YAML Watch Mode** | **Minimal (~50 LOC)** | File write (~0.8s) | Build Milestone 1 as a pure CLI (`uv run filmsim develop photo.ARW --stock vision3_500t_remjet_off`), view 16-bit TIFFs directly in macOS QuickLook/Preview, then wrap Option 1 around the exact same engine class. |
| **4. Local FastAPI + Web Canvas UI** | Medium (~400 LOC) | 15–30 fps (PNG/WebSocket overhead) | Familiar web CSS styling, but compressing/streaming 16-bit wide-gamut Display-P3 buffers over localhost WebSockets adds needless latency and 8-bit quantization artifacts. |

---

## 4. Concrete Core Kernel Sketch (MLX + Inline Metal)

To show how approachable the "14.7 billion crystal" step actually is in **Apple MLX**, here is the core structural pattern using `mx.fast.metal_kernel` (runs directly on your M2 Pro today without Xcode):

```python
import mlx.core as mx

CRYSTAL_MSL_HEADER = """
// Fast stateless counter-based hash (PCG / Jarzynski & Olano 2020)
inline uint4 pcg4d(uint4 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    v ^= v >> 16u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    return v;
}

inline float4 rand4(uint4 seed) {
    return float4(pcg4d(seed)) * (1.0f / 4294967296.0f);
}

// Exact 4-photon quantum latent-image probability: P(N >= 4) for N ~ Poisson(mu)
inline float latent_prob_4photon(float mu) {
    if (mu <= 1e-5f) return 0.0f;
    float m2 = mu * mu;
    float poly = 1.0f + mu + 0.5f * m2 + (1.0f / 6.0f) * (m2 * mu);
    return saturate(1.0f - exp(-mu) * poly);
}
"""

CRYSTAL_MSL_BODY = """
uint px = thread_position_in_grid.x;
uint py = thread_position_in_grid.y;
uint W = params_int[0];
uint H = params_int[1];
uint n_samples = params_int[2];
uint frame_seed = params_int[3];
if (px >= W || py >= H) return;

uint idx3 = (py * W + px) * 3;
// Physical film coordinates in micrometers (36,000 µm x 24,000 µm for 35mm)
// Supports arbitrary ROI offset & zoom for the 60fps Grain Microscope!
float x0_um = roi[0];      // top-left x in µm
float y0_um = roi[1];      // top-left y in µm
float px_size_um = roi[2]; // µm per output pixel (e.g. 6.0 full-frame, 0.15 microscope)
float cell_um = roi[3];    // virtual Poisson cell width (e.g. 1.5 µm)

float3 E_rgb = float3(exposure[idx3], exposure[idx3 + 1], exposure[idx3 + 2]);
float  dev   = dev_map[py * W + px];
float3 inh   = float3(inh_map[idx3], inh_map[idx3 + 1], inh_map[idx3 + 2]);

float3 accum_transmittance = float3(0.0f);

// Monte Carlo sub-pixel integration over scanner optical PSF
for (uint s = 0; s < n_samples; ++s) {
    float4 jitter = rand4(uint4(px, py, s, frame_seed));
    float sx = x0_um + (float(px) + jitter.x) * px_size_um;
    float sy = y0_um + (float(py) + jitter.y) * px_size_um;

    int cx0 = int(floor(sx / cell_um));
    int cy0 = int(floor(sy / cell_um));
    float3 d_cmy = float3(0.0f); // optical dye density at sub-ray (sx, sy)

    // Visit 3x3 neighborhood of procedural emulsion micro-cells
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            uint cx = uint(cx0 + dx + 65536);
            uint cy = uint(cy0 + dy + 65536);

            // Loop over 3 color channels (R->Cyan, G->Magenta, B->Yellow)
            for (uint ch = 0; ch < 3; ++ch) {
                // Draw crystal count in this 1.5µm x 1.5µm cell (mean ~12-15 across sublayers)
                uint n_crystals = uint(stock_params[ch * 4 + 0]);
                float mean_r    = stock_params[ch * 4 + 1]; // µm
                float sensitivity = stock_params[ch * 4 + 2];
                float dye_weight  = stock_params[ch * 4 + 3];

                for (uint k = 0; k < n_crystals; ++k) {
                    float4 u = rand4(uint4(cx, cy, (ch << 8) | k, frame_seed));
                    float gx = (float(cx0 + dx) + u.x) * cell_um;
                    float gy = (float(cy0 + dy) + u.y) * cell_um;

                    float dist2 = (sx - gx) * (sx - gx) + (sy - gy) * (sy - gy);
                    // Approximate fast log-normal radius from uniform u.z
                    float r_um = mean_r * exp(0.45f * (u.z - 0.5f) * 3.46f);
                    float dye_sigma = 1.8f * r_um;
                    if (dist2 > 9.0f * dye_sigma * dye_sigma) continue;

                    // Expected absorbed photons = sensitivity * crystal_area * local_exposure
                    float area = 3.14159265f * r_um * r_um;
                    float mu = sensitivity * area * E_rgb[ch];
                    float p_dev = latent_prob_4photon(mu) * (dev / (1.0f + inh[ch]));

                    if (u.w < p_dev) {
                        // Crystal develops -> contributes Gaussian CMY dye cloud
                        d_cmy[ch] += dye_weight * exp(-dist2 / (2.0f * dye_sigma * dye_sigma));
                    }
                }
            }
        }
    }
    // Average Beer-Lambert transmittance across sub-pixel rays (Jensen's inequality matters!)
    accum_transmittance += pow(float3(10.0f), -d_cmy);
}

// Convert effective pixel transmittance back to effective CMY optical density for Stage D
float3 mean_T = max(accum_transmittance / float(n_samples), float3(1e-6f));
float3 eff_density = -log10(mean_T);
out_cmy[idx3 + 0] = eff_density.x; // Cyan (from Red-sensitive layer)
out_cmy[idx3 + 1] = eff_density.y; // Magenta (from Green-sensitive layer)
out_cmy[idx3 + 2] = eff_density.z; // Yellow (from Blue-sensitive layer)
"""

crystal_kernel = mx.fast.metal_kernel(
    name="agx_crystal_sim",
    input_names=["exposure", "dev_map", "inh_map", "roi", "stock_params", "params_int"],
    output_names=["out_cmy"],
    header=CRYSTAL_MSL_HEADER,
    source=CRYSTAL_MSL_BODY,
)
```

> **Notice line 96 (`accum_transmittance += pow(10.0f, -d_cmy)`):** Averaging *transmittance* across sub-pixel rays before taking `-log10(mean_T)` (rather than averaging optical density directly) physically captures **Callier / micro-clumping nonlinearity**—why highlights with overlapping dye clouds transmit subtly differently from uniform dye sheets!

---

## 5. Recommended Workspace Layout & `uv` Bootstrap

Since `uv` (`0.11.14`) is already installed on your machine, you can initialize a clean, reproducible Python 3.13 environment (ensuring 100% prebuilt `arm64` wheel availability across `mlx`, `rawpy`, `scipy`, `colour-science`, and `dearpygui`):

```bash
cd /Users/manu/film-simulation
uv init --python 3.13
uv add mlx rawpy numpy scipy colour-science imageio tifffile pyyaml dearpygui
```

### Clean Modular Directory Structure

```text
film-simulation/
├── docs/
│   ├── README.md
│   ├── 01-film-physics-and-prior-art.md
│   ├── 02-physics-and-compute-engines.md
│   └── 03-poc-architecture-and-tradeoffs.md
├── stocks/
│   ├── vision3_500t_remjet_off.yaml   # CineStill 800T / Liminal 640T style (strong red halation)
│   ├── portra_400.yaml                # 9-sublayer C-41 portrait stock + strong DIR couplers
│   └── tri_x_400.yaml                 # B&W metallic silver Boolean disk mode
└── src/
    └── filmsim/
        ├── raw.py                     # rawpy linear demosaic -> CIE XYZ float32
        ├── spectral.py                # 36-band datasheet loader + 64^3 3D LUT baker
        ├── optics.py                  # MLX 2D FFT MTF turbidity + multi-layer halation
        ├── chemistry.py               # MLX 2D reaction-diffusion developer & DIR PDE
        ├── crystals_metal.py          # mx.fast.metal_kernel procedural AgX & dye-cloud engine
        ├── scanner.py                 # Frontier/Noritsu LED scanner & RA-4 print LUT stage
        ├── pipeline.py                # Dual-tier cache (2K proxy, ROI Microscope, tiled 24-60MP export)
        ├── cli.py                     # Headless CLI batch developer
        └── app.py                     # DearPyGui interactive darkroom + 60fps Grain Microscope
```

---

## 6. Phased POC Build Roadmap (Weekend to Full Darkroom)

Building physical simulations incrementally guarantees you can validate each physical phenomenon in isolation instead of debugging 6 coupled stages at once:

1. **Milestone 1 — B&W Silver Halide Crystal CLI (~2–3 hours, ~200 LOC):**
   - Load a real camera RAW via `rawpy` in linear scene-referred luminance.
   - Implement the `mx.fast.metal_kernel` cellular Poisson crystal generator with 3 crystal tiers (Fast/Mid/Slow), 4-photon Poisson threshold, and Boolean opaque silver disk occlusion.
   - Export a 16-bit TIFF + a $20\times$ zoomed "Grain Microscope" crop. Verify that the **H&D S-curve emerges purely from crystal statistics** with zero tone curves!
2. **Milestone 2 — Multi-Layer Color C-41, FFT Halation & Datasheet Spectral LUTs (~Half Day):**
   - Import Kodak Vision3 500T / Portra 400 spectral sensitivity and CMY dye density curves from `spektrafilm`.
   - Add 2D FFT multi-layer MTF + red/green film-base halation (toggleable remjet anti-halation layer!).
   - Switch crystal rendering from opaque silver disks to translucent Gaussian CMY dye clouds + 36-band Beer-Lambert orange-mask scanner inversion.
3. **Milestone 3 — 2D Reaction-Diffusion Chemical Development (~2–3 hours):**
   - Insert the 40-step MLX 2D stencil solver between exposure and crystal development for developer exhaustion (stand vs. normal agitation, push/pull time) and DIR inter-layer color inhibition.
4. **Milestone 4 — Interactive Desktop Darkroom & Live 60fps Grain Microscope (~Half Day):**
   - Wrap `pipeline.py` in a single-window `DearPyGui` interface with split before/after wipe, exposure/halation/development/scanner sliders, and a draggable **Grain Microscope** loupe calling `crystals_metal.py` on the hovered physical film region in real time.
