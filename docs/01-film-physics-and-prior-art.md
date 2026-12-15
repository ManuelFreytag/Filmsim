# 01. Film Physics & Prior Art: Deconstructing Crystal-Level Emulsion Simulation

## 1. Why "Color Curves + Grain Overlay" Looks Digital

Conventional film presets (Lightroom profiles, 3D LUTs, basic plugins) treat analog photography as three independent post-processing tweaks on an already-rendered RGB image: a tone curve, a color matrix/3D LUT, and an additive noise texture. Physically, real film differs in four fundamental ways that the human eye immediately notices:

1. **Image structure IS the crystals (No image exists apart from grain):**
   Digital sensors capture a continuous grid of pixel intensities onto which fake grain is added (`pixel + noise`). In analog film, there are no pixels—the image is *formed exclusively* by discrete microscopic silver halide ($\text{AgX}$) crystals turning into metallic silver filaments (B&W) or soft overlapping **Cyan, Magenta, and Yellow (CMY) dye clouds** (color C-41/E-6). Grain amplitude, clumpiness, and MTF sharpness vary nonlinearly with local exposure, crystal size tiers, and color layer depth.
2. **Emergent S-Curve from Quantum Thresholds (Not an arbitrary spline):**
   Film's famous highlight roll-off ("shoulder") and shadow compression ("toe")—the Hurter-Driffield (H&D) curve—emerge automatically from **Poisson photon statistics** and **log-normal crystal size distributions**. Large crystals capture enough photons at low exposure (high ISO, coarse grain in shadows/midtones) and saturate early; tiny crystals require intense photon flux to hit the ~4-photon latent-image threshold, preserving detail deep into extreme highlights without hard clipping.
3. **Spatial Chemical Coupling (Adjacency & Inter-Image Effects):**
   During development, bright areas rapidly consume local developing agent and release halide/DIR (Development Inhibitor Releasing) byproducts that diffuse laterally and vertically into neighboring regions:
   - **Lateral diffusion** creates **Mackie lines / Eberhard micro-contrast** (dark edges next to bright highlights get extra border contrast while massive bright areas self-compress, similar to stand development).
   - **Vertical inter-layer diffusion** (DIR couplers) causes high exposure in one color layer (e.g., Green) to chemically inhibit development in adjacent layers (Red/Blue), producing analog color purity and separation that a static per-pixel 3D LUT cannot reproduce because the effect is *spatially dependent*.
4. **Multi-Layer Optical Transport & Halation:**
   Film emulsions stack Blue-sensitive (top) $\rightarrow$ Yellow filter $\rightarrow$ Green-sensitive (middle) $\rightarrow$ Red-sensitive (bottom) layers over an acetate/polyester base. Short-wavelength blue light scatters heavily near the top; intense long-wavelength red/orange light penetrates all layers, reflects/scatters off the film base (especially when remjet anti-halation backing is absent, as in CineStill 800T), and re-exposes the **bottom Red layer first** (and strong hits spill into Green), creating signature red-orange halation halos around specular highlights.

---

## 2. Reverse-Engineering AaronFilm's "~14.7 Billion Crystals"

[AaronFilm](https://www.aanalog.co/products/#aaronfilm) by Aanalog models RAW/ProRAW images on iPhone by simulating billions of silver halide crystals (citing ~14.7 billion crystals), stocks inspired by remjet-removed Vision3 tungsten emulsions (e.g., *Liminal 640T*), progressive darkroom development, and a **Grain Microscope** that lets users zoom in to inspect crystal distributions across shadows and highlights.

### Where Does "14.7 Billion Crystals" Come From?

Do the physical emulsion math for a standard 35mm full-frame negative ($36\text{ mm} \times 24\text{ mm}$):

$$\text{Area}_{35\text{mm}} = 36\text{ mm} \times 24\text{ mm} = 864\text{ mm}^2 = 8.64 \times 10^8\,\mu\text{m}^2$$

Real color negative emulsions (like Kodak Vision3 500T or Portra 400) use tabular/cubic $\text{AgBrI}$ microcrystals ranging from $0.2\,\mu\text{m}$ to $1.8\,\mu\text{m}$ across multiple sub-layers (typically Fast, Medium, and Slow emulsions for each of Red, Green, and Blue). With an areal packing density of roughly $5.5\text{–}5.7\text{ crystals}/\mu\text{m}^2$ per color channel ($\approx 17\text{ crystals}/\mu\text{m}^2$ summed across R, G, B layers):

$$8.64 \times 10^8\,\mu\text{m}^2 \times 17.0\text{ crystals}/\mu\text{m}^2 \approx \mathbf{14.69 \times 10^9\text{ crystals}}$$

### The Algorithmic Trick: Zero-Allocation Cellular Poisson Processes

If you tried to allocate $14.7 \times 10^9$ crystals explicitly as structs in memory (even a compact 16 bytes per crystal: `x, y, radius, layer`), you would need **235.2 GB of RAM**—impossible on an iPhone (3 GB app limit) and impossible even on a 16 GB desktop.

Instead, following **Newson, Almansa, Delon, and Gousseau (2017)** (*"A Stochastic Film Grain Model for Resolution-Independent Rendering"*), stationary emulsion crystals are simulated via a **Procedural Cellular Poisson Point Process**:

1. Partition the continuous $36\text{ mm} \times 24\text{ mm}$ virtual film plane into a virtual micro-grid of cells of width $\delta$ (e.g., $\delta = 1.5\,\mu\text{m}$).
2. Assign every cell `(layer, cell_x, cell_y)` a deterministic hash seed using a counter-based GPU PRNG (`Philox-4x32` or `PCG`).
3. Whenever a GPU thread needs to evaluate light transmission at physical film coordinate $(x, y)$ (whether rendering a full 24 MP scan or zooming $20\times$ into a tiny $0.2\text{ mm}$ patch in the **Grain Microscope**!):
   - It visits only the $3 \times 3$ (or $5 \times 5$) micro-cells within the maximum dye-cloud radius $R_{\max}$ of $(x, y)$.
   - For each cell, it draws crystal count $N \sim \text{Poisson}(\lambda \delta^2)$ and generates each crystal's position $(x_i, y_i)$, size $r_i \sim \text{LogNormal}(\mu_r, \sigma_r)$, and photon absorption **on-the-fly in GPU registers**.
4. **Result:** All 14.7 billion crystals exist deterministically in continuous physical space, persist coherently when you zoom in with a Grain Microscope, and consume **0 bytes of crystal buffer RAM**.

### What Desktop Compute (Apple M2 Pro, 16 GB UMA) Unlocks Beyond Mobile

On an iPhone, thermal limits (~4–5W sustained GPU envelope) and strict 2–3 GB memory caps force heavy shortcuts (3-channel RGB approximations instead of full wavelengths, simplified or skipped PDE chemical diffusion, lower Monte Carlo sample counts). On an M2 Pro desktop (~25–30W GPU envelope, 200 GB/s unified bandwidth, 16 GB RAM), you can simulate the **complete physical darkroom**:

| Physical Mechanism | Typical Mobile App Shortcut | What Your Desktop POC Can Run |
| :--- | :--- | :--- |
| **Color Physics** | 3-channel RGB curves/matrices | **36-band spectral physics** ($380\text{–}730\text{ nm}$ @ $10\text{ nm}$) using real Kodak/Fuji datasheet sensitivities & CMY dye side-absorptions |
| **Emulsion Stack** | 3 layers (R, G, B) | **9 sub-layers** (Fast / Mid / Slow crystal size populations per R, G, B channel—critical for real highlight latitude) |
| **Chemical Kinetics** | Local per-pixel exposure lookup | **Coupled 2D Reaction-Diffusion PDEs** for lateral developer exhaustion (Mackie lines) + inter-layer DIR coupler inhibition |
| **Crystal & Dye Cloud Integration** | Low sample count or prebaked grain tiles | **True per-pixel Monte Carlo / threadgroup splatting** over 10–20B procedural crystals across full 24–60 MP RAWs |
| **Positive Inversion** | Simple math invert + white balance | Choice of **Virtual LED Film Scanner** (Frontier/Noritsu spectral LEDs) OR **Optical RA-4 Darkroom Paper** (Kodak Endura spectral print simulation) |

---

## 3. The 6-Stage Physical Simulation Pipeline

To process a digital camera RAW into a simulated scan or print from first principles, the physics decomposes cleanly into six sequential stages:

### Stage 1: RAW Linearization & Spectral Upsampling
- **Input:** Raw Bayer / X-Trans sensor values (`.CR3`, `.ARW`, `.NEF`, `.RAF`, `.DNG`) decoded via `LibRaw` (`rawpy`) with **no gamma, no tone curve, and no sharpening**—pure linear scene-referred radiance.
- **Spectral Upsampling:** Camera RGB sensors do not have the same spectral sensitivities $S(\lambda)$ as silver halide sensitizing dyes (which causes film's distinct response to tungsten lights, foliage, and skin tones). Convert linear camera RGB $\rightarrow$ CIE XYZ $\rightarrow$ smooth 36-band spectral radiance $L(x, y, \lambda)$ using **Jakob & Hanika (2019)** low-dimensional spectral upsampling tables, then integrate against published emulsion spectral sensitivity curves $S_l(\lambda)$:
  $$E_l^{(0)}(x, y) = t_{\text{exp}} \int_{380\text{ nm}}^{730\text{ nm}} L(x, y, \lambda)\, S_l(\lambda)\, d\lambda$$
  *(Optimization note: For a given scene illuminant, this linear integral collapses into a precomputed $3\times 3$ matrix or small 3D LUT without losing spectral metamerism accuracy—see [03-poc-architecture-and-tradeoffs.md](./03-poc-architecture-and-tradeoffs.md)).*

### Stage 2: Intra-Emulsion Optics (Turbidity MTF & Multi-Layer Halation)
Before photons are absorbed by crystals, light scatters inside the turbid emulsion stack:
1. **Emulsion Turbidity (MTF Blur):** Top layers (Blue) stay sharpest; deeper layers (Green, then Red) experience progressively wider narrow-angle Mie scattering ($2\text{–}15\,\mu\text{m}$ Lorentzian/Gaussian PSF).
2. **Film-Base Halation:** Fraction $\alpha_l$ of light transmitted through the stack scatters off the film base back into the bottom **Red** layer (strongest, wide radius $150\text{–}800\,\mu\text{m}$) and **Green** layer (weaker, tighter radius):
   $$E_l(x, y) = \left(E_l^{(0)} * K_{\text{MTF}, l}\right)(x, y) + \alpha_l \left(E_l^{(0)} * K_{\text{halation}, l}\right)(x, y)$$
   Because $K_{\text{halation}}$ spans hundreds of pixels on a high-res RAW, computing it via **2D GPU FFT** (`rfft2` $\rightarrow$ multiply $\rightarrow$ `irfft2`) makes a 500-pixel-radius physical halation kernel just as fast (~4 ms) as a 3-pixel blur.

### Stage 3: Silver Halide Crystal Exposure (Quantum Latent Image Formation)
Within each emulsion sub-layer $l \in \{1\dots 9\}$, crystals have cross-sectional area $A_i = \pi r_i^2$ with $r_i \sim \text{LogNormal}(\mu_l, \sigma_l)$.
- Expected absorbed actinic photons for crystal $i$:
  $$\mu_i = \eta_l \cdot A_i \cdot E_l(x_i, y_i)$$
  where $\eta_l$ is quantum sensitivity.
- Photochemistry tells us a stable catalytic silver speck ($\text{Ag}_4^+$) requires absorbing **at least $k_{\text{th}} \approx 4$ photons** (fewer than 4 thermally decay; 4 or more catalyze full crystal reduction during development). By Poisson statistics, the probability that crystal $i$ forms a latent image is:
  $$P_{\text{latent}}(\mu_i) = 1 - e^{-\mu_i} \sum_{k=0}^{k_{\text{th}}-1} \frac{\mu_i^k}{k!}$$
  When integrated over a log-normal crystal size distribution across Fast/Mid/Slow sub-layers, **this single equation naturally produces the classic S-shaped H&D film curve** (toe, linear gamma slope, and highlight shoulder) with zero hand-drawn curves!

### Stage 4: Chemical Development Kinetics (2D Reaction-Diffusion PDE)
Inspired by **Filmulator** and C-41 DIR-coupler chemistry, we evolve developer concentration $D_{\text{dev}}(x, y, t)$ and layer inhibitor concentrations $I_l(x, y, t)$ on a 2D spatial grid over development time $t \in [0, T_{\text{dev}}]$:
$$\frac{\partial \rho_l}{\partial t} = k_{\text{dev}}\, D_{\text{dev}}(x,y,t)\, \frac{\left(\rho_{l,\text{latent}}(x,y) - \rho_l(x,y,t)\right)}{1 + \beta_l I_l(x,y,t)}$$
$$\frac{\partial D_{\text{dev}}}{\partial t} = \kappa_{\text{diff}} \nabla^2 D_{\text{dev}} - \gamma \sum_l \frac{\partial \rho_l}{\partial t} + k_{\text{agitate}}\left(D_0 - D_{\text{dev}}\right)$$
$$\frac{\partial I_l}{\partial t} = \kappa_{\text{DIR}} \nabla^2 I_l + \sum_{m} c_{lm} \frac{\partial \rho_m}{\partial t}$$
- **What you get for free:**
  - Low `k_agitate` = **Stand development** (dramatic highlight dynamic-range compression + pronounced Mackie edge micro-contrast).
  - High `T_dev` = **Push processing (+1/+2 stops)** (steeper contrast, higher grain clumping in midtones, color crossover shifts).
  - Non-zero cross-layer matrix $c_{lm}$ = **DIR Coupler Inter-Image Effects** (richer, cleaner analog color separation without digital clipping).

### Stage 5: Dye Cloud Formation & Beer-Lambert Transmission
At each developed crystal site $(x_i, y_i)$:
- **Black & White Film:** Metallic silver remains as an opaque particle of radius $\tilde{r}_i$ (Boolean occlusion model: transmittance is $0$ inside any silver grain, $1$ outside).
- **Color C-41 / E-6 Film:** Metallic silver is bleached away, leaving a soft, translucent **Gaussian dye cloud** of radius $\sigma_{\text{dye}} \approx 1.5\text{–}3.0 \times r_i$ formed by oxidized developer diffusing out to react with immobile Cyan, Magenta, or Yellow dye couplers in the gelatin:
  $$d_c(x, y) = \sum_{i \in \text{developed}(c)} w_i \exp\!\left(-\frac{(x - x_i)^2 + (y - y_i)^2}{2\sigma_{\text{dye}, i}^2}\right)$$
- **Beer-Lambert Spectral Transmission:** Light passing through the developed negative obeys Beer-Lambert's law across wavelength $\lambda$ (including base + fog density $D_{\min}(\lambda)$ and the **orange colored-coupler mask** in C-41 negatives that compensates for unwanted blue/green side-absorptions of real cyan and magenta dyes!):
  $$D_{\text{total}}(x, y, \lambda) = D_{\min}(\lambda) + d_Y(x,y)\,\epsilon_Y(\lambda) + d_M(x,y)\,\epsilon_M(\lambda) + d_C(x,y)\,\epsilon_C(\lambda)$$
  $$T_{\text{neg}}(x, y, \lambda) = 10^{-D_{\text{total}}(x, y, \lambda)}$$

### Stage 6: Virtual Film Scanner or Optical Darkroom Print
A color negative is orange and inverted; the final "film look" is always a **two-stock system** (Negative + Scanner, or Negative + RA-4 Print Paper):
- **Mode A — Virtual Film Scanner (Noritsu / Fujifilm Frontier):** Narrowband R/G/B LED illuminants $L_{\text{LED}, k}(\lambda)$ shine through $T_{\text{neg}}(x,y,\lambda)$, convolve with the scanner lens PSF, normalize against unexposed film base ($D_{\min}$ orange mask), and invert density with scanner black/white point controls.
- **Mode B — Virtual RA-4 Optical Enlarger Print (Kodak Endura / Fujicolor Crystal Archive):** Shine a tungsten-halogen enlarger lamp filtered by CMY dichroic colorhead dials through $T_{\text{neg}}(x,y,\lambda)$ onto a second physical emulsion model of RA-4 photographic paper! This reproduces the unmistakable creamy highlight roll-off and deep shadow warmth of real darkroom prints.

---

## 4. Essential Open-Source Prior Art to Leverage

You do not need to measure chemical datasheets from scratch. Five open-source projects solve critical pieces of this puzzle:

| Project / Paper | Language | What It Solves Well | What to Borrow for Your POC |
| :--- | :--- | :--- | :--- |
| **[`andreavolpato/spektrafilm`](https://github.com/andreavolpato/spektrafilm)** *(formerly `agx-emulsion`)* | Python (NumPy/SciPy) | Digitized Kodak/Fuji datasheets (Portra, Vision3, Gold, Ektar, Endura paper), spectral sensitivity, CMY dye density curves, DIR couplers, RA-4 printing | **Directly reuse or vendor its digitized spectral datasheet datasets** instead of digitizing PDF curves yourself! *(Its statistical grain is approximate; replace its grain stage with crystal physics).* |
| **[Newson et al. (2017)](https://doi.org/10.5201/ipol.2017.192)** & **`silvergrain`** | C++ / CUDA / Python | Exact mathematical framework for resolution-independent cellular Poisson Boolean silver-halide crystal rendering via Monte Carlo | **The cellular Poisson PRNG indexing scheme** that lets you simulate 14.7B+ crystals in `O(1)` memory with continuous "Grain Microscope" zoom. |
| **[`CarVac/Filmulator`](https://github.com/CarVac/filmulator-gui)** | C++ / OpenMP | 2D PDE simulation of active developer diffusion, layer consumption, agitation, and stand-development Eberhard effects | **The discretized 2D reaction-diffusion PDE parameters and stability constants** for developer exhaustion & Mackie lines. |
| **[`zyoung11/FE`](https://github.com/zyoung11/FE)** | Odin + CUDA | Multi-layer Y/M/C emulsion stack + Monte Carlo Poisson log-normal crystal coverage + halation + MTF | Clean architectural reference for coupling multi-layer spectral sensitization with per-pixel Monte Carlo crystal sampling on a GPU. *(Uses CUDA, so port concepts to Metal/MLX).* |
| **[`hanatos/vkdt` (`filmsim`)](https://github.com/hanatos/vkdt)** | C / Vulkan GLSL | Real-time 42 MP RAW spectral film + print paper pipeline adapted from `agx-emulsion` | Fast spectral upsampling LUT layouts (`Jakob & Hanika 2019`) for instantaneous GPU spectral evaluation. |
