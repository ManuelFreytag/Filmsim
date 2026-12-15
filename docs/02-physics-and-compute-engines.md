# 02. Physics & Compute Engine Evaluation (Apple M2 Pro Desktop)

## 1. First Principle: Why Traditional "Physics Engines" Are the Wrong Tool

When developers hear *"physics simulation of film crystals"*, it is natural to look first at popular physics engines: **Box2D, Rapier, Bullet, PhysX, MuJoCo, Project Chrono**, or SPH fluid/particle engines.

**None of those engines fit photographic film simulation.** Understanding why saves weeks of dead-end prototyping:

| Dimension | Mechanical / Particle Physics Engines (Rapier, Bullet, Box2D, MuJoCo) | Photographic Emulsion Physics (Optics + PDE Chemistry + Stochastic Crystals) |
| :--- | :--- | :--- |
| **Governing Equations** | Newtonian rigid/soft-body mechanics ($F = ma$), impulse constraints, spatial BVH collision trees | Fourier optics (FFT convolutions), 2D reaction-diffusion PDEs ($\partial_t C = \kappa\nabla^2 C - R$), Poisson photon statistics, Beer-Lambert optical density |
| **Particle Motion** | Bodies move, collide, and bounce every frame | Silver halide crystals are **locked stationary inside solid gelatin** during exposure and only undergo scalar phase/chemical reactions in place |
| **Entity Count** | $10^3\text{–}10^5$ rigid bodies (up to $\sim 10^6\text{–}10^7$ simple SPH particles) | **$1.0\text{–}1.5 \times 10^{10}$ (10–15 billion) microcrystals** per 35mm frame |
| **Memory Model** | Explicit per-particle state arrays (`pos`, `vel`, `rot`, collider AABB $\ge 64\text{ B}$/entity $\rightarrow$ **~900 GB RAM** for 14.7B crystals) | **Implicit / Procedural (`0 B` per crystal)**: crystals are generated deterministically on-the-fly inside GPU registers per micro-cell |

What you actually need is a **GPU Spatial & Scientific Compute Engine** capable of executing three tight kernels back-to-back in unified GPU memory:
1. **2D Fast Fourier Transforms (FFTs)** for wide-radius multi-layer optical halation and MTF scattering.
2. **2D Stencil PDE Iteration** ($30\text{–}80$ steps) for lateral developer exhaustion and inter-layer DIR inhibitor diffusion.
3. **Custom High-Throughput GPU Compute Shaders** with fast counter-based PRNG (`Philox`/`PCG`), register loops, and shared `threadgroup` memory for evaluating billions of procedural $\text{AgX}$ crystals and overlapping Gaussian CMY dye clouds.

---

## 2. Target Hardware & Toolchain Profile (Your Local Machine)

An engine recommendation for a local, non-distributed POC should take full advantage of what is sitting on your desk right now. Inspecting this machine reveals:

- **SoC:** **Apple M2 Pro** (`Mac14,9`)
  - **CPU:** 12 cores (8 Performance + 4 Efficiency)
  - **GPU:** M2 Pro integrated Apple Family 8 GPU (16–19 GPU cores, ~5.3–6.8 TFLOPS `FP32`, hardware fast transcendentals `exp`/`log`, 32 KB `threadgroup` shared memory per compute unit)
  - **Memory:** **16 GB Unified Memory (~200 GB/s bandwidth)**
- **Installed Local Tooling:**
  - `Python 3.14.2` and `uv 0.11.14` (`/opt/homebrew/bin/uv` — can spin up isolated Python 3.12, 3.13, or 3.14 environments in seconds)
  - `brew`, `clang`, `node`
  - **Important Environment Constraints Discovered:**
    1. `rustc`/`cargo` are not currently installed.
    2. Full `Xcode.app` is **not** installed (`xcrun metal` offline shader compiler is unavailable), and the Command Line Tools `swift` binary currently has a minor SDK version mismatch (`6.2.1.4.7` vs `6.2.1.4.8`).
    3. **However**, macOS ships `Metal.framework`'s **runtime JIT shader compiler** (`MTLDevice.newLibraryWithSource`) inside the OS itself! Frameworks like **Apple MLX** and **`wgpu-py`** invoke `Metal.framework` directly from precompiled C/ObjC wheels—meaning they compile and run full-speed Metal GPU kernels on your M2 Pro **right now with zero Xcode installation**.

### Three Critical macOS / Apple Silicon Traps to Avoid

1. **No CUDA:** Any engine or open-source repo whose GPU backend is CUDA-only (e.g., `zyoung11/FE`, CuPy, PyCUDA, stock `warp-lang` GPU mode) will either fail to install or silently fall back to slow CPU execution on M2 Pro.
2. **No OpenGL Compute Shaders on macOS:** Apple froze macOS OpenGL at version **4.1** (and deprecated it). GPU compute shaders (`glDispatchCompute`, SSBOs) were introduced in **OpenGL 4.3**. Therefore, popular Python graphics libraries like **`ModernGL` or `PyOpenGL` cannot run compute shaders on macOS**.
3. **No Native Hardware `FP64` on Apple GPUs:** Apple Silicon GPUs execute `float32` and `float16` at full speed, while `float64` is either unsupported in Metal Shading Language or software-emulated at a massive penalty. Always store linear RAW radiance and optical densities in `float32` (or `log2`/`log10` density `float16`/`float32`, which easily preserves 16+ stops of dynamic range).

---

## 3. Head-to-Head Evaluation of 7 Candidate Compute Engines

| Engine / Stack | M2 Pro GPU Backend | Works Today Without Xcode? | 2D FFT & Array Ops Built-In? | Custom Crystal Kernel Ergonomics | RAW + Spectral Ecosystem (`rawpy`, `colour`) | POC Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Python + Apple MLX (`mx.fast.metal_kernel`)** | **Native Metal (Tier-1)** | **Yes** (`uv add mlx`) | **Yes** (`mx.fft.rfft2`, full NumPy-like API) | Inline Metal Shading Language (MSL) string JIT-compiled in Python | **Direct zero-copy** | **#1 Recommended Winner** |
| **2. Python + `wgpu-py` (WebGPU)** | **Metal via `wgpu-native`** | **Yes** (`uv add wgpu`) | No (write WGSL or pair with NumPy/MLX) | Clean WGSL compute shaders + direct GPU viewport swapchain | Direct (`memoryview` / NumPy) | **#2 Best Cross-Platform Runner-Up** |
| **3. Python + Taichi (`taichi-lang`)** | Metal (Tier-2) | Needs `--python 3.12` via `uv` | Manual kernels (no fast native 2D FFT) | Very clean Python `@ti.kernel` DSL | Direct (NumPy) | **#3 Good DSL, Slower Maintenance** |
| **4. Python + NVIDIA Warp (`warp-metal`)** | Stock = CPU-only; GPU via 3rd-party `warp-metal` | Via community plugin | Limited (tile FFTs / external) | Excellent `@wp.kernel` Python JIT + autodiff | Direct (NumPy) | **#4 Best on NVIDIA RTX, Awkward on Mac** |
| **5. Rust + `wgpu` + `egui`** | **Metal via `wgpu`** | Needs `rustup` install | Manual (`rustfft` on CPU or custom WGSL) | Clean WGSL + ultra-responsive native `egui` UI | Weak (`rawler` < `LibRaw`; no `colour-science`) | **#5 Great Standalone App, Slower R&D** |
| **6. Native Swift + Metal + `CIRAWFilter`** | **Native Metal (Tier-1)** | **Blocked** until CLT fixed or Xcode installed | Yes (`MPS` / `vDSP` / Accelerate) | Native `.metal` + shared Swift structs + 120Hz MetalKit | Must hand-port spectral datasheet math | **#6 How AaronFilm Runs on iOS; High POC Friction** |
| **7. C++ + Vulkan (`vkdt` style) / Halide** | Metal via MoltenVK / Metal | Heavy CMake + SDK setup | Manual GLSL / Halide schedules | Maximum raw throughput, steep debugging cost | `LibRaw` C++ API, manual color science | **#7 Overkill for Personal POC** |

---

## 4. Deep Dive on the Top Contenders

### Option 1 (Recommended): Python + Apple MLX + Custom JIT Metal Kernels

Apple's **MLX** (`mlx`) started as an Apple Silicon array/ML framework, but two architectural features make it arguably the best scientific image-simulation engine on macOS today:

1. **True Unified Memory Zero-Copy:** Unlike PyTorch MPS or discrete GPUs where moving a 45 MP `float32` image (`45M * 3 * 4B ≈ 540 MB`) across PCIe stalls interactive responsiveness, MLX arrays live in shared unified RAM accessible simultaneously by CPU and M2 Pro GPU cores without `memcpy` transfers.
2. **High-Level Array Ops + Low-Level `mx.fast.metal_kernel` in One Process:**
   - Stages 1, 2, 4, and 6 (spectral matrix projection, 500px-radius 2D FFT halation via `mx.fft.rfft2`/`irfft2`, vectorized 2D stencil PDE iterations for developer diffusion, and trilinear 3D spectral LUT interpolation) take **~40 lines of readable NumPy-style Python** and MLX fuses them via `mx.compile`.
   - Stage 3 & 5 (the inner Monte Carlo loop generating ~14.7 billion procedural silver halide crystals via `Philox`/`PCG` PRNG, Poisson 4-photon thresholds, and dye-cloud integration) cannot be expressed cleanly as tensor broadcasts without blowing up memory—so you drop an **~80-line inline Metal Shading Language (MSL) kernel** directly into Python via `mx.fast.metal_kernel(...)`. MLX compiles it via `Metal.framework` in ~30 ms on first run, caches the pipeline state, and dispatches threadgroups directly over your MLX arrays!

**Tradeoffs:**
- *Pros:* Zero Xcode requirement; instant `uv` setup; full access to `rawpy` (LibRaw supports virtually every camera RAW format on earth), `colour-science`, and `spektrafilm`'s digitized Kodak/Fuji CSV/JSON curves; peak native Metal performance.
- *Cons:* Custom MSL kernel strings are Apple-Silicon-specific (not portable to Windows/Linux CUDA without translating MSL $\rightarrow$ CUDA/WGSL—a non-issue for a personal Mac POC).

---

### Option 2 (Strong Alternative / Companion): Python + `wgpu-py` (WebGPU over Metal)

`wgpu-py` wraps Rust's `wgpu-native` into a zero-dependency Python wheel that translates **WGSL (WebGPU Shading Language)** compute and render shaders directly into Metal on macOS (and Vulkan/DX12 on Linux/Windows).

- **When `wgpu-py` beats MLX:**
  If your primary focus becomes an **ultra-fluid 60–120 fps interactive desktop darkroom GUI** (`rendercanvas` + `imgui_bundle` or `pygfx`), `wgpu-py` lets your compute shader write directly into a GPU texture that is presented to the macOS window swapchain *without ever touching CPU widget toolkits*.
- **When `wgpu-py` is more work than MLX:**
  WebGPU does not ship a standard 2D FFT library. For wide-radius halation, you either implement a multi-scale mipmap Gaussian/dual-Kawase pyramid in WGSL (fast and realistic—actually a weighted sum of 4–6 exponential/Gaussian octaves fits film halation very closely!) or compute the optical FFT stage in MLX/SciPy and upload the blurred exposure field to `wgpu` once per RAW load.
- **Hybrid Sweet Spot:** You can even use `mlx` for headless CLI/scientific R&D first, or use `wgpu-py` + `imgui-bundle` for the interactive viewer once the physical equations feel right.

---

### Option 3: Python + Taichi (`taichi-lang`)

Taichi deserves special mention because its programming model—writing `@ti.kernel` and `@ti.func` in pure Python syntax with automatic offloading to Metal/Vulkan/CUDA—was designed specifically for grid PDEs + Monte Carlo particle/procedural rendering.

- **Why it is #3 instead of #1 on your machine right now:**
  1. Your system runs `Python 3.14.2`, whereas Taichi's LLVM-coupled wheels have historically lagged newer CPython versions (requiring `uv init --python 3.12` to guarantee prebuilt `arm64` wheels).
  2. Taichi's Metal backend lacks native 2D FFT primitives and offers less direct control over Apple GPU `threadgroup` memory layout and `half`/`float` SIMD intrinsics than raw MSL via `mx.fast.metal_kernel`.
- **When to pick Taichi anyway:** If you strongly dislike writing C-like shader code (MSL or WGSL) and want 100% of your crystal physics, RNG, and PDE solvers written in pure Python syntax (pinning Python 3.12 via `uv`).

---

### Option 4: Rust + `wgpu` + `egui`

If you later decide you want a single standalone `.app` binary with an instant-launch darkroom UI (`egui` sliders, histogram, pan/zoom Grain Microscope) and rock-solid memory safety:
- **Tradeoff:** Installing Rust (`rustup`) takes 2 minutes, and `wgpu` + `egui` is a joy for interactive GPU image tools. The catch for a *quick POC* is **RAW decoding & spectral data**: Python's `rawpy` wraps mature C++ `LibRaw` (supporting compressed Canon `.CR3`, Sony `.ARW`, Fujifilm X-Trans `.RAF`, Apple ProRAW `.DNG`), whereas pure-Rust `rawler`/`rawloader` still has format gaps, and you lose instant import of `spektrafilm` / `colour-science` spectral curves.

---

## 5. Back-of-the-Envelope Performance & Memory Budget on Your M2 Pro

Assume a **24 MP full-frame RAW** ($6000 \times 4000$ pixels) with **16 GB Unified Memory**:

### Memory Footprint (Untiled vs. Tiled)
- Raw Bayer buffer (`uint16`): $6000 \times 4000 \times 2\text{ B} \approx \mathbf{48\text{ MB}}$
- Demosaiced linear float32 RGB (`float32` $\times 3$): $24\text{M} \times 12\text{ B} \approx \mathbf{288\text{ MB}}$
- Halation + MTF optical exposure field (`float32` $\times 3$): $\mathbf{288\text{ MB}}$
- Reaction-Diffusion PDE state (`dev` + 3 `inhibitor` + 3 `latent` grids at $1/2$ scale $3000 \times 2000$, `float32`): $6\text{M} \times 7 \times 4\text{ B} \approx \mathbf{168\text{ MB}}$
- Procedural Crystals Buffer: **$\mathbf{0\text{ MB}}$** (evaluated on-the-fly in registers/threadgroup SRAM!)
- Output CMY optical density & linear scan RGB (`float32` $\times 3$): $\mathbf{288\text{ MB}}$
- **Total Peak Working Set:** **~1.1–1.5 GB** out of 16 GB Unified Memory! (And for 50–61 MP RAWs, processing Stage 4/5 in $2048 \times 2048$ tiles keeps peak GPU memory strictly below **1.8 GB**).

### Estimated Compute Latency on M2 Pro GPU
1. **`rawpy` Demosaic (CPU 8 P-cores, once on file load, cached):** ~180–300 ms
2. **Spectral Projection + 2D FFT Halation & MTF (MLX GPU, 24 MP):** ~18–30 ms *(~3 ms on 2K preview)*
3. **2D Reaction-Diffusion Chemical Development (50 iterations on $3000\times 2000$ grid):** ~15–25 ms *(~4 ms on 2K preview)*
4. **Procedural 14.7B-Crystal & Dye-Cloud Metal Kernel:**
   - **2K Interactive Preview ($2048 \times 1365$, 4 sub-pixel samples):** **~12–20 ms (~50–60 fps!)**
   - **Grain Microscope $512 \times 512$ Loupe (16 sub-pixel samples, exact crystal geometry):** **~4–8 ms (>120 fps!)**
   - **Full 24 MP Export (16–32 Monte Carlo sub-pixel samples across 9 sub-layers):** **~0.6–1.8 seconds** (fast enough to feel effortless on desktop, or optionally visualized progressively like a darkroom tray!).
5. **3D Spectral Beer-Lambert + Virtual Scanner LUT:** ~5 ms

**Conclusion:** Your M2 Pro has roughly **8–12$\times$ the sustained thermal compute budget** and **5$\times$ the usable app memory** of an iPhone, turning multi-second mobile background jobs into sub-second full-RAW develops and real-time 60+ fps interactive physics previews.
