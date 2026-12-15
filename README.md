# filmsim — Physics-Based Silver-Halide & Fujichrome E-6 Simulator (MLX / Metal)

Local desktop Proof of Concept inspired by [AaronFilm](https://www.aanalog.co/products/#aaronfilm), `spektrafilm`, `Filmulator`, and Newson et al. (2017). Instead of tone curves and digital grain overlays, `filmsim` simulates **14–15 billion procedural silver-halide ($\text{AgBrI}$) microcrystals** per 35mm frame on Apple Silicon GPUs via **Apple MLX + inline JIT Metal kernels (`mx.fast.metal_kernel`)**.

Currently includes datasheet-calibrated **E-6 Color Reversal** emulsions for direct comparison against **Fujifilm X-S20** in-camera Film Simulations:
- **`provia_100f`** — Fujichrome Provia 100F Professional (`RDP III`, AF3-036E, ISO 100, RMS 8, $D_{\max} = 3.55$)
- **`velvia_50`** — Fujichrome Velvia 50 Professional (`RVP 50`, AF3-0221E2, ISO 50, RMS 9, $D_{\max} = 3.80$, steep contrast & strong First-Developer iodide inter-image saturation)

## Quick Start

Drop your Fujifilm X-S20 `.RAF` files into [`samples/`](./samples/) (or run the built-in 14-stop HDR synthetic test target):

```bash
# List available physical stock datasheets
uv run filmsim stocks

# Generate & develop the 14-stop synthetic sensitometric target + 0.12 µm/px Grain Microscope crops
uv run filmsim test-target --stock all

# Develop an X-S20 .RAF file (writes 16-bit TIFF + comparison sRGB JPEG + optional microscope crop)
uv run filmsim develop samples/DSCF0001.RAF --stock provia_100f --microscope
uv run filmsim develop samples/DSCF0001.RAF --stock velvia_50 --ev +0.3

# Batch-develop every RAW in samples/ across all stocks into output/
uv run filmsim develop samples/ --stock all
```

## Documentation & Multi-Agent Roadmap

- **[docs/README.md](./docs/README.md)** — Executive summary & engine recommendation
- **[docs/01-film-physics-and-prior-art.md](./docs/01-film-physics-and-prior-art.md)** — Photochemical pipeline, cellular Poisson crystal math & prior art
- **[docs/02-physics-and-compute-engines.md](./docs/02-physics-and-compute-engines.md)** — Compute/physics engine benchmark for Apple M2 Pro (16 GB UMA)
- **[docs/03-poc-architecture-and-tradeoffs.md](./docs/03-poc-architecture-and-tradeoffs.md)** — POC architecture & core engineering tradeoffs
- **[docs/04-implementation-checklist.md](./docs/04-implementation-checklist.md)** — **Subagent handoff & parallel implementation checklist**
