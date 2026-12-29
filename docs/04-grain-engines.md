# Stage 4 Grain Engines: `exact` vs. `campbell`

`filmsim` simulates Stage 4 (silver-halide latent image + CMY dye-cloud synthesis) with two
explicit, selectable Metal GPU engines controlled via `--grain-engine` on `filmsim develop`
(and `DevelopConfig.grain_engine` in Python):

- **`exact`** (default) — procedural per-crystal AgBrI simulation (`crystals_splat.metal` /
  `crystals_gather.metal`).
- **`campbell`** — $O(1)$ per-pixel shot-noise synthesis using exact precomputed Campbell
  mean-density and variance-area lookup tables (`crystals_campbell.metal`).

There is **no hidden auto-switching** between the two engines. The only intentional override is
`--microscope`, which always renders its `0.14 µm/px` patch with `exact` because a microscope
loupe exists to show individual dye clouds. Likewise, `filmsim benchmark` always runs `exact` so
datasheet checks (ISO 10508 RMS granularity, MTF, H&D curves) validate the physical crystal model
directly.

---

## Why do we need both?

On a 26 MP full-frame (`35mm`, `36 × 24 mm`) render, one pixel is **`5.76 × 5.76 µm`**.
Fine-grain emulsions pack vastly more crystals per square micron than classic slide films:

| Stock | Datasheet RMS | Crystal density | Crystals / 35mm frame | Crystals / pixel | `exact` Stage 4 (26 MP) | `campbell` Stage 4 (26 MP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `provia_100f` | 8 | `22.6 / µm²` | ~19.5B | ~750 | ~11.1 s | ~0.18 s |
| `pro_400h` | 4 | `62.9 / µm²` | ~54.3B | ~2,090 | ~12–26 s (scene-dependent) | ~0.18 s |

Because `exact` literally evaluates every virtual crystal in every pixel, its runtime scales
linearly with crystal density ($O(\rho_c)$) and active developed crystal fraction (on bright or
overexposed C-41 daylight frames, most of `pro_400h`'s ~54.3B crystals develop, whereas low-key
scenes cull unexposed crystals early). For future ultra-fine-grain stocks or live UI sliders,
that linear scaling stops being practical.

`campbell` breaks the linear scaling completely: whether a film YAML specifies `20`, `150`, or
`100,000` crystals/µm², Stage 4 performs **one** table lookup and **one** random draw per pixel
per color channel ($O(1)$), keeping realistic grain counts in the stock YAML intact.

---

## How each engine works

### `exact` — Individual AgBrI Crystals & Dye Clouds
- Generates stationary crystals on the fly in GPU registers via a deterministic cellular Poisson
  point process (`pcg4d`).
- Evaluates the T-photon latent-image threshold per speed tier (Slow / Medium / Fast) and
  log-normal crystal radius.
- Accumulates overlapping Gaussian CMY dye clouds across sub-pixel Monte Carlo rays (`--samples`)
  using exact radially truncated Beer-Lambert integration (`Ein_cut`).

### `campbell` — $O(1)$ Macro-Pitch Shot-Noise Field
When thousands of tiny crystals fall inside a single pixel, their summed optical density follows
**Campbell's theorem** for filtered Poisson shot noise:

1. **Calibration (once per stock load, ~1 ms):** Precomputes 256-bin lookup tables across
   `log10(E_eff) ∈ [-6, +4]` per RGB channel:
   - Exact transmittance-averaged mean density $\mu_D(E)$ (same integral as the H&D curve).
   - Exact variance-area constant $V_2(E) = \rho_c \sum_t w_t\,\mathbb{E}[p_t(z, E)\,m_t(z)^2]$
     in $\text{OD}^2 \cdot \mu\text{m}^2$, where $m_t(z)$ is one crystal's effective `Ein_cut`
     density mass.
2. **GPU dispatch (per pixel):** Divides by pixel area ($\sigma_D^2 = V_2(E) / p_x^2$) and draws
   one deterministic, positivity-preserving log-normal sample matching the exact mean $\mu_D$ and
   variance $\sigma_D^2$.

---

## Side-by-Side Comparison

| Property | `exact` (default) | `campbell` |
| :--- | :--- | :--- |
| **Scaling with crystal count** | Linear $O(\rho_c)$ | Constant $O(1)$ |
| **26 MP Stage 4 (`pro_400h`)** | ~12–26 s (scene-dependent) | **~0.18 s** (`~2.4 s` total develop) |
| **Mean H&D density** | Reference | Matches within `< 0.005 OD` (`pro_400h`) |
| **Macro-aperture RMS (`~23–48 µm`)** | Reference | Matches within ~4% (`0.91–1.01×` on `pro_400h`) |
| **Cross-pixel grain overlap** | Real (dye clouds cross pixel edges) | Unit-sum `3×3` dye-cloud overlap stencil |
| **100%-zoom single-pixel feel** | Real overlapping dye clouds | Closely matched via `3×3` overlap stencil |
| **`--samples` effect** | Controls sub-pixel ray count | Ignored (uses exact analytical pixel area) |
| **Microscope (`--microscope`)** | Supported (individual clouds) | Always overridden to `exact` |
| **Benchmarks (`filmsim benchmark`)** | Always used | Not used |

---

## When to use `campbell` — and when NOT to

### Good fit for `campbell`
- **Dense, fine-grain C-41 stocks at full-frame resolution** (especially `pro_400h` on `apsc`,
  `35mm`, or `645`), where crystals are 12–25× smaller than a pixel (`sigma_dye ≪ pixel_pitch_um`)
  and thousands of crystals sit inside every pixel.
  ```bash
  uv run filmsim develop samples/ --stock pro_400h --grain-engine campbell
  ```
- **Fast batch renders and interactive UI previews** where waiting 10–60 s per frame hurts
  iteration speed.
- **High-resolution clean grain** where you want exact Selwyn format scaling across `apsc`,
  `35mm`, and `645` with zero sub-pixel aliasing.

### Avoid `campbell` (keep `exact`)
- **Sub-micron crops or heavily upscaled/zoomed renders** where `pixel_pitch_um` approaches the
  dye-cloud size (`sigma_dye`), because real dye clouds span multiple neighboring pixels.
- **Very high-density E-6 slide shadows** (e.g., `velvia_100` at `645` pitch near $D_{\max} \approx 3.46$):
  `crystals_campbell.metal` applies `mu_arith` Beer-Lambert transmittance-mean matching to cancel
  the Jensen offset, but `exact` remains the gold standard for zero-compromise E-6 shadow density
  accuracy (and Provia/Velvia are already ~11–15 s on 26 MP with `exact`).
- **Extreme deep-shadow statistics** where fewer than a handful of crystals develop per pixel:
  log-normal is a smooth approximation of discrete Poisson jumps (visually invisible at
  `~0.0005 OD`, but not physically discrete).
- **Datasheet verification & visual crystal inspection:** always use `exact` (enforced
  automatically in `filmsim benchmark` and `--microscope`).

---

## CLI Usage

```bash
# Default: exact individual AgBrI crystals
uv run filmsim develop samples/DSCF3847.RAF --stock provia_100f

# Fast O(1) Campbell grain for dense fine-grain Pro 400H (~2.5s total on 26 MP)
uv run filmsim develop samples/DSCF3847.RAF --stock pro_400h --grain-engine campbell

# Fast main frame with Campbell + exact 0.14 µm/px Grain Microscope crop
uv run filmsim develop samples/DSCF3847.RAF --stock pro_400h --grain-engine campbell --microscope-xy 0.5,0.4
```
