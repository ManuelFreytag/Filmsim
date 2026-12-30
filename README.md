![Filmsim banner](./docs/banner.jpg)

A physics-based analog film simulator, local desktop Proof of Concept inspired by [AaronFilm](https://www.aanalog.co/products/#aaronfilm), [Spektrafilm](https://github.com/andreavolpato/spektrafilm), [Filmulator](https://github.com/CarVac/filmulator-gui), and Newson et al. (2017). Instead of tone curves and digital grain overlays, `filmsim` simulates **billions of procedural silver-halide ($\text{AgBrI}$) microcrystals** per 35mm frame across **E-6 slide** and **C-41 color negative** emulsions.

The goal of this is repo is to be a realistic simulation which recreates the physical process of analog photography. It should create a digital picture which is faithful to the characteristics, traits and feel of the original filmstock. However, ultimately a creative tool and it still takes many assumptions.

I do this for fun and will focus on Apple Silicon GPUs (**Apple MLX + inline JIT Metal kernels**) and Fuji simulations, because thats what I use.

> **Disclaimer:** This is an unofficial, open-source tool designed to approximate film looks; Film-stock is inspired by Fujifilm, this repo is not affiliated with Fujifilm Corporation

## How a Photo Moves Through the Virtual Darkroom

Each frame goes through the same physical journey as real analog film (E-6 reversal or C-41 negative, orchestrated in [`src/pipeline.py`](./src/pipeline.py), CLI entrypoint [`src/cli.py`](./src/cli.py)):

1. **Turning digital pixels back into real light** ([`raw_loader.py`](./src/utils/raw_loader.py), [`spectral.py`](./src/physics/spectral.py))  
   Your linear RAW image is mapped onto a real physical frame size (e.g., 36 × 24 mm for 35mm). Each RGB pixel is upsampled back into a smooth spectrum of wavelengths so `filmsim` can measure how much light actually hits the film's red-, green-, and blue-sensitive layers—capturing how film "sees" color differently from a digital sensor.

2. **Light scattering inside the emulsion** ([`optics.py`](./src/physics/optics.py))  
   Real film is a stack of cloudy gelatin layers on a plastic base. Light scatters softly as it travels through the layers (natural micro-softness / MTF), and bright highlights punch through to the back of the film and bounce back into the red layer, creating subtle **halation**.

3. **The chemical bath & edge micro-contrast** ([`chemistry.py`](./src/physics/chemistry.py))  
   In the developer tank (E-6 First Developer or C-41 Color Developer), bright areas locally exhaust the developer. Fresh developer from adjacent dark areas spills across high-contrast edges, creating natural **adjacency micro-contrast** ("3D pop") without digital sharpening halos. At the same time, released iodide ions and DIR inhibitors (including Fujifilm's 4th cyan-sensitive DIR layer on Pro 400H) cross into neighboring color layers (**inter-image effects**), producing clean, deep color separation.

4. **Billions of crystals turning into CMY dye clouds** ([`crystals.py`](./src/physics/crystals.py))  
   `filmsim` procedurally simulates billions of microscopic silver-halide crystals across the frame, each with its own size and sensitivity. On E-6 slide film, the *unexposed* crystals form overlapping **Cyan, Magenta, and Yellow dye clouds**; on C-41 color negative film, the *exposed* crystals form dye clouds in proportion to light while consuming the colored-coupler orange mask. Tone curve, sharpness, and organic format-dependent grain all come directly from this step—and you can zoom in with `--microscope` to inspect individual sub-micron dye clouds.

5. **Scanning or viewing the film** ([`readout/`](./src/physics/readout/), [`export.py`](./src/utils/export.py))  
   Finally, a narrowband RGB film scanner (`--readout scanner`, default — inverting C-41's colored-coupler orange mask with Frontier/Noritsu-style tone and `--scan-ev` printer-light control) or standardized **D55 daylight lightbox** (`--readout lightbox`) reads the stacked CMY dye clouds using the physical Beer-Lambert law, converting the finished image into an ICC-profiled JPEG (or optional 16-bit TIFF via `--export`).

## Included Film Stocks

Currently includes three datasheet-calibrated **E-6 Color Reversal (slide)** emulsions and three **C-41 Color Negative** emulsions for direct comparison against **Fujifilm X-S20** in-camera Film Simulations.

> **Practical Guide — [Film Stock Quirks & What to Expect](./docs/05-film-stock-quirks.md):** Plain-English breakdown of each stock's real-world behavior, modeling tradeoffs (RAW highlight clipping, `arctic2026` vs. `athanor`, EXIF-scaled night halation, C-41 cross-processing), and which CLI flags steer each look.

### `provia_100f` — Fujichrome Provia 100F (`RDP III`, ISO 100, RMS 8, $D_{\max} = 3.35$)
Best all-rounder for everyday photography, travel, street scenes, architecture, and portraits where accurate, believable color matters. Its balanced neutral-to-crisp palette keeps skin tones natural and highlights clean, while still delivering classic slide-film depth, ultra-fine grain, and rich blacks. It handles bright daylight, overcast skies, and mixed contrast more forgivingly than Velvia, giving you noticeably more breathing room in highlights and shadows. Reach for Provia when you want a refined, true-to-life look that elevates a scene without overpowering it.

### `velvia_50` — Fujichrome Velvia 50 (`RVP 50`, ISO 50, RMS 9, $D_{\max} = 3.62$)
Built for dramatic landscapes, nature, autumn foliage, sunrises, sunsets, and bold color studies—generally avoid it for portraits, as its strong red/magenta response can make skin tones overly warm. Expect jewel-like color separation with deep cobalt skies, lush emerald greens, glowing golden reds, crisp edge pop, and velvety, ink-deep shadows. It shines brightest in soft, directional light—golden hour, blue hour, or overcast forest light—where its steep contrast turns subtle scenes vivid without blowing out highlights. Because Velvia has tight slide-film exposure latitude, harsh midday sun can crush shadows or clip bright clouds, so fine-tuning `--ev` in ±0.3 stop increments makes a big difference.

### `velvia_100` — Fujichrome Velvia 100 (`RVP 100`, ISO 100, RMS 8, $D_{\max} = 3.63$)
Brings Velvia's bold saturation and punchy slide contrast with a full stop of extra speed (ISO 100) and Provia-class fine grain. Compared to Velvia 50, it leans slightly cooler and cleaner, delivering deep pure reds, crisp blue skies, lively foliage, and tight edge definition without Velvia 50's warmer yellow-green cast. It really shines for vibrant travel scenes, coastal cliffs, colorful urban architecture, and sunlit flowers or markets where you want striking color pop and enough speed to handhold comfortably in shifting light.

### `pro_400h` — Fujicolor Pro 400H (`PRO 400H`, C-41, ISO 400, RMS 4)
Your go-to for soft, airy, effortless color with ultra-fine grain, gentle contrast, open shadows, and forgiving highlights that refuse to clip harshly. It renders skin tones cleanly with a flattering neutral-peach warmth, shifts greens toward calm mint-emerald, and turns bright tones luminous and pastel. It truly shines for **outdoor portraits, weddings, and family/lifestyle moments**—especially in bright midday sun or backlit shade where slide film struggles—as well as **coastal scenes, pale pastel architecture, and overcast spring foliage**. For the signature luminous, high-key look, overexpose by `+1` to `+2 EV` and pull the brightness back with `--scan-ev -1` or `--scan-ev -2`.

### `eterna_500t` — Fujicolor ETERNA 500T (`8573`, C-41 Cross-Process, ISO 500, RMS 4)
A cinematic, movie-still look with fine grain, velvety muted saturation, flattering warm-peachy skin tones, and subtle cool-teal shadows paired with warm-amber highlights. Because it models motion-picture film shot without its anti-halation backing, bare lightbulbs, neon signs, car taillights, and bright window reflections bloom with a signature red-orange glow. It really shines on **neon-lit night streets, rain-slicked cityscapes, diners, and late-night transit**—use `--wb daylight` for moody cool-blue ambience and glowing warm streetlamps—as well as **intimate cafés, warm tungsten interiors, and overcast blue-hour portraits**, where `--wb as-shot` (optionally `--ev +1.0 --scan-ev -1.0`) gives you balanced, filmic tones straight out of the scan.

### `superia_400` — Fujicolor Superia X-TRA 400 (`CH`, C-41, ISO 400, RMS 4)
Your everyday creative travel negative—tuned in the snappy **Fujifilm Frontier** lab-scan tradition with noticeably firmer contrast, deeper blacks, crisper sharpness, and richer color separation than airy `pro_400h` while keeping forgiving C-41 highlight latitude for harsh midday sun. Anchored to Fujifilm's 4th cyan-sensitive color layer, it renders punchy scarlet-orange reds, cool emerald-pine foliage, subtle cool cyan-slate shadows, clean neutral whites, and glowing warm peach skin tones with tactile 35mm ISO 400 grain. It shines on **sunlit streets, colorful markets, architecture, coastal towns, and candid travel portraits**; try `--ev +1.0 --scan-ev -1.0` (rating it at ISO 200) for more open shadows and silky midday highlights, or `--wb daylight` at golden hour to keep warm evening light intact.

## Install & Upgrade

Requires an Apple Silicon Mac and [`uv`](https://docs.astral.sh/uv/) (Python 3.13+ is managed automatically by `uv`).

### Standalone CLI (`uv tool install`)

Install `filmsim` globally from a release wheel (downloaded from [GitHub Releases](https://github.com/ManuelFreytag/Filmsim/releases)) or directly from a release tag:

```bash
# From a downloaded release wheel
uv tool install filmsim-<version>-py3-none-any.whl

# Or directly from a Git release tag
uv tool install "git+https://github.com/ManuelFreytag/Filmsim.git@v<version>"

# Verify the installed version
filmsim --version
```

To upgrade to a newer release, reinstall with `--force` pointing at the new wheel or tag:

```bash
uv tool install --force "git+https://github.com/ManuelFreytag/Filmsim.git@v<new-version>"
```

> **Note:** Standalone wheel/tag installs work from the next release after `v0.1.0a2` onward (or from `main`). Earlier tags (`v0.1.0a1`, `v0.1.0a2`) require running from a source checkout.

### From a Source Checkout

```bash
git clone https://github.com/ManuelFreytag/Filmsim.git
cd Filmsim
uv sync
uv run filmsim --version
```

To switch to a specific release locally:

```bash
git fetch --tags
git checkout v<version>
uv sync
```

## Quick Start

Drop your Fujifilm X-S20 `.RAF` (or `.DNG`/RAW) files into [`samples/`](./samples/) or run the built-in 14-stop HDR synthetic test target:

```bash
# List available physical stock datasheets
uv run filmsim stocks

# Generate & develop the 14-stop synthetic sensitometric target + Grain Microscope crops
uv run filmsim test-target --stock all

# Run quantitative datasheet benchmarks (add --with-target to also render the visual target)
uv run filmsim benchmark --stock all --with-target

# Develop a single RAW file (writes ICC-profiled JPEG into output/; pass --export tiff or --export both for 16-bit TIFF)
uv run filmsim develop samples/DSCF0001.RAF --stock provia_100f

# Batch-develop every RAW in samples/ across all stocks
uv run filmsim develop samples/ --stock all
```

## Practical CLI Recipes & Settings

Because `filmsim` simulates real physical parameters, a few flags let you steer the darkroom just like shooting real film:

```bash
# General use: Create JPG files for all RAW files in samples and all available stocks
uv run filmsim develop samples --stock all

# 1. Fast test strip: compare all bundled stocks quickly as ~2000px JPEGs before full-res export
uv run filmsim develop samples/DSCF0001.RAF --stock all --max-dim 2000

# 2. Authentic golden hour, blue hour, or night-street mood (locks film to fixed 5500K daylight balance)
uv run filmsim develop samples/sunset.RAF --stock velvia_50 --wb daylight

# 3. Medium-format vs. small-format grain & texture (645 = finer grain, apsc = coarser grain)
uv run filmsim develop samples/landscape.RAF --stock velvia_50 --format 645
uv run filmsim develop samples/street.RAF --stock provia_100f --format apsc

# 4. Protect bright slide highlights or lift moody shadows in small exposure steps
uv run filmsim develop samples/bright_sky.RAF --stock velvia_50 --ev -0.3
uv run filmsim develop samples/overcast.RAF --stock provia_100f --ev +0.3

# 5. Auto-meter tricky or dark RAWs to middle gray
uv run filmsim develop samples/underexposed.RAF --stock provia_100f --auto-exposure

# 6. Push/pull processing & stand agitation for punchier contrast and Mackie-line edge pop
uv run filmsim develop samples/dusk.RAF --stock provia_100f --push +1 --agitation intermittent
uv run filmsim develop samples/architecture.RAF --stock provia_100f --agitation stand
uv run filmsim develop samples/dusk.RAF --stock pro_400h --ev -1.0 --push +1 --agitation intermittent

# 7. Archival wide-gamut Display-P3 16-bit print master (higher crystal sampling, TIFF only)
uv run filmsim develop samples/hero.RAF --stock velvia_50 --format 645 --color-space p3 --samples 24 --export tiff

# 8. Inspect individual CMY dye clouds at a specific spot in your photo (normalized x,y in 0..1; implies --microscope)
uv run filmsim develop samples/DSCF0001.RAF --stock provia_100f --microscope-xy 0.5,0.4

# 9. Overexpose Pro 400H C-41 negative by +2 EV and pull back at scan time for airy highlights
uv run filmsim develop samples/portrait.RAF --stock pro_400h --ev +2.0 --scan-ev -2.0

# 10. Fast O(1) Campbell grain engine for rapid previews (~2.5s on 26 MP vs. ~25s exact)
uv run filmsim develop samples/DSCF0001.RAF --stock pro_400h --grain-engine campbell

# 11. Cinematic remjet-off ETERNA 500T (balanced with --wb as-shot, raw 3200K tungsten with --wb daylight, or disable auto night halation boost)
uv run filmsim develop samples/night_street.RAF --stock eterna_500t --wb daylight
uv run filmsim develop samples/portrait.RAF --stock eterna_500t --wb as-shot --ev +1.0 --scan-ev -1.0
uv run filmsim develop samples/night_street.RAF --stock eterna_500t --specular-halation 1.0

# 12. Everyday creative travel Superia X-TRA 400 (or rated at ISO 200 with +1 EV / -1 scan-ev)
uv run filmsim develop samples/street.RAF --stock superia_400
uv run filmsim develop samples/portrait.RAF --stock superia_400 --ev +1.0 --scan-ev -1.0
```

### `filmsim develop` Options

| Flag | Default | What it does for your photo |
| :--- | :--- | :--- |
| `--stock` | `provia_100f` | Stock to develop (`provia_100f`, `velvia_50`, `velvia_100`, `pro_400h`, `eterna_500t`, `superia_400`, comma-separated list, or `all`). |
| `--format` | `35mm` | Physical film gate size (`apsc`, `35mm`, `645`). Larger formats shrink crystal/grain size relative to the frame and increase perceived micro-detail. |
| `--ev` | `0.0` | Exposure compensation in stops (e.g., `-0.3`, `+0.5`, `+2.0`). Essential on slide film to protect highlights or on C-41 to overexpose for open shadows. |
| `--scan-ev` | `0.0` | C-41 virtual scanner printer-light density offset in stops (`-4.0` to `+4.0`). Pair `--ev +2.0 --scan-ev -2.0` to shift the negative up its H&D curve while restoring midtone brightness. Also supported on `filmsim benchmark` and `filmsim test-target`. |
| `--push` | `0.0` | Developer push/pull in stops (`-1.0` to `+2.0`). Pushing (`+1`, `+2`) extends development to lift effective speed and steepen contrast; pulling (`-1`) softens contrast. On C-41 negatives, pushing a `0 EV` frame increases negative density, so pair naturally with `--ev -1 --push +1` (pushing underexposed film) or `--push +1 --scan-ev -1` (adding contrast at nominal exposure). Also supported on `filmsim benchmark`. |
| `--agitation` | `rotary` | Developer agitation regime (E-6 & C-41): `rotary` (continuous lab agitation, subtle acutance), `intermittent` (hand-tank inversion), or `stand` (minimal replenishment for pronounced Mackie-line border micro-contrast with unchanged mid-gray). Also supported on `filmsim benchmark`. |
| `--readout` | `scanner` | Stage 5 film readout model: `scanner` (narrowband RGB film scanner for deep blacks and clean whites) or `lightbox` (physical D55 viewing table). Also supported on `filmsim test-target` and `filmsim benchmark`. |
| `--upsampler` | `arctic2026` | Stage 1 spectral upsampling LUT: `arctic2026` (`arctic2026beta04`), `athanor` (`athanor2027`), or a local `.toml` descriptor path. Built-in CC BY-SA 4.0 LUTs are fetched from [`filmsim-spectral-luts`](https://github.com/ManuelFreytag/filmsim-spectral-luts), cached locally (`FILMSIM_CACHE_DIR`), and SHA-256 verified on first use. |
| `--wb` | `as-shot` | White balance mode: `as-shot` (uses camera WB), `daylight` (fixed 5500K emulsion balance that preserves natural warm sunset/tungsten or cool shade casts), or `auto` (grey-world). |
| `--auto-exposure` | off | Auto-meters the frame's geometric mean to middle gray—handy when batch-developing unevenly exposed RAWs. |
| `--no-fuji-dr` | off | By default, Fujifilm `DR200`/`DR400` `.RAF` underexposure is automatically restored (+1/+2 EV); pass this flag to keep raw sensor brightness as-is. |
| `--specular-halation` | stock/EXIF | Override red-only specular halation recovery above 85% of camera RAW clip ceiling (`>= 1.0`). Defaults to automatic EXIF brightness scaling up to the stock cap (`8.0x` at night on `eterna_500t`, `1.0x` on AHU stocks); pass `1.0` to disable. |
| `--color-space` | `srgb` | Output display gamut with embedded ICC profile: `srgb` (smooth hue-preserving gamut compression) or `p3` (wide-gamut Display-P3 16-bit TIFF/JPEG). |
| `--max-dim` | full res | Caps the long edge in pixels (e.g., `2000`) for quick preview renders before committing to a full-resolution run. |
| `--samples` | `12` | Sub-pixel Monte Carlo rays per pixel in the `exact` Metal crystal kernel. Use `4`–`6` for fast drafts or `24`+ for ultra-clean print masters. Ignored when `--grain-engine campbell` is active. |
| `--grain-engine` | `exact` | Stage 4 grain synthesis engine: `exact` (per-crystal AgBrI simulation) or `campbell` ($O(1)$ per-pixel shot noise from exact Campbell tables; ideal for dense fine-grain stocks like `pro_400h` and fast previews). See [docs/04-grain-engines.md](./docs/04-grain-engines.md). |
| `--microscope` / `--microscope-xy` | off / `0.5,0.5` | Also saves a 0.14 µm/px Grain Microscope PNG centered at normalized `x,y` coordinates in `0..1`. Passing `--microscope-xy` automatically enables `--microscope`. |
| `--export` | `jpg` | Developed output format: `jpg` (quality-96 4:4:4 JPEG with ICC profile), `tiff` (16-bit deflate TIFF with ICC profile), or `both`. Also supported on `filmsim test-target`. |
| `--out` | `output` | Output directory for developed files. |

## FAQ

<details>
<summary><strong>Why physics instead of a Lightroom preset?</strong></summary>

Lightroom presets and in-camera film simulations are a look **painted on top** of a digital photo: a tone curve for contrast, HSL/LUT adjustments for color, and a uniform noise layer for grain. Each trait is faked independently, which often breaks down when you push exposure, shoot into bright highlights, or zoom in.

On real film, none of those qualities are separate—they are **side effects of the same physical material**:
- Grain isn't sprinkled on top of the image; the image *is* made of microscopic dye clouds.
- Highlights don't roll off because of a curve; they roll off because all the silver crystals in that spot have been used up.
- Velvia's punchy colors aren't a saturation slider; they happen because developer byproducts released in one color layer drift into neighboring layers and suppress them.

`filmsim` treats your linear RAW file as light hitting a virtual strip of real film calibrated to Fujifilm datasheets and develops it in a virtual chemical tank—so grain size, highlight roll-off, color separation, and micro-contrast **emerge** naturally across exposures and film formats (35mm, medium format, etc.).

</details>

<details>
<summary><strong>What is AaronFilm, and how does it relate to <code>filmsim</code>?</strong></summary>

[AaronFilm](https://www.aanalog.co/products/#aaronfilm) (by Aanalog) is a physics-based iOS camera and darkroom app that simulates ~14.7 billion silver-halide crystals on iPhone RAW/ProRAW files, featuring tungsten-inspired stocks (like *Liminal 640T*) and a built-in **Grain Microscope**.

`filmsim` is directly inspired by AaronFilm's crystal-level simulation and Grain Microscope, bringing that approach to desktop Apple Silicon Macs with full 36-band spectral physics, 9 emulsion sub-layers, 2D chemical diffusion, and datasheet-calibrated Fujifilm E-6 slide and C-41 color negative stocks.

</details>

<details>
<summary><strong>What is Spektrafilm, and how does it relate to <code>filmsim</code>?</strong></summary>

[Spektrafilm](https://github.com/andreavolpato/spektrafilm) (created by Andrea Volpato, formerly `agx-emulsion`) is an open-source, physically based spectral film simulator with integrations for DaVinci Resolve (OFX), Darktable, and the web app Negs. It models manufacturer spectral sensitivity curves, dye couplers, halation, and negative-to-print darkroom pipelines from scratch.

While Spektrafilm focuses on spectral color-negative and darkroom print workflows with statistical grain, `filmsim` pairs spectral datasheet modeling with procedural per-crystal Monte Carlo dye-cloud rendering and 2D reaction-diffusion chemistry across both E-6 slide and C-41 color negative emulsions.

</details>

<details>
<summary><strong>What is Filmulator, and how does it relate to <code>filmsim</code>?</strong></summary>

[Filmulator](https://github.com/CarVac/filmulator-gui) is a free, open-source RAW photo editor that simulates the chemical development of film—specifically how developer diffuses through the emulsion and becomes locally exhausted (similar to stand development)—producing natural highlight compression and crisp local edge contrast without manual masking.

`filmsim` draws directly on Filmulator's 2D reaction-diffusion chemistry for its First Developer adjacency effects (Mackie lines / "3D pop") and combines it with spectral color modeling, optical halation, and crystal-level CMY dye-cloud simulation.

</details>

## Documentation & Multi-Agent Roadmap

- **[docs/README.md](./docs/README.md)** — Executive summary & engine recommendation
- **[docs/01-film-physics-and-prior-art.md](./docs/01-film-physics-and-prior-art.md)** — Photochemical pipeline, cellular Poisson crystal math & prior art
- **[docs/02-physics-and-compute-engines.md](./docs/02-physics-and-compute-engines.md)** — Compute/physics engine benchmark for Apple M2 Pro (16 GB UMA)
- **[docs/03-poc-architecture-and-tradeoffs.md](./docs/03-poc-architecture-and-tradeoffs.md)** — POC architecture & core engineering tradeoffs
- **[docs/04-grain-engines.md](./docs/04-grain-engines.md)** — Explicit `--grain-engine` modes (`exact` vs. `campbell`), math & tradeoffs
- **[docs/05-film-stock-quirks.md](./docs/05-film-stock-quirks.md)** — Plain-English guide to pipeline tradeoffs, per-stock quirks, and CLI levers across all bundled stocks
