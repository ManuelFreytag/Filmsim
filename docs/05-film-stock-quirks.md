# Film Stock Quirks & What to Expect

`filmsim` anchors published film traits (spectral sensitivities, dye curves, H&D contrast, sharpness/MTF, and RMS grain) directly to Fujifilm datasheets and verifies them with `uv run filmsim benchmark --stock all`. Still, turning a digital camera RAW into simulated analog film involves real-world compromises and deliberate darkroom choices.

This guide explains the **practical quirks, tradeoffs, and CLI levers** behind the pipeline and each bundled stock—in plain English, using the same flags and concepts you see in `filmsim develop`.

---

## Quirks That Affect Every Film Stock

### 1. Digital RAWs clip bright lights much earlier than real film
Real bulbs, neon signs, and streetlamps are far brighter than the rest of a night scene. Real film absorbs that spike smoothly across its highlight shoulder, while a digital camera sensor hits a hard white ceiling just 3–4 stops above middle gray.
- **Fujifilm `DR200` / `DR400` auto-restoration:** By default, `filmsim develop` reads Fujifilm `.RAF` MakerNote tags and restores `+1` / `+2 EV` so metered midtones look normal while keeping the extra highlight headroom. Pass `--no-fuji-dr` if you want the raw underexposed brightness instead.
- **Night halation on remjet-off film:** Because clipped digital bulbs lose most of their real optical energy, `eterna_500t` includes automatic radiometric specular recovery (detailed below), controllable via `--specular-halation`.

### 2. Reconstructing 36-band light from 3 RGB camera channels (`arctic2026` vs. `athanor`)
Real film responds to every wavelength from `380–730 nm`, while a camera only records Red, Green, and Blue. Stage 1 bridges that gap using a spectral reflectance LUT—`--upsampler arctic2026` (`arctic2026beta04`, default) or `--upsampler athanor` (`athanor2027`).
- For daylight, shade, skin tones, and natural materials, this tracks direct spectral measurement very closely.
- Under narrowband artificial lights (sodium vapor, spiky LEDs) or extreme color temperatures (`< 3200K` or `> 9000K`), metamer differences can creep in—most noticeably on `eterna_500t` (see below). If a tricky scene shifts unexpectedly, it is always worth comparing `--upsampler athanor`.

### 3. Developer chemistry is calibrated, not printed on datasheets
Manufacturer datasheets do **not** publish 2D developer diffusion distances, local exhaustion rates, or DIR/iodide cross-layer inhibition strengths. In `filmsim`, those Stage 3 parameters are kept within physically realistic bounds and tuned against real `samples/` photos while keeping neutral grays strictly neutral.
- You can steer this yourself with `--agitation rotary` (clean lab agitation, default), `intermittent` (hand-tank inversion), or `stand` (stronger Mackie-line "3D pop" edge micro-contrast without shifting middle gray), plus `--push -1..+2` for push/pull contrast and speed.

### 4. Virtual scanner (`--readout scanner`) vs. viewing table (`--readout lightbox`)
- `--readout scanner` *(default)* simulates a narrowband RGB LED film scanner (Frontier SP-3000 / Noritsu HS-1800 class). It cleanly separates overlapping CMY film dyes and, for C-41 negatives, inverts the orange colored-coupler mask with open, smooth shadows that refuse to hard-clip to zero.
- `--readout lightbox` simulates viewing the physical strip on a D55 daylight table—on E-6 slides that looks slightly gentler and less punchy than a narrowband scan; on C-41 negatives it literally shows you the raw uninverted orange negative!
- Optical RA-4 paper printing isn't modeled yet; everything targets a clean digital film scan (exportable as ICC-profiled JPEG or 16-bit TIFF via `--export tiff`, optionally in Display-P3 via `--color-space p3`).

### 5. Exact crystals vs. fast preview grain (`--grain-engine` & `--format`)
- `--grain-engine exact` *(default)* simulates individual silver-halide crystals and dye clouds (inspectable up close with `--microscope` or `--microscope-xy x,y`).
- `--grain-engine campbell` trades per-crystal simulation for a fast statistical grain model (~10× faster on fine-grain C-41 stocks like `pro_400h`), great for quick look tests alongside `--max-dim 2000`.
- Physical gate size (`--format apsc`, `35mm`, `645`) changes how large the crystals are relative to your photo—`645` gives visibly finer medium-format grain and crisper micro-detail, while `apsc` magnifies grain just like shooting half-frame/crop film.

---

## Stock-by-Stock Quirks

### `provia_100f` — Fujichrome Provia 100F (`RDP III`, E-6, `AF3-036E`)
**The clean, neutral benchmark stock.**
- **Scanner looks punchier than lightbox:** Narrowband RGB scanner LEDs (`--readout scanner`) separate Provia's dye tails more cleanly than broadband D55 light (`--readout lightbox`), lifting color richness noticeably while keeping neutrals dead-flat.
- **Virtually no halation:** Like real E-6 slide film, its anti-halation undercoat keeps bright lamps and speculars crisp without red bloom.
- **Real slide-film latitude:** More forgiving than Velvia, but harsh midday sun can still clip clouds or deepen shadows—small tweaks like `--ev -0.3` or `--ev +0.3` go a long way.

---

### `velvia_50` — Fujichrome Velvia 50 (`RVP 50`, E-6, `AF3-0221E2`)
**Dramatic contrast, jewel-like color, tight exposure window.**
- **Very narrow latitude:** Just like shooting real RVP 50, `±0.3 EV` makes a huge difference. It shines in soft directional light (golden hour, blue hour, overcast forest) with `--wb daylight` preserving warm sunset or cool twilight casts.
- **Not a portrait stock:** Its deep red peak and heavy cross-layer iodide inhibition make foliage and landscapes glow, but push human skin tones warm and ruddy.
- **Pronounced Mackie-line acutance:** Stronger local developer exhaustion gives Velvia 50 noticeable crispness along high-contrast edges (even on default `--agitation rotary`, and stronger still with `--agitation intermittent` or `stand`).

---

### `velvia_100` — Fujichrome Velvia 100 (`RVP 100`, E-6, `AF3-202E`)
**Bold Velvia punch, cleaner and a stop faster than Velvia 50.**
- **Cleaner palette & Provia-class grain:** Uses newer X/V/S dyes with much less unwanted secondary absorption than Velvia 50, cutting the warm yellow-green cast while keeping pure reds, crisp blues, and finer grain (`RMS 8` vs. Velvia 50's `9`).
- **Status A densitometry quirk (if you read `filmsim benchmark` reports):** Velvia 100's cyan X-coupler absorbs unusually far into deep red (`~661 nm`), past the standard Status A Red lab filter (`620 nm`). Because of that, a dead-neutral dark gray still shows a `~0.33–0.36 OD` Status A channel spread at high density even though the scanned image is completely neutral. That is real densitometer physics, not a neutral-balance bug.

---

### `pro_400h` — Fujicolor Pro 400H (`PRO 400H`, C-41, `AF3-176E`)
**Airy, pastel, forgiving portrait negative.**
- **Working 4th cyan-sensitive DIR layer:** Just like Fujifilm's real emulsion, `pro_400h` simulates a 4th layer peaking in cyan (`~520 nm`) that forms no visible dye of its own—instead, it releases DIR inhibitor into the red layer whenever cyan/green light hits it. That shifts foliage toward calm mint-emerald instead of muddy yellow-olive while keeping neutral grays untouched.
- **Luminous whites with open shadows:** Pro 400H's raw negative has very gentle contrast, so its virtual scanner uses slightly higher print contrast (`gamma_expansion: 2.40`) to keep whites bright and airy instead of dull gray, while preserving open shadows and zero highlight clipping.
- **Overexpose + pull back at scan:** Just like real wedding/portrait shooters rate Pro 400H at ISO 100–200, running `--ev +1.0 --scan-ev -1.0` (or `+2.0 / -2.0`) shifts midtones up the negative curve for its signature luminous, pastel high-key look.
- **Pushing C-41 adds negative density:** Unlike slide film where `--push +1` brightens the image directly, pushing a `0 EV` C-41 frame makes the negative denser (brighter when scanned). Pair naturally with `--ev -1.0 --push +1` (pushing underexposed film) or `--push +1 --scan-ev -1.0` (adding contrast at nominal exposure).
- **Fine tabular grain (`RMS 4`):** Noticeably finer than E-6 slide stocks; uses a 2-photon crystal threshold and tight tabular grain distribution to match `AF3-176E` while keeping full 26 MP `--grain-engine exact` renders around ~25–30 s.

---

### `eterna_500t` — Fujicolor ETERNA 500T (`8573`, Remjet-Off C-41 Cross-Process, `KB-501E`)
**Moody 35mm cinema negative with tungsten balance and CineStill-style halation.** Because real remjet-off 500T cross-processed in C-41 is itself an off-label creative process, this stock has the most quirks to keep in mind:

- **Modeled C-41 cross-processing:** Fujifilm's `KB-501E` datasheet only publishes standard motion-picture **ECN-2** curves, which are very flat. Cross-processing in C-41 chemistry adds roughly ~20% more contrast and introduces a gentle color split: **18% middle gray stays dead-neutral, highlights lean subtly warm-amber, and deep shadows lean cool slate-blue.**
- **Tungsten (`3200K`) balance & `--wb`:**
  - `--wb as-shot` *(default)* maps your camera's white balance to the emulsion's `3200K` reference, so warm tungsten interiors look balanced straight out of the scan and daytime photos stay natural without needing an 85B warming filter.
  - `--wb daylight` feeds true `5500K` daylight balance into the `3200K` emulsion—ideal for moody cool-blue night streets and glowing amber streetlamps (`uv run filmsim develop night.RAF --stock eterna_500t --wb daylight`). Avoid `--wb daylight` on flash portraits or daytime skin, where it will push skin strongly blue-cyan.
- **Automatic EXIF-scaled CineStill halation (`--specular-halation`):**
  - Because digital RAWs clip bright bulbs early (see Quirk #1), `eterna_500t` automatically recovers extra **red-only halation flux** above 85% of the camera's clipping ceiling, keeping green and blue edges razor-sharp so white cores snap cleanly into crimson.
  - To avoid turning blown daylight overcast skies neon-pink (even when scattered through tree branches), the boost scales automatically from your photo's capture-time **EXIF brightness** (aperture, shutter, ISO, and Fuji DR mode):
    - **Deep night (`EV_clip ≤ 7.9`):** Full `12.0×` CineStill crimson glow around streetlamps, neon, and stage spotlights.
    - **Dim tungsten interiors (`EV_clip ≈ 9–10.5`):** Moderate `~2–4×` warm glow around bare bulbs.
    - **Shaded forest with blown `DR100` overcast sky (`EV_clip ≈ 11`):** Automatically dials down to `~1.3×` so canopy silhouettes stay natural.
    - **Bright daylight (`EV_clip ≥ 11.5`):** `1.0×` (off—white walls and clouds stay clean).
  - The active multiplier is printed right in the CLI log (e.g. `spec_hal=12.0x`), and you can always override it manually:
    - `--specular-halation 1.0` — turns recovery off completely (pure unboosted RAW).
    - `--specular-halation 12.0` — forces full night-style crimson glow regardless of EXIF brightness.
  - *Note:* To a digital sensor, a clipped smartphone screen in a dark room looks just like a clipped LED—so it will also bloom red, just like on real CineStill 800T.
- **Slight violet lean on deep navy fabrics in daylight:** ETERNA 500T's published red sensitivity extends unusually deep into far-red (`650–670 nm`). Paired with `3200K` balance and `--upsampler arctic2026`'s far-red reflectance tail, pure navy blues in daylight can occasionally lean slightly indigo/violet (testing `--upsampler athanor` cuts that far-red bias roughly in half). We keep the real `KB-501E` sensitivity curve intact rather than falsifying it.
- **Velvety cinema sharpness:** Intentionally softer than `pro_400h` or `velvia_50` (`MTF50 ~40 cy/mm`), faithful to high-speed 35mm motion-picture negative.

---

### `superia_400` — Fujicolor Superia X-TRA 400 (`CH`, C-41, `AF3-151E`)
**Punchy Frontier-style everyday travel negative with 4th-layer emerald/cyan separation.**
- **Working 4th cyan-sensitive DIR layer:** Like `pro_400h`, `superia_400` models Fujifilm's 4th cyan-sensitive layer (`~520 nm` peak) from `AF3-151E`, paired with zero green-to-blue inhibition so foliage shifts decisively into cool emerald-pine and mint-cyan rather than muddy yellow-olive.
- **Snappier Frontier contrast & cool shadows:** Superia's firmer native Status M gamma (`~0.58` mid-scale vs. `pro_400h`'s `0.45`), higher `MTF50` (`~58–61 cy/mm`), and Frontier-style scanner toe deliver noticeably deeper blacks, punchier scarlet/terracotta reds, and crisp micro-acutance while keeping smooth C-41 highlight roll-off (`~8.7` stops latitude, essentially zero highlight clipping). A subtle symmetric `R < G < B` shadow-tier tilt (matching `AF3-151E`'s slope order) imparts Superia's classic **cool cyan-slate shadow lean** while keeping 18% middle gray and bright whites cleanly neutral.
- **Lighter reddish-amber orange mask:** Faithful to `AF3-151E` Section 9-4 & 17, its unexposed `D_min` (`~0.43` mean vs. `pro_400h`'s `0.60`) is noticeably lighter when viewed raw with `--readout lightbox`, and cleanly inverted in `--readout scanner`.
- **Rating at ISO 200 (`--ev +1.0 --scan-ev -1.0`):** Just like shooting real Superia 400 a stop overexposed for travel portraits or high-contrast streets, `--ev +1.0 --scan-ev -1.0` lifts deep shadows and softens Frontier contrast while keeping warm peach skin and crisp color separation. Use `--wb daylight` at golden hour to preserve natural warm evening light.
