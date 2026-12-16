# AGENTS.md — `filmsim` Engineering & Physics Guidelines

## Measurement-First Verification Mindset (Mandatory)
Every change to spectral modeling, optics, chemistry, crystal/dye-cloud kernels, color management, or stock parameters must follow a **measure → change → verify** loop:

1. **Measure before changing:** Capture a quantitative baseline before modifying physics or stock parameters. Never tune parameters solely by eyeballing one sample photo.
2. **Anchor to physical datasheets & objective metrics:** Evaluate changes against Fujifilm's published specifications (`AF3-036E` for Provia 100F, `AF3-0221E2` for Velvia 50) and objective invariants:
   - **Sensitometry (H&D curves):** Per-channel R/G/B density vs. $\log_{10} H$, $D_{\min}$, $D_{\max}$, mid-scale gamma ($\gamma$), and exposure latitude.
   - **Granularity:** ISO 10508 diffuse RMS granularity ($48\,\mu\text{m}$ circular aperture at net $D = 1.00$; targets: Provia $\approx 8$, Velvia $\approx 9$) and Selwyn format scaling across `apsc` / `35mm` / `645`.
   - **Acutance & Optics:** Slanted-edge MTF (verifying First-Developer Mackie-line chemical adjacency boost around `5–15 cy/mm` and high-frequency roll-off) plus energy-conserving scatter.
   - **Colorimetry:** Neutral-axis achromaticity (`R == G == B`), ColorChecker / spectral metamerism behavior, and absence of hard-clipping hue twists.
3. **Fix root physics, not symptoms:** Do not patch discrepancies with ad-hoc digital tone curves, saturation multipliers, or empirical fudge factors that contradict the physical model. Prefer fixing measured inputs (digitized spectral tables, wide-gamut color paths) or physical mechanisms (Poisson crystal statistics, per-channel sub-layer kinetics, reaction-diffusion PDEs).
4. **Lock wins with tests:** Every validated physical fix or invariant must be backed by a deterministic regression test in `tests/`.

