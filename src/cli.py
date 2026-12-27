"""Command-line entrypoint for developing RAW photos and running sensitometry benchmarks."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

from src import __version__
from src.benchmark import (
    SyntheticTargetStockResult,
    benchmark_stocks,
    run_synthetic_target_benchmark,
    write_benchmark_artifacts,
)
from src.physics.chemistry import (
    MAX_PUSH_STOPS,
    MIN_PUSH_STOPS,
    VALID_AGITATION_MODES,
    validate_push_stops,
)
from src.physics.lightbox import (
    DEFAULT_READOUT_MODE,
    VALID_OUTPUT_COLOR_SPACES,
    VALID_READOUT_MODES,
)
from src.physics.spectral_luts import DEFAULT_SPECTRAL_UPSAMPLER
from src.pipeline import DevelopConfig, E6Pipeline
from src.utils.export import save_developed_outputs
from src.utils.raw_loader import VALID_WB_MODES, is_supported_input, load_linear_scene
from src.utils.stocks import FILM_FORMATS_MM, list_stock_names, load_stock


def _resolve_stock_selection(stock_arg: str) -> list[str]:
    """Expand 'all' or comma-separated stock keys into validated stock names."""
    available = list_stock_names()
    if stock_arg.lower() == "all":
        return available
    requested = [item.strip() for item in stock_arg.split(",") if item.strip()]
    for name in requested:
        if name not in available and not Path(name).is_file():
            raise ValueError(f"Unknown stock '{name}'. Available: {', '.join(available)}")
    return requested


def _collect_input_files(target: Path) -> list[Path]:
    """Gather single file or all supported RAW/image files inside a directory."""
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(p for p in target.iterdir() if p.is_file() and is_supported_input(p))
    raise FileNotFoundError(f"Input path does not exist: {target}")


def _parse_positive_int(value: str) -> int:
    """Parse a strictly positive integer CLI argument (`>= 1`)."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected a positive integer, got '{value}'") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"Value must be >= 1, got {parsed}")
    return parsed


def _parse_push_stops(value: str) -> float:
    """Parse and validate `--push` stops within the supported E-6 range [-1.0, +2.0]."""
    try:
        return validate_push_stops(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parse_xy(value: str) -> tuple[float, float]:
    """Parse normalized 'x,y' coordinates in [0, 1] for the Grain Microscope center."""
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Expected normalized 'x,y' coordinates such as '0.5,0.5'")
    x, y = float(parts[0]), float(parts[1])
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise argparse.ArgumentTypeError("Microscope coordinates must lie in [0.0, 1.0]")
    return x, y


def _print_synthetic_target_results(
    target_path: Path,
    width: int,
    height: int,
    results: list[SyntheticTargetStockResult],
) -> None:
    """Print generated target dimensions, zone densities, and written visual artifacts."""
    print(f"Generated linear HDR test target -> {target_path} ({width}x{height})")
    for item in results:
        for zone in item.zones:
            zx, zy = zone.xy
            c_od, m_od, y_od = zone.cmy_density
            print(
                f"  [{item.stock_key}] Zone ({zx:.2f},{zy:.2f}) mean CMY optical density: "
                f"C={c_od:.2f}, M={m_od:.2f}, Y={y_od:.2f}"
            )
        crystals_b = item.estimated_crystals_frame / 1e9
        print(
            f"  Completed [{item.stock_name}] in {item.elapsed_seconds:.2f}s "
            f"(~{crystals_b:.2f}B virtual crystals)"
        )
        for p in item.written_paths:
            print(f"  -> {p}")


def _cmd_stocks() -> int:
    """Print available Fujifilm physical datasheet configurations."""
    print("Available physics-based film stocks:")
    for key in list_stock_names():
        stock = load_stock(key)
        print(
            f"  - {stock.key:<14} | {stock.name} [{stock.code}] "
            f"(Process {stock.process}, ISO {stock.iso}, RMS {stock.rms_granularity}, "
            f"Dmax {stock.d_max_target:.2f})"
        )
    return 0


def _cmd_develop(args: argparse.Namespace) -> int:
    """Develop one or more RAW/image files across selected stocks."""
    input_path = Path(args.input)
    files = _collect_input_files(input_path)
    if not files:
        print(
            f"No RAW (.RAF/.DNG/etc.) or image files found in '{input_path}'.\n"
            f"Drop your X-S20 .RAF files into '{input_path}' or run `uv run filmsim test-target`.",
            file=sys.stderr,
        )
        return 1

    stock_keys = _resolve_stock_selection(args.stock)
    out_dir = Path(args.out)

    wb_mode = args.wb
    honor_fuji_dr = not args.no_fuji_dr

    for file_path in files:
        scene = load_linear_scene(
            file_path,
            ev_compensation=args.ev,
            wb_mode=wb_mode,
            auto_exposure=args.auto_exposure,
            max_dimension=args.max_dim,
            honor_fuji_dr=honor_fuji_dr,
        )
        dr_note = ""
        if scene.fuji_metadata and scene.fuji_metadata.is_fujifilm:
            dr_pct = scene.fuji_metadata.effective_dr_percent
            if scene.fuji_dr_ev_applied > 0.0:
                dr_note = f", DR{dr_pct} +{scene.fuji_dr_ev_applied:.1f} EV"
            else:
                dr_note = f", DR{dr_pct}"
        for stock_key in stock_keys:
            cfg = DevelopConfig(
                film_format=args.format,
                samples_per_pixel=args.samples,
                render_microscope=args.microscope,
                microscope_center_xy=args.microscope_xy,
                color_space=args.color_space,
                push_stops=args.push,
                agitation=args.agitation,
                readout_mode=args.readout,
            )
            push_note = f", push={args.push:+.1f}EV" if args.push != 0.0 else ""
            agit_note = f", agit={args.agitation}" if args.agitation != "rotary" else ""
            readout_note = (
                f", readout={args.readout}" if args.readout != DEFAULT_READOUT_MODE else ""
            )
            ups_note = (
                f", upsampler={args.upsampler}"
                if args.upsampler != DEFAULT_SPECTRAL_UPSAMPLER
                else ""
            )
            print(
                f"Developing {file_path.name} -> [{stock_key}] "
                f"({args.format}, {args.color_space}, wb={wb_mode}{dr_note}"
                f"{push_note}{agit_note}{readout_note}{ups_note}, {args.samples} spp)..."
            )
            pipeline = E6Pipeline.from_stock(stock_key, upsampler=args.upsampler)
            result = pipeline.develop(scene.linear_rec2020, config=cfg, input_color_space="rec2020")
            written = save_developed_outputs(
                result,
                output_dir=out_dir,
                stem=scene.source_path.stem,
                save_tiff16=not args.no_tiff,
                save_jpeg=not args.no_jpg,
            )
            height, width, _ = result.srgb_encoded.shape
            crystals_b = result.estimated_crystals_frame / 1e9
            elapsed = result.elapsed_seconds
            pitch_um = result.pixel_pitch_um
            del result
            gc.collect()
            print(
                f"  Done in {elapsed:.2f}s | {width}x{height} px "
                f"({pitch_um:.2f} um/px) | "
                f"~{crystals_b:.2f}B virtual AgBrI crystals"
            )
            for p in written:
                print(f"  -> {p}")
        del scene
        gc.collect()
    return 0


def _cmd_test_target(args: argparse.Namespace) -> int:
    """Generate the synthetic 14-stop HDR test target in samples/ and develop it."""
    stock_keys = _resolve_stock_selection(args.stock)
    target_path, results = run_synthetic_target_benchmark(
        stock_keys,
        output_dir=Path(args.out),
        target_path=Path("samples") / "synthetic_test_target.tif",
        width=args.width,
        height=args.height,
        samples_per_pixel=args.samples,
        upsampler=args.upsampler,
        readout_mode=args.readout,
    )
    _print_synthetic_target_results(target_path, args.width, args.height, results)
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    """Run quantitative H&D, ISO 10508 RMS granularity, MTF, and colorimetry benchmarks."""
    stock_keys = _resolve_stock_selection(args.stock)
    out_dir = Path(args.out)

    mode_label = "fast" if args.fast else "full"
    joined = ", ".join(stock_keys)
    chem_note = ""
    if args.push != 0.0 or args.agitation != "rotary":
        chem_note = f", push={args.push:+.1f}EV, agitation={args.agitation}"
    print(
        f"Running sensitometry benchmark ({mode_label}, seed={args.seed}, "
        f"readout={args.readout}, upsampler={args.upsampler}{chem_note}) on: {joined}"
    )
    suite = benchmark_stocks(
        stock_keys,
        seed=args.seed,
        fast=args.fast,
        push_stops=args.push,
        agitation=args.agitation,
        upsampler=args.upsampler,
        readout_mode=args.readout,
        include_darkroom_matrix=args.darkroom_matrix,
    )
    written = write_benchmark_artifacts(suite, output_dir=out_dir)

    for r in suite.stocks:
        s1_note = ""
        if r.colorimetry.spectral_upsampling is not None:
            su = r.colorimetry.spectral_upsampling
            s1_note = (
                f" | S1[{su.upsampler_id}] CC24={su.colorchecker_24.rms_stop_err:.3f}EV/"
                f"dE={su.colorchecker_24.pipeline_mean_delta_e2000:.2f} "
                f"SkinFol={su.skin_foliage_heldout.rms_stop_err:.3f}EV/"
                f"dE={su.skin_foliage_heldout.pipeline_mean_delta_e2000:.2f}"
            )
        extra_note = ""
        if r.hd.datasheet_fit is not None:
            fit = r.hd.datasheet_fit
            extra_note += f" HDfit={fit.overall_rms_od:.3f}/{fit.overall_max_abs_od:.3f}OD"
        if r.granularity.nps_coarse_to_fine_ratio > 0.0:
            extra_note += f" NPS={r.granularity.nps_coarse_to_fine_ratio:.1f}x"
        if r.halation is not None:
            extra_note += (
                f" haloR/B={r.halation.optical_halo_r_to_b_ratio:.1f}x/"
                f"{r.halation.optical_halo_half_reach_um:.0f}um"
            )
        if r.spatial_chemistry is not None:
            extra_note += f" edge={r.spatial_chemistry.border_contrast_boost_od:+.3f}OD"
        print(
            f"  [{r.stock_key:<11}] "
            f"Dmin={r.hd.d_min_visual:.3f} Dmax={r.hd.d_max_visual:.2f}/{r.d_max_target:.2f} "
            f"gamma={r.hd.gamma_midscale:.2f} lat={r.hd.exposure_latitude_stops:.2f}EV | "
            f"RMS={r.granularity.rms_visual:.2f}/{r.rms_granularity_target} | "
            f"Mackie={r.mtf.mackie_peak_5_15_cymm * 100.0:.1f}%@{r.mtf.mackie_peak_freq_cymm:.0f} "
            f"MTF50={r.mtf.mtf_50_freq_cymm:.1f}cy/mm | "
            f"neut={r.colorimetry.neutral_srgb_max_spread:.4f}{extra_note}{s1_note} "
            f"({r.elapsed_seconds:.2f}s)"
        )
    for dm in suite.darkroom_matrix:
        p1 = next((pt for pt in dm.push_points if abs(pt.push_stops - 1.0) < 1e-6), None)
        ag_std = next((pt for pt in dm.agitation_points if pt.agitation == "stand"), None)
        r_scan = next((pt for pt in dm.readout_points if pt.readout_mode == "scanner"), None)
        r_lb = next((pt for pt in dm.readout_points if pt.readout_mode == "lightbox"), None)
        p1_str = f"+1EV={p1.speed_shift_ev:+.2f}EV" if p1 else ""
        std_str = (
            f" stand_lift={ag_std.mackie_boost_over_optics_5_15 * 100.0:+.1f}%" if ag_std else ""
        )
        chroma_delta = (
            r_scan.colorchecker_mean_chroma_ratio - r_lb.colorchecker_mean_chroma_ratio
            if r_scan and r_lb
            else None
        )
        ro_str = f" scan-lb={chroma_delta:+.3f}" if chroma_delta is not None else ""
        print(
            f"  [MATRIX {dm.stock_key:<11}] {p1_str}{std_str}{ro_str} ({dm.elapsed_seconds:.2f}s)"
        )

    n_pass = sum(g.status == "PASS" for g in suite.gates)
    n_fail = sum(g.status == "FAIL" for g in suite.gates)
    n_skip = sum(g.status == "SKIP" for g in suite.gates)
    gates_ok = n_fail == 0
    verdict = "PASS" if gates_ok else "FAIL"
    print(f"  Gates: {verdict} ({n_pass} passed, {n_fail} failed, {n_skip} skipped)")
    for gate in suite.gates:
        if gate.status == "FAIL":
            print(
                f"    FAIL [{gate.scope}] {gate.pillar} / {gate.name}: "
                f"{gate.measured} (target: {gate.target})"
            )

    for p in written:
        print(f"  -> {p}")

    if args.with_target:
        width, height, spp = (720, 480, 4) if args.fast else (1800, 1200, 12)
        target_path, target_results = run_synthetic_target_benchmark(
            stock_keys,
            output_dir=out_dir,
            width=width,
            height=height,
            samples_per_pixel=spp,
            seed=args.seed,
            upsampler=args.upsampler,
            readout_mode=args.readout,
        )
        _print_synthetic_target_results(target_path, width, height, target_results)

    return 0 if gates_ok else 1


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level `filmsim` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="filmsim",
        description="Physics-based Fujichrome E-6 silver-halide & dye-cloud darkroom (MLX/Metal)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("stocks", help="List available Fujifilm datasheet configurations")

    dev = sub.add_parser("develop", help="Develop a Fujifilm X-S20 .RAF file or directory of RAWs")
    dev.add_argument("input", help="Path to a .RAF/.DNG/image file or directory (e.g. samples/)")
    dev.add_argument(
        "--stock",
        default="provia_100f",
        help="Stock key ('provia_100f', 'velvia_50', comma-separated, or 'all')",
    )
    dev.add_argument("--out", default="output", help="Output directory (default: output/)")
    dev.add_argument(
        "--format",
        default="35mm",
        choices=sorted(FILM_FORMATS_MM.keys()),
        help="Physical film gate size determining crystal magnification (default: 35mm)",
    )
    dev.add_argument("--ev", type=float, default=0.0, help="Exposure compensation in stops (EV)")
    dev.add_argument(
        "--auto-exposure",
        action="store_true",
        help="Auto-meter geometric mean to middle gray (useful for unevenly exposed or dark RAWs)",
    )
    dev.add_argument(
        "--wb",
        choices=VALID_WB_MODES,
        default="as-shot",
        help=(
            "RAW white balance: 'as-shot' (camera WB, default), 'daylight' (fixed 5500K slide "
            "emulsion balance preserving golden-hour/tungsten casts), or 'auto' (grey-world)"
        ),
    )
    dev.add_argument(
        "--no-fuji-dr",
        action="store_true",
        help="Disable automatic +1/+2 EV restoration for Fujifilm DR200/DR400 .RAF files",
    )
    dev.add_argument(
        "--samples",
        type=_parse_positive_int,
        default=12,
        help="Sub-pixel Monte Carlo rays per pixel in the Metal crystal kernel (default: 12)",
    )
    dev.add_argument(
        "--max-dim",
        type=int,
        default=None,
        help="Optional max long-edge resolution in pixels for rapid previews (e.g. 2400)",
    )
    dev.add_argument(
        "--microscope",
        action="store_true",
        help="Also render a 0.14 um/px sub-micron Grain Microscope crystal/dye-cloud crop",
    )
    dev.add_argument(
        "--microscope-xy",
        type=_parse_xy,
        default=(0.5, 0.5),
        help="Normalized 'x,y' center [0..1] for the Grain Microscope crop (default: 0.5,0.5)",
    )
    dev.add_argument(
        "--color-space",
        choices=VALID_OUTPUT_COLOR_SPACES,
        default="srgb",
        help=(
            "Output display gamut with embedded ICC profile: 'srgb' (default, smooth "
            "hue-preserving compression) or 'p3' (wide-gamut Display-P3 16-bit TIFF/JPEG)"
        ),
    )
    dev.add_argument(
        "--push",
        type=_parse_push_stops,
        default=0.0,
        help=(
            f"E-6 First-Dev push/pull stops [{MIN_PUSH_STOPS:+.1f}, {MAX_PUSH_STOPS:+.1f}] "
            "(default: 0.0)"
        ),
    )
    dev.add_argument(
        "--agitation",
        choices=VALID_AGITATION_MODES,
        default="rotary",
        help=(
            "E-6 First-Developer agitation regime modulating Mackie-line border acutance: "
            "'rotary' (default, continuous lab agitation), 'intermittent', or 'stand'"
        ),
    )
    readout_help = (
        "Stage 5 film readout model: 'scanner' (default, Frontier/Noritsu-class narrowband RGB "
        "LED scanner) or 'lightbox' (physical D55 viewing table)"
    )
    dev.add_argument(
        "--readout",
        choices=VALID_READOUT_MODES,
        default=DEFAULT_READOUT_MODE,
        help=readout_help,
    )
    upsampler_help = (
        "Stage 1 spectral upsampler: 'arctic2026' (default) or 'athanor' ('athanor2027') "
        "(CC BY-SA 4.0 reflectance LUTs cached & SHA-256 verified on first use), "
        "or path to a local .toml spectral LUT descriptor"
    )
    dev.add_argument("--upsampler", default=DEFAULT_SPECTRAL_UPSAMPLER, help=upsampler_help)
    dev.add_argument("--no-tiff", action="store_true", help="Skip 16-bit TIFF export")
    dev.add_argument("--no-jpg", action="store_true", help="Skip sRGB JPEG export")

    tt = sub.add_parser(
        "test-target",
        help="Generate synthetic 14-stop HDR test target in samples/ and develop across stocks",
    )
    tt.add_argument("--stock", default="all", help="Stock key or 'all' (default: all)")
    tt.add_argument("--out", default="output", help="Output directory (default: output/)")
    tt.add_argument("--width", type=int, default=1800, help="Synthetic target width")
    tt.add_argument("--height", type=int, default=1200, help="Synthetic target height")
    tt.add_argument(
        "--samples",
        type=_parse_positive_int,
        default=12,
        help="Monte Carlo samples per pixel",
    )
    tt.add_argument(
        "--readout",
        choices=VALID_READOUT_MODES,
        default=DEFAULT_READOUT_MODE,
        help=readout_help,
    )
    tt.add_argument("--upsampler", default=DEFAULT_SPECTRAL_UPSAMPLER, help=upsampler_help)

    bm = sub.add_parser(
        "benchmark",
        help="Run quantitative sensitometry (H&D, ISO 10508 RMS, MTF, ColorChecker) benchmarks",
    )
    bm.add_argument("--stock", default="all", help="Stock key, comma-separated list, or 'all'")
    bm.add_argument("--out", default="output", help="Output directory (default: output/)")
    bm.add_argument(
        "--seed",
        type=int,
        default=20261215,
        help="Deterministic PRNG seed for reproducible measurements (default: 20261215)",
    )
    bm.add_argument(
        "--fast",
        action="store_true",
        help="Use smaller patches / fewer realizations for rapid iteration",
    )
    bm.add_argument(
        "--push",
        type=_parse_push_stops,
        default=0.0,
        help=(
            f"E-6 First-Dev push/pull stops [{MIN_PUSH_STOPS:+.1f}, {MAX_PUSH_STOPS:+.1f}] "
            "(default: 0.0)"
        ),
    )
    bm.add_argument(
        "--agitation",
        choices=VALID_AGITATION_MODES,
        default="rotary",
        help="E-6 First-Developer agitation regime ('rotary', 'intermittent', or 'stand')",
    )
    bm.add_argument(
        "--readout",
        choices=VALID_READOUT_MODES,
        default=DEFAULT_READOUT_MODE,
        help=readout_help,
    )
    bm.add_argument("--upsampler", default=DEFAULT_SPECTRAL_UPSAMPLER, help=upsampler_help)
    bm.add_argument(
        "--with-target",
        action="store_true",
        help="Also render the 14-stop HDR synthetic test target and Grain Microscope triptych",
    )
    bm.add_argument(
        "--darkroom-matrix",
        action="store_true",
        help=(
            "Sweep push/pull (-1..+2 EV), agitation (rotary/intermittent/stand), and "
            "readout (scanner/lightbox) controls"
        ),
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the `filmsim` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "stocks":
        return _cmd_stocks()
    if args.command == "develop":
        return _cmd_develop(args)
    if args.command == "test-target":
        return _cmd_test_target(args)
    if args.command == "benchmark":
        return _cmd_benchmark(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
