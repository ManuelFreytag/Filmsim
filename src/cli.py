"""Command-line entrypoint for developing RAW photos and running sensitometry benchmarks."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

from src import __version__
from src.benchmark import (
    DarkroomMatrixStockResult,
    StockBenchmarkReport,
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
from src.physics.crystals import DEFAULT_GRAIN_ENGINE, VALID_GRAIN_ENGINES
from src.physics.optics import resolve_specular_halation_boost
from src.physics.readout import DEFAULT_READOUT_MODE, VALID_READOUT_MODES
from src.physics.spectral_luts import DEFAULT_SPECTRAL_UPSAMPLER
from src.pipeline import (
    MAX_SCAN_EV,
    MIN_SCAN_EV,
    DevelopConfig,
    FilmPipeline,
    validate_scan_ev,
)
from src.utils.colorimetry import VALID_OUTPUT_COLOR_SPACES
from src.utils.export import (
    DEFAULT_EXPORT_FORMAT,
    VALID_EXPORT_FORMATS,
    save_developed_outputs,
)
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
    """Parse and validate `--push` stops within the supported range [-1.0, +2.0]."""
    try:
        return validate_push_stops(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parse_scan_ev(value: str) -> float:
    """Parse and validate `--scan-ev` scanner density offset within [-4.0, +4.0]."""
    try:
        return validate_scan_ev(float(value))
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
    render_microscope = args.microscope or args.microscope_xy is not None
    microscope_center_xy = args.microscope_xy if args.microscope_xy is not None else (0.5, 0.5)

    for file_path in files:
        scene = load_linear_scene(
            file_path,
            ev_compensation=args.ev,
            wb_mode=wb_mode,
            auto_exposure=args.auto_exposure,
            max_dimension=args.max_dim,
            honor_fuji_dr=honor_fuji_dr,
        )
        dr_label = ""
        if scene.fuji_metadata and scene.fuji_metadata.is_fujifilm:
            dr_pct = scene.fuji_metadata.effective_dr_percent
            dr_label = f"DR{dr_pct}"
            if scene.fuji_dr_ev_applied > 0.0:
                dr_label += f" +{scene.fuji_dr_ev_applied:.1f} EV"
        for stock_key in stock_keys:
            cfg = DevelopConfig(
                film_format=args.format,
                samples_per_pixel=args.samples,
                render_microscope=render_microscope,
                microscope_center_xy=microscope_center_xy,
                color_space=args.color_space,
                push_stops=args.push,
                agitation=args.agitation,
                readout_mode=args.readout,
                scan_ev=args.scan_ev,
                wb_mode=wb_mode,
                grain_engine=args.grain_engine,
                retain_intermediates=False,
                sensor_clip_ceiling=scene.sensor_clip_ceiling,
                scene_clip_ev100=scene.scene_clip_ev100,
                specular_halation_boost=args.specular_halation,
            )
            pipeline = FilmPipeline.from_stock(stock_key, upsampler=args.upsampler)
            effective_spec_hal = resolve_specular_halation_boost(
                pipeline.stock.optics,
                sensor_clip_ceiling=scene.sensor_clip_ceiling,
                scene_clip_ev100=scene.scene_clip_ev100,
                specular_halation_boost=args.specular_halation,
            )
            details = [args.format, args.color_space, f"wb={wb_mode}"]
            if args.specular_halation is not None or effective_spec_hal > 1.0:
                details.append(f"spec_hal={effective_spec_hal:.1f}x")
            if args.ev != 0.0:
                details.append(f"ev={args.ev:+.1f}EV")
            if dr_label:
                details.append(dr_label)
            if args.push != 0.0:
                details.append(f"push={args.push:+.1f}EV")
            if args.agitation != "rotary":
                details.append(f"agit={args.agitation}")
            if args.readout != DEFAULT_READOUT_MODE:
                details.append(f"readout={args.readout}")
            if args.scan_ev != 0.0:
                details.append(f"scan_ev={args.scan_ev:+.1f}EV")
            if args.upsampler != DEFAULT_SPECTRAL_UPSAMPLER:
                details.append(f"upsampler={args.upsampler}")
            if args.grain_engine != DEFAULT_GRAIN_ENGINE:
                details.append(f"grain={args.grain_engine}")
            else:
                details.append(f"{args.samples} spp")
            print(f"Developing {file_path.name} -> [{stock_key}] ({', '.join(details)})...")
            result = pipeline.develop(scene.linear_rec2020, config=cfg, input_color_space="rec2020")
            written = save_developed_outputs(
                result,
                output_dir=out_dir,
                stem=scene.source_path.stem,
                export_format=args.export,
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
    """Generate the synthetic 14-stop HDR test target in `--out` and develop it."""
    stock_keys = _resolve_stock_selection(args.stock)
    target_path, results = run_synthetic_target_benchmark(
        stock_keys,
        output_dir=Path(args.out),
        width=args.width,
        height=args.height,
        samples_per_pixel=args.samples,
        upsampler=args.upsampler,
        readout_mode=args.readout,
        scan_ev=args.scan_ev,
        export_format=args.export,
    )
    _print_synthetic_target_results(target_path, args.width, args.height, results)
    return 0


def _format_stock_benchmark_line(report: StockBenchmarkReport) -> str:
    """Format a concise single-stock quantitative benchmark summary line."""
    extras: list[str] = []
    if report.hd.datasheet_fit is not None:
        fit = report.hd.datasheet_fit
        extras.append(f"HDfit={fit.overall_rms_od:.3f}/{fit.overall_max_abs_od:.3f}OD")
    if report.granularity.nps_coarse_to_fine_ratio > 0.0:
        extras.append(f"NPS={report.granularity.nps_coarse_to_fine_ratio:.1f}x")
    if report.halation is not None:
        extras.append(
            f"haloR/B={report.halation.optical_halo_r_to_b_ratio:.1f}x/"
            f"{report.halation.optical_halo_half_reach_um:.0f}um"
        )
    if report.spatial_chemistry is not None:
        extras.append(f"edge={report.spatial_chemistry.border_contrast_boost_od:+.3f}OD")
    segments = [
        f"Dmin={report.hd.d_min_visual:.3f} Dmax={report.hd.d_max_visual:.2f}/"
        f"{report.d_max_target:.2f} gamma={report.hd.gamma_midscale:.2f} "
        f"lat={report.hd.exposure_latitude_stops:.2f}EV",
        f"RMS={report.granularity.rms_visual:.2f}/{report.rms_granularity_target}",
        f"Mackie={report.mtf.mackie_peak_5_15_cymm * 100.0:.1f}%"
        f"@{report.mtf.mackie_peak_freq_cymm:.0f} MTF50={report.mtf.mtf_50_freq_cymm:.1f}cy/mm",
        " ".join([f"neut={report.colorimetry.neutral_srgb_max_spread:.4f}", *extras]),
    ]
    if report.colorimetry.spectral_upsampling is not None:
        upsampling = report.colorimetry.spectral_upsampling
        segments.append(
            f"S1[{upsampling.upsampler_id}] CC24={upsampling.colorchecker_24.rms_stop_err:.3f}EV/"
            f"dE={upsampling.colorchecker_24.pipeline_mean_delta_e2000:.2f} "
            f"SkinFol={upsampling.skin_foliage_heldout.rms_stop_err:.3f}EV/"
            f"dE={upsampling.skin_foliage_heldout.pipeline_mean_delta_e2000:.2f}"
        )
    return f"  [{report.stock_key:<11}] {' | '.join(segments)} ({report.elapsed_seconds:.2f}s)"


def _format_darkroom_matrix_line(matrix_result: DarkroomMatrixStockResult) -> str:
    """Format a concise darkroom control matrix summary line for one stock."""
    push_by_stop = {round(point.push_stops, 2): point for point in matrix_result.push_points}
    agit_by_mode = {point.agitation: point for point in matrix_result.agitation_points}
    readout_by_mode = {point.readout_mode: point for point in matrix_result.readout_points}
    matrix_parts: list[str] = []
    if 1.0 in push_by_stop:
        matrix_parts.append(f"+1EV={push_by_stop[1.0].speed_shift_ev:+.2f}EV")
    if "stand" in agit_by_mode:
        lift_pct = agit_by_mode["stand"].mackie_boost_over_optics_5_15 * 100.0
        matrix_parts.append(f"stand_lift={lift_pct:+.1f}%")
    if matrix_result.scan_ev_cancel_1ev_err_srgb is not None:
        matrix_parts.append(f"cancel1EV={matrix_result.scan_ev_cancel_1ev_err_srgb:.3f}")
    elif "scanner" in readout_by_mode and "lightbox" in readout_by_mode:
        delta = (
            readout_by_mode["scanner"].colorchecker_mean_chroma_ratio
            - readout_by_mode["lightbox"].colorchecker_mean_chroma_ratio
        )
        matrix_parts.append(f"scan-lb={delta:+.3f}")
    return (
        f"  [MATRIX {matrix_result.stock_key:<11}] {' '.join(matrix_parts)} "
        f"({matrix_result.elapsed_seconds:.2f}s)"
    )


def _cmd_benchmark(args: argparse.Namespace) -> int:
    """Run quantitative H&D, ISO 10508 RMS granularity, MTF, and colorimetry benchmarks."""
    stock_keys = _resolve_stock_selection(args.stock)
    out_dir = Path(args.out)

    mode_label = "fast" if args.fast else "full"
    joined = ", ".join(stock_keys)
    header_parts = [
        mode_label,
        f"seed={args.seed}",
        f"readout={args.readout}",
        f"upsampler={args.upsampler}",
    ]
    if args.push != 0.0 or args.agitation != "rotary":
        header_parts.extend([f"push={args.push:+.1f}EV", f"agitation={args.agitation}"])
    if args.scan_ev != 0.0:
        header_parts.append(f"scan_ev={args.scan_ev:+.1f}EV")
    print(f"Running sensitometry benchmark ({', '.join(header_parts)}) on: {joined}")
    suite = benchmark_stocks(
        stock_keys,
        seed=args.seed,
        fast=args.fast,
        push_stops=args.push,
        agitation=args.agitation,
        upsampler=args.upsampler,
        readout_mode=args.readout,
        scan_ev=args.scan_ev,
        include_darkroom_matrix=args.darkroom_matrix,
    )
    written = write_benchmark_artifacts(suite, output_dir=out_dir)

    for report in suite.stocks:
        print(_format_stock_benchmark_line(report))

    for matrix_result in suite.darkroom_matrix:
        print(_format_darkroom_matrix_line(matrix_result))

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
            scan_ev=args.scan_ev,
        )
        _print_synthetic_target_results(target_path, width, height, target_results)

    return 0 if gates_ok else 1


def _add_shared_options(
    subparser: argparse.ArgumentParser,
    *,
    stock_default: str,
    stock_help: str,
    include_samples: bool = False,
    include_chemistry: bool = False,
    include_export: bool = False,
) -> None:
    """Register CLI flags shared across `develop`, `test-target`, and `benchmark`."""
    subparser.add_argument("--stock", default=stock_default, help=stock_help)
    subparser.add_argument("--out", default="output", help="Output directory (default: output/)")
    if include_export:
        subparser.add_argument(
            "--export",
            choices=VALID_EXPORT_FORMATS,
            default=DEFAULT_EXPORT_FORMAT,
            help=(
                "Developed image export format: 'jpg' (default, quality-96 4:4:4 JPEG with ICC "
                "profile), 'tiff' (16-bit deflate TIFF with ICC profile), or 'both'"
            ),
        )
    if include_samples:
        subparser.add_argument(
            "--samples",
            type=_parse_positive_int,
            default=12,
            help="Sub-pixel Monte Carlo rays per pixel in the Metal crystal kernel (default: 12)",
        )
    if include_chemistry:
        subparser.add_argument(
            "--push",
            type=_parse_push_stops,
            default=0.0,
            help=(
                f"Developer push/pull stops [{MIN_PUSH_STOPS:+.1f}, {MAX_PUSH_STOPS:+.1f}] "
                "(default: 0.0)"
            ),
        )
        subparser.add_argument(
            "--agitation",
            choices=VALID_AGITATION_MODES,
            default="rotary",
            help=(
                "Developer agitation regime modulating Mackie-line border acutance: "
                "'rotary' (default, continuous lab agitation), 'intermittent', or 'stand'"
            ),
        )
        subparser.add_argument(
            "--scan-ev",
            type=_parse_scan_ev,
            default=0.0,
            help=(
                f"C-41 scanner printer-light density offset in stops "
                f"[{MIN_SCAN_EV:+.1f}, {MAX_SCAN_EV:+.1f}] (default: 0.0)"
            ),
        )
    subparser.add_argument(
        "--readout",
        choices=VALID_READOUT_MODES,
        default=DEFAULT_READOUT_MODE,
        help=(
            "Stage 5 film readout model: 'scanner' (default, Frontier/Noritsu-class narrowband "
            "RGB LED scanner) or 'lightbox' (physical D55 viewing table)"
        ),
    )
    subparser.add_argument(
        "--upsampler",
        default=DEFAULT_SPECTRAL_UPSAMPLER,
        help=(
            "Stage 1 spectral upsampler: 'arctic2026' (default) or 'athanor' ('athanor2027') "
            "(CC BY-SA 4.0 reflectance LUTs cached & SHA-256 verified on first use), "
            "or path to a local .toml spectral LUT descriptor"
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level `filmsim` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="filmsim",
        description="Physics-based E-6 & C-41 silver-halide & dye-cloud darkroom (MLX/Metal)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("stocks", help="List available Fujifilm datasheet configurations")

    dev = sub.add_parser("develop", help="Develop a Fujifilm X-S20 .RAF file or directory of RAWs")
    dev.add_argument("input", help="Path to a .RAF/.DNG/image file or directory (e.g. samples/)")
    _add_shared_options(
        dev,
        stock_default="provia_100f",
        stock_help=(
            "Stock key ('provia_100f', 'velvia_50', 'velvia_100', 'pro_400h', 'eterna_500t', "
            "'superia_400', comma-separated, or 'all')"
        ),
        include_samples=True,
        include_chemistry=True,
        include_export=True,
    )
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
            "RAW white balance: 'as-shot' (camera WB, default), 'daylight' (fixed film "
            "emulsion balance preserving golden-hour/tungsten casts), or 'auto' (grey-world)"
        ),
    )
    dev.add_argument(
        "--no-fuji-dr",
        action="store_true",
        help="Disable automatic +1/+2 EV restoration for Fujifilm DR200/DR400 .RAF files",
    )
    dev.add_argument(
        "--specular-halation",
        type=float,
        default=None,
        help=(
            "Override red-channel specular halation recovery multiplier above 85%% of camera "
            "RAW clip ceiling (>= 1.0; default: EXIF EV_clip radiometric scaling up to the "
            "stock YAML cap, e.g. 8.0x at night on eterna_500t, 1.0 disables)"
        ),
    )
    dev.add_argument(
        "--max-dim",
        type=_parse_positive_int,
        default=None,
        help="Optional max long-edge resolution in pixels for rapid previews (e.g. 2400)",
    )
    dev.add_argument(
        "--grain-engine",
        choices=VALID_GRAIN_ENGINES,
        default=DEFAULT_GRAIN_ENGINE,
        help=(
            "Stage 4 grain synthesis engine: 'exact' (default, per-crystal AgBrI simulation) "
            "or 'campbell' (O(1) per-pixel shot noise; ~1000x faster on fine-grain stocks like "
            "pro_400h at full-frame resolution; see docs/04-grain-engines.md)"
        ),
    )
    dev.add_argument(
        "--microscope",
        action="store_true",
        help="Also render a 0.14 um/px sub-micron Grain Microscope crystal/dye-cloud crop",
    )
    dev.add_argument(
        "--microscope-xy",
        type=_parse_xy,
        default=None,
        help=(
            "Normalized 'x,y' center [0..1] for the Grain Microscope crop "
            "(implies --microscope; default: 0.5,0.5)"
        ),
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

    target_parser = sub.add_parser(
        "test-target",
        help="Generate synthetic 14-stop HDR test target in --out and develop across stocks",
    )
    _add_shared_options(
        target_parser,
        stock_default="all",
        stock_help="Stock key or 'all' (default: all)",
        include_samples=True,
        include_export=True,
    )
    target_parser.add_argument(
        "--scan-ev",
        type=_parse_scan_ev,
        default=0.0,
        help=(
            f"C-41 scanner printer-light density offset in stops "
            f"[{MIN_SCAN_EV:+.1f}, {MAX_SCAN_EV:+.1f}] (default: 0.0)"
        ),
    )
    target_parser.add_argument(
        "--width", type=_parse_positive_int, default=1800, help="Synthetic target width"
    )
    target_parser.add_argument(
        "--height", type=_parse_positive_int, default=1200, help="Synthetic target height"
    )

    benchmark_parser = sub.add_parser(
        "benchmark",
        help="Run quantitative sensitometry (H&D, ISO 10508 RMS, MTF, ColorChecker) benchmarks",
    )
    _add_shared_options(
        benchmark_parser,
        stock_default="all",
        stock_help="Stock key, comma-separated list, or 'all'",
        include_chemistry=True,
    )
    benchmark_parser.add_argument(
        "--seed",
        type=int,
        default=20261215,
        help="Deterministic PRNG seed for reproducible measurements (default: 20261215)",
    )
    benchmark_parser.add_argument(
        "--fast",
        action="store_true",
        help="Use smaller patches / fewer realizations for rapid iteration",
    )
    benchmark_parser.add_argument(
        "--with-target",
        action="store_true",
        help="Also render the 14-stop HDR synthetic test target and Grain Microscope triptych",
    )
    benchmark_parser.add_argument(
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
