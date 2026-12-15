"""Command-line interface for developing X-S20 .RAF photos and synthetic sensitometric targets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from filmsim.pipeline import DevelopConfig, develop_file
from filmsim.raw_loader import is_supported_input
from filmsim.stocks import FILM_FORMATS_MM, list_stock_names, load_stock
from filmsim.synthetic_target import write_synthetic_test_target


def _resolve_stocks(stock_arg: str) -> list[str]:
    """Expand 'all' or a single stock name into a validated list of stock keys."""
    available = list_stock_names()
    if stock_arg.lower() == "all":
        return available
    if stock_arg not in available:
        raise SystemExit(
            f"Unknown stock '{stock_arg}'. Available stocks: {', '.join(available)} (or 'all')"
        )
    return [stock_arg]


def _collect_inputs(target: Path) -> list[Path]:
    """Collect one file or all supported RAW/image files inside a directory."""
    if target.is_file():
        return [target]
    if target.is_dir():
        files = sorted(p for p in target.iterdir() if p.is_file() and is_supported_input(p))
        if not files:
            raise SystemExit(
                f"No supported RAW or image files found in '{target}'. "
                "Drop your X-S20 .RAF files there or run `uv run filmsim test-target`."
            )
        return files
    raise SystemExit(f"Input path does not exist: {target}")


def _cmd_stocks() -> int:
    """Print available Fujifilm physical datasheet presets."""
    print("Available physics-based film stocks:")
    for key in list_stock_names():
        st = load_stock(key)
        print(
            f"  - {st.key:<14} {st.name} ({st.code}, {st.process}, ISO {st.iso}, "
            f"RMS {st.rms_granularity}, Dmax {st.d_max_target:.2f})"
        )
    return 0


def _cmd_develop(args: argparse.Namespace) -> int:
    """Develop one or more RAW/image files through selected physical stock emulsions."""
    stocks = _resolve_stocks(args.stock)
    inputs = _collect_inputs(Path(args.input))
    out_dir = Path(args.out)

    for input_path in inputs:
        for stock_key in stocks:
            cfg = DevelopConfig(
                stock_name=stock_key,
                film_format=args.format,
                ev_compensation=args.ev,
                samples_per_pixel=args.samples,
                use_camera_wb=not args.auto_wb,
                auto_exposure=args.auto_exposure,
                max_dimension=args.max_dim,
                export_microscope=args.microscope,
                microscope_center=(args.microscope_x, args.microscope_y),
            )
            result, written = develop_file(
                input_path=input_path,
                output_dir=out_dir,
                config=cfg,
                save_tiff16=not args.no_tiff,
                save_jpeg=not args.no_jpg,
            )
            h, w, _ = result.srgb_encoded.shape
            cryst_b = result.estimated_crystals_frame / 1e9
            files_str = ", ".join(str(p) for p in written)
            print(
                f"[{result.stock.name}] {input_path.name} ({w}x{h}, "
                f"{result.pixel_pitch_um:.2f} um/px, ~{cryst_b:.1f}B virtual crystals) "
                f"developed in {result.elapsed_seconds:.2f}s -> {files_str}"
            )
    return 0


def _cmd_test_target(args: argparse.Namespace) -> int:
    """Generate `samples/synthetic_test_target.tif` and develop it across selected stocks."""
    target_path = write_synthetic_test_target(Path("samples") / "synthetic_test_target.tif")
    print(f"Generated linear float32 test target: {target_path}")

    stocks = _resolve_stocks(args.stock)
    out_dir = Path(args.out)
    for stock_key in stocks:
        cfg = DevelopConfig(
            stock_name=stock_key,
            film_format=args.format,
            samples_per_pixel=args.samples,
            export_microscope=True,
            microscope_center=(0.50, 0.16),  # 18% middle-gray step on the sensitometric wedge
        )
        result, written = develop_file(
            input_path=target_path,
            output_dir=out_dir,
            config=cfg,
        )
        cryst_b = result.estimated_crystals_frame / 1e9
        files_str = ", ".join(str(p) for p in written)
        print(
            f"[{result.stock.name}] synthetic_test_target ({result.elapsed_seconds:.2f}s, "
            f"~{cryst_b:.1f}B virtual crystals) -> {files_str}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the `filmsim` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="filmsim",
        description="Physics-based silver-halide crystal & E-6 slide film simulator (MLX/Metal).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("stocks", help="List available physical film stock datasheets.")

    dev = sub.add_parser("develop", help="Develop a .RAF RAW file or folder of RAWs.")
    dev.add_argument("input", help="Path to an X-S20 .RAF file (or directory such as samples/).")
    dev.add_argument(
        "--stock",
        default="provia_100f",
        help="Stock key ('provia_100f', 'velvia_50', or 'all'). Default: provia_100f.",
    )
    dev.add_argument(
        "--ev",
        type=float,
        default=0.0,
        help="Exposure compensation in stops (e.g. +0.3 or -0.5). Default: 0.0.",
    )
    dev.add_argument(
        "--samples",
        type=int,
        default=12,
        help="Monte Carlo sub-pixel rays per pixel (4=fast preview, 12=clean, 24=ultra). Default: 12.",
    )
    dev.add_argument(
        "--format",
        choices=sorted(FILM_FORMATS_MM.keys()),
        default="35mm",
        help="Physical film gate size determining crystal-to-pixel scale. Default: 35mm.",
    )
    dev.add_argument(
        "--auto-exposure",
        action="store_true",
        help="Auto-meter scene geometric-mean luminance to middle gray (useful for DR400 RAWs).",
    )
    dev.add_argument(
        "--auto-wb",
        action="store_true",
        help="Use LibRaw auto white balance instead of as-shot camera white balance.",
    )
    dev.add_argument(
        "--max-dim",
        type=int,
        default=None,
        help="Optional max pixel long edge for quick proxy develops (e.g. 2048).",
    )
    dev.add_argument(
        "--microscope",
        action="store_true",
        help="Also render a 0.14 um/px (~40x) Grain Microscope PNG showing individual dye clouds.",
    )
    dev.add_argument(
        "--microscope-x",
        type=float,
        default=0.5,
        help="Normalized X center [0..1] for Grain Microscope crop. Default: 0.5.",
    )
    dev.add_argument(
        "--microscope-y",
        type=float,
        default=0.5,
        help="Normalized Y center [0..1] for Grain Microscope crop. Default: 0.5.",
    )
    dev.add_argument("--no-tiff", action="store_true", help="Skip writing 16-bit TIFF output.")
    dev.add_argument("--no-jpg", action="store_true", help="Skip writing comparison JPEG output.")
    dev.add_argument("--out", default="output", help="Output folder. Default: output/.")

    tt = sub.add_parser(
        "test-target",
        help="Generate samples/synthetic_test_target.tif and develop it with Grain Microscope crops.",
    )
    tt.add_argument("--stock", default="all", help="Stock key or 'all'. Default: all.")
    tt.add_argument(
        "--format",
        choices=sorted(FILM_FORMATS_MM.keys()),
        default="35mm",
        help="Physical film gate size. Default: 35mm.",
    )
    tt.add_argument(
        "--samples", type=int, default=16, help="Sub-pixel rays per pixel. Default: 16."
    )
    tt.add_argument("--out", default="output", help="Output folder. Default: output/.")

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
    return 1


if __name__ == "__main__":
    sys.exit(main())
