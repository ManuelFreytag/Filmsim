"""Command-line interface for developing Fujifilm X-S20 .RAF photos and synthetic test targets."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from filmsim.benchmark import benchmark_stocks, write_benchmark_artifacts
from filmsim.pipeline import (
    DevelopConfig,
    develop_file,
    develop_linear_rgb,
    get_prepared_stock,
    render_grain_microscope_patch,
    save_developed_outputs,
)
from filmsim.raw_loader import (
    VALID_WB_MODES,
    is_supported_input,
    load_linear_scene,
)
from filmsim.stocks import FILM_FORMATS_MM, list_stock_names, load_stock
from filmsim.synthetic_target import write_synthetic_target_tiff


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


def _parse_xy(value: str) -> tuple[float, float]:
    """Parse normalized 'x,y' coordinates in [0, 1] for the Grain Microscope center."""
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Expected normalized 'x,y' coordinates such as '0.5,0.5'")
    x, y = float(parts[0]), float(parts[1])
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise argparse.ArgumentTypeError("Microscope coordinates must lie in [0.0, 1.0]")
    return x, y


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
                stock_name=stock_key,
                film_format=args.format,
                ev_compensation=args.ev,
                auto_exposure=args.auto_exposure,
                wb_mode=wb_mode,
                honor_fuji_dr=honor_fuji_dr,
                samples_per_pixel=args.samples,
                max_dimension=args.max_dim,
                render_microscope=args.microscope,
                microscope_center_xy=args.microscope_xy,
            )
            print(
                f"Developing {file_path.name} -> [{stock_key}] "
                f"({args.format}, wb={wb_mode}{dr_note}, {args.samples} spp)..."
            )
            result = develop_linear_rgb(scene.linear_srgb, config=cfg)
            written = save_developed_outputs(
                result,
                output_dir=out_dir,
                stem=scene.source_path.stem,
                save_tiff16=not args.no_tiff,
                save_jpeg=not args.no_jpg,
            )
            h, w, _ = result.srgb_encoded.shape
            crystals_b = result.estimated_crystals_frame / 1e9
            elapsed = result.elapsed_seconds
            pitch_um = result.pixel_pitch_um
            del result
            gc.collect()
            print(
                f"  Done in {elapsed:.2f}s | {w}x{h} px "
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
    samples_dir = Path("samples")
    target_path = write_synthetic_target_tiff(
        samples_dir / "synthetic_test_target.tif",
        width=args.width,
        height=args.height,
    )
    print(f"Generated linear HDR test target -> {target_path} ({args.width}x{args.height})")

    stock_keys = _resolve_stock_selection(args.stock)
    out_dir = Path(args.out)

    for stock_key in stock_keys:
        cfg = DevelopConfig(
            stock_name=stock_key,
            film_format="35mm",
            samples_per_pixel=args.samples,
            render_microscope=False,
        )
        print(f"Developing synthetic target -> [{stock_key}]...")
        result, written = develop_file(target_path, output_dir=out_dir, config=cfg)

        stock, tables, calibrated = get_prepared_stock(stock_key)
        zones = [
            ("white_90pct", (0.11, 0.70)),
            ("midgray_18pct", (0.56, 0.70)),
            ("shadow_3pct", (0.86, 0.70)),
        ]
        for _, (zx, zy) in zones:
            h, w, _ = result.cmy_optical_density.shape
            px = int(zx * w)
            py = int(zy * h)
            local_d = np.mean(
                result.cmy_optical_density[py - 8 : py + 8, px - 8 : px + 8], axis=(0, 1)
            )
            print(
                f"  Zone ({zx:.2f},{zy:.2f}) mean CMY optical density: "
                f"C={local_d[0]:.2f}, M={local_d[1]:.2f}, Y={local_d[2]:.2f}"
            )

        elapsed = result.elapsed_seconds
        crystals_b = result.estimated_crystals_frame / 1e9
        del result
        gc.collect()

        micro_panels = []
        for refl in (0.90, 0.18, 0.031):
            exp_patch = np.full((64, 64, 3), refl, dtype=np.float32)
            dev_patch = np.ones((64, 64), dtype=np.float32)
            inh_patch = np.zeros((64, 64, 3), dtype=np.float32)
            panel = render_grain_microscope_patch(
                actinic_opt_np=exp_patch,
                dev_np=dev_patch,
                inh_np=inh_patch,
                stock=stock,
                tables=tables,
                calibrated=calibrated,
                image_pixel_pitch_um=5.0,
                center_xy=(0.5, 0.5),
                size_px=360,
                microscope_pitch_um=0.12,
            )
            micro_panels.append(panel)

        divider = np.ones((360, 4, 3), dtype=np.float32) * 0.15
        triptych = np.concatenate(
            [micro_panels[0], divider, micro_panels[1], divider, micro_panels[2]], axis=1
        )
        triptych_path = out_dir / f"synthetic_test_target_{stock.key}_microscope_triptych.png"
        triptych_u8 = np.round(np.clip(triptych, 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(triptych_u8, mode="RGB").save(triptych_path)

        print(f"  Completed [{stock.name}] in {elapsed:.2f}s (~{crystals_b:.2f}B virtual crystals)")
        for p in [*written, triptych_path]:
            print(f"  -> {p}")

    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    """Run quantitative H&D, ISO 10508 RMS granularity, MTF, and colorimetry benchmarks."""
    stock_keys = _resolve_stock_selection(args.stock)
    out_dir = Path(args.out)

    mode_label = "fast" if args.fast else "full"
    joined = ", ".join(stock_keys)
    print(f"Running sensitometry benchmark ({mode_label}, seed={args.seed}) on: {joined}")
    suite = benchmark_stocks(stock_keys, seed=args.seed, fast=args.fast)
    written = write_benchmark_artifacts(suite, output_dir=out_dir)

    for r in suite.stocks:
        print(
            f"  [{r.stock_key:<11}] "
            f"Dmin={r.hd.d_min_visual:.3f} Dmax={r.hd.d_max_visual:.2f}/{r.d_max_target:.2f} "
            f"gamma={r.hd.gamma_midscale:.2f} lat={r.hd.exposure_latitude_stops:.2f}EV | "
            f"RMS={r.granularity.rms_visual:.2f}/{r.rms_granularity_target} | "
            f"Mackie={r.mtf.mackie_peak_5_15_cymm * 100.0:.1f}%@{r.mtf.mackie_peak_freq_cymm:.0f} "
            f"MTF50={r.mtf.mtf_50_freq_cymm:.1f}cy/mm | "
            f"neut={r.colorimetry.neutral_srgb_max_spread:.4f} ({r.elapsed_seconds:.2f}s)"
        )
    for p in written:
        print(f"  -> {p}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level `filmsim` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="filmsim",
        description="Physics-based Fujichrome E-6 silver-halide & dye-cloud darkroom (MLX/Metal)",
    )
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
        type=int,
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
    tt.add_argument("--samples", type=int, default=12, help="Monte Carlo samples per pixel")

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
