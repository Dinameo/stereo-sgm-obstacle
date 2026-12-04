"""Command-line interface for stereo-sgm-obstacle."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from stereo_sgm_obstacle import __version__


def _handle_placeholder(args: argparse.Namespace) -> int:
    phase_map = {
        "synth": "Phase 2 (Synthetic stereo scene generator & ground-truth disparity)",
        "run": "Phase 3-4 (Census + SGM + LRC + Subpixel + U/V-Disparity 3D obstacle pipeline)",
        "eval": "Phase 4-5 (Quantitative evaluation on synthetic & real stereo benchmarks)",
        "download": "Phase 5 (Real stereo dataset downloader)",
    }
    target = phase_map.get(args.command, "upcoming phase")
    print(
        f"[stereo-sgm-obstacle v{__version__}] Subcommand '{args.command}' is scaffolded "
        f"in Phase 1 and scheduled for {target}."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="stereo-sgm-obstacle",
        description=(
            "Pure mathematical stereo vision (Census + SGM + LRC + Subpixel + "
            "U/V-Disparity) for 3D obstacle detection with 0% AI/ML/DL."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    synth_parser = subparsers.add_parser(
        "synth",
        help="Generate synthetic rectified stereo pairs with ground-truth disparity and 3D boxes.",
    )
    synth_parser.add_argument(
        "--output-dir",
        default="outputs/synth",
        help="Directory to write synthetic stereo pairs and metadata.",
    )
    synth_parser.set_defaults(func=_handle_placeholder)

    run_parser = subparsers.add_parser(
        "run",
        help="Run Census + SGM + U/V-Disparity 3D obstacle detection on a stereo pair.",
    )
    run_parser.add_argument("--left", help="Path to rectified left image.")
    run_parser.add_argument("--right", help="Path to rectified right image.")
    run_parser.add_argument(
        "--output-dir",
        default="outputs/run",
        help="Directory to write disparity, U/V-disparity, and 3D obstacle outputs.",
    )
    run_parser.set_defaults(func=_handle_placeholder)

    eval_parser = subparsers.add_parser(
        "eval",
        help="Evaluate disparity accuracy (MAE, RMSE, Bad-1px/Bad-2px) and 3D obstacle metrics.",
    )
    eval_parser.add_argument(
        "--dataset-dir",
        default="data",
        help="Directory containing stereo pairs and ground truth.",
    )
    eval_parser.set_defaults(func=_handle_placeholder)

    download_parser = subparsers.add_parser(
        "download",
        help="Download public real-world stereo benchmark samples (e.g. Middlebury/KITTI).",
    )
    download_parser.add_argument(
        "--dest",
        default="data",
        help="Destination directory for downloaded stereo samples.",
    )
    download_parser.set_defaults(func=_handle_placeholder)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the stereo-sgm-obstacle CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
