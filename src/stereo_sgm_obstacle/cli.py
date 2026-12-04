"""Command-line interface for stereo-sgm-obstacle."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from stereo_sgm_obstacle import __version__
from stereo_sgm_obstacle.datasets import download_middlebury_2003
from stereo_sgm_obstacle.evaluation import run_ablation_suite
from stereo_sgm_obstacle.pipeline import run_stereo_obstacle_pipeline
from stereo_sgm_obstacle.visualization import generate_verification_assets
from stereo_sgm_obstacle.synthetic import (
    default_synthetic_scene_camera,
    generate_synthetic_scene,
    save_synthetic_scene,
)
from stereo_sgm_obstacle.types import SGMConfig, StereoCameraParams, UVDisparityConfig


def _handle_synth(args: argparse.Namespace) -> int:
    scene = generate_synthetic_scene(
        seed=args.seed,
        noise_std=args.noise_std,
        right_gain=args.right_gain,
        right_bias=args.right_bias,
    )
    out_path = save_synthetic_scene(scene, args.out)
    print(
        f"[stereo-sgm-obstacle synth] Saved synthetic stereo scene "
        f"({scene.camera.width}x{scene.camera.height}, {len(scene.gt_obstacles)} obstacles, "
        f"seed={scene.seed}) to {out_path}"
    )
    return 0


def _handle_run(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)

    if args.left and args.right:
        left = cv2.imread(str(args.left), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(args.right), cv2.IMREAD_GRAYSCALE)
        if left is None or right is None:
            raise FileNotFoundError(f"Could not read stereo pair: left={args.left}, right={args.right}")
        h, w = left.shape[:2]
        camera = StereoCameraParams(
            fx=args.fx,
            fy=args.fy,
            cx=args.cx if args.cx is not None else w / 2.0,
            cy=args.cy if args.cy is not None else h / 2.0,
            baseline_m=args.baseline,
            width=w,
            height=h,
        )
    else:
        scene = generate_synthetic_scene(
            seed=args.seed,
            noise_std=args.noise_std,
            right_gain=args.right_gain,
            right_bias=args.right_bias,
        )
        left = scene.left
        right = scene.right
        camera = scene.camera

    sgm_cfg = SGMConfig(
        max_disparity=args.max_disparity,
        census_window=args.census_window,
        p1=args.p1,
        p2=args.p2,
        num_paths=args.num_paths,
        use_lrc=not args.no_lrc,
        subpixel_refinement=not args.no_subpixel,
        fill_occlusions=not args.no_fill,
        adaptive_p2=args.adaptive_p2,
    )
    uv_cfg = UVDisparityConfig()

    output = run_stereo_obstacle_pipeline(left, right, camera, sgm_cfg, uv_cfg, seed=args.seed)

    disp = output.disparity.disparity
    np.save(out_path / "disparity.npy", disp)
    max_d = float(max(sgm_cfg.max_disparity - 1, 1))
    disp_vis = np.clip((disp / max_d) * 255.0, 0.0, 255.0).astype(np.uint8)
    cv2.imwrite(str(out_path / "disparity_vis.png"), disp_vis)
    if output.ground_mask is not None:
        cv2.imwrite(str(out_path / "ground_mask.png"), output.ground_mask.astype(np.uint8) * 255)
    if output.obstacle_mask is not None:
        cv2.imwrite(str(out_path / "obstacle_mask.png"), output.obstacle_mask.astype(np.uint8) * 255)

    payload = {
        "method": output.disparity.method,
        "camera": asdict(camera),
        "ground_model": asdict(output.ground_model) if output.ground_model else None,
        "obstacles": [asdict(obs) for obs in output.obstacles],
        "timings_ms": output.timings_ms,
    }
    (out_path / "obstacles.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"[stereo-sgm-obstacle run] Detected {len(output.obstacles)} 3D obstacles in "
        f"{output.timings_ms.get('total', 0.0):.1f} ms; outputs saved to {out_path}"
    )
    return 0


def _handle_download(args: argparse.Namespace) -> int:
    if not args.out:
        print(
            "[stereo-sgm-obstacle download] Pass --out <dir> (e.g. --out data/real_stereo) "
            "to download Middlebury 2003 cones and teddy stereo scenes."
        )
        return 0

    manifest = download_middlebury_2003(args.out, force=args.force)
    print(
        f"[stereo-sgm-obstacle download] Verified {manifest['total_files']} files "
        f"({manifest['unique_sha256_count']} unique SHA-256) in {args.out}"
    )
    return 0


def _handle_eval(args: argparse.Namespace) -> int:
    payload = run_ablation_suite(
        data_dir=args.data_dir,
        out_dir=args.out,
        include_real=not args.synthetic_only,
        seed=args.seed,
    )
    print(
        f"[stereo-sgm-obstacle eval] Completed {len(payload['results'])} ablation rows; "
        f"saved JSON/CSV to {args.out}"
    )
    return 0


def _handle_visualize(args: argparse.Namespace) -> int:
    paths = generate_verification_assets(
        results_json_path=args.results,
        out_dir=args.out,
        data_dir=args.data_dir,
        seed=args.seed,
        dpi=args.dpi,
    )
    print(
        f"[stereo-sgm-obstacle visualize] Generated {len(paths)} verification PNGs in {args.out}"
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
        "--out",
        "--output-dir",
        dest="out",
        default="outputs/synth",
        help="Directory to write synthetic stereo pairs and ground-truth files.",
    )
    synth_parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    synth_parser.add_argument("--noise-std", type=float, default=2.0, help="Gaussian noise std.")
    synth_parser.add_argument("--right-gain", type=float, default=1.0, help="Right-view gain.")
    synth_parser.add_argument("--right-bias", type=float, default=0.0, help="Right-view bias.")
    synth_parser.set_defaults(func=_handle_synth)

    default_cam = default_synthetic_scene_camera()
    run_parser = subparsers.add_parser(
        "run",
        help="Run Census + SGM + U/V-Disparity 3D obstacle detection on a stereo pair.",
    )
    run_parser.add_argument("--left", help="Path to rectified left image (omit to run on synthetic scene).")
    run_parser.add_argument("--right", help="Path to rectified right image.")
    run_parser.add_argument(
        "--out",
        "--output-dir",
        dest="out",
        default="outputs/run",
        help="Directory to write disparity, masks, and 3D obstacle JSON.",
    )
    run_parser.add_argument("--max-disparity", type=int, default=64, help="Maximum disparity (px).")
    run_parser.add_argument("--census-window", type=int, choices=[5, 7], default=5, help="Census window size.")
    run_parser.add_argument("--p1", type=float, default=8.0, help="SGM small disparity penalty P1.")
    run_parser.add_argument("--p2", type=float, default=32.0, help="SGM large disparity penalty P2.")
    run_parser.add_argument("--num-paths", type=int, choices=[4, 8], default=8, help="Number of SGM paths.")
    run_parser.add_argument("--no-lrc", action="store_true", help="Disable Left-Right Consistency check.")
    run_parser.add_argument("--no-subpixel", action="store_true", help="Disable parabolic sub-pixel refinement.")
    run_parser.add_argument("--no-fill", action="store_true", help="Disable occlusion filling.")
    run_parser.add_argument("--adaptive-p2", action="store_true", help="Enable gradient-adaptive P2.")
    run_parser.add_argument("--fx", type=float, default=default_cam.fx, help="Focal length fx (px).")
    run_parser.add_argument("--fy", type=float, default=default_cam.fy, help="Focal length fy (px).")
    run_parser.add_argument("--cx", type=float, default=None, help="Principal point cx (px).")
    run_parser.add_argument("--cy", type=float, default=None, help="Principal point cy (px).")
    run_parser.add_argument("--baseline", type=float, default=default_cam.baseline_m, help="Stereo baseline (m).")
    run_parser.add_argument("--seed", type=int, default=42, help="Seed for synthetic fallback / RANSAC.")
    run_parser.add_argument("--noise-std", type=float, default=0.0, help="Synthetic noise std.")
    run_parser.add_argument("--right-gain", type=float, default=1.0, help="Synthetic right-view gain.")
    run_parser.add_argument("--right-bias", type=float, default=0.0, help="Synthetic right-view bias.")
    run_parser.set_defaults(func=_handle_run)

    eval_parser = subparsers.add_parser(
        "eval",
        help="Evaluate ablation suite across synthetic and Middlebury 2003 real stereo scenes.",
    )
    eval_parser.add_argument(
        "--data-dir",
        "--dataset-dir",
        dest="data_dir",
        default=None,
        help="Directory containing Middlebury 2003 scenes (e.g. data/real_stereo).",
    )
    eval_parser.add_argument(
        "--out",
        "--output-dir",
        dest="out",
        default="outputs",
        help="Output directory for ablation_results.json and ablation_results.csv.",
    )
    eval_parser.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Run ablation only on synthetic scenes (skip real datasets).",
    )
    eval_parser.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    eval_parser.set_defaults(func=_handle_eval)

    download_parser = subparsers.add_parser(
        "download",
        help="Download public real-world stereo benchmark samples (Middlebury 2003).",
    )
    download_parser.add_argument(
        "--out",
        "--dest",
        dest="out",
        default=None,
        help="Destination directory for downloaded Middlebury 2003 samples.",
    )
    download_parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    download_parser.set_defaults(func=_handle_download)

    viz_parser = subparsers.add_parser(
        "visualize",
        help="Generate 4 high-DPI verification PNG figures directly from ablation_results.json.",
    )
    viz_parser.add_argument(
        "--data-dir",
        default=None,
        help="Directory containing Middlebury 2003 scenes (e.g. data/real_stereo).",
    )
    viz_parser.add_argument(
        "--results",
        default="docs/results/ablation_results.json",
        help="Path to ablation_results.json.",
    )
    viz_parser.add_argument(
        "--out",
        "--output-dir",
        dest="out",
        default="docs/assets",
        help="Output directory for the 4 verification PNG assets.",
    )
    viz_parser.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    viz_parser.add_argument("--dpi", type=int, default=160, help="Output PNG DPI (>=150).")
    viz_parser.set_defaults(func=_handle_visualize)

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
