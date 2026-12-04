"""Quantitative ablation evaluation suite across synthetic and real Middlebury 2003 scenes."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from stereo_sgm_obstacle.baseline import compute_sad_disparity
from stereo_sgm_obstacle.census import compute_census_block_disparity
from stereo_sgm_obstacle.datasets import load_middlebury_2003_scene
from stereo_sgm_obstacle.metrics import evaluate_disparity, evaluate_segmentation
from stereo_sgm_obstacle.pipeline import run_stereo_obstacle_pipeline
from stereo_sgm_obstacle.sgm import compute_sgm_disparity
from stereo_sgm_obstacle.synthetic import SyntheticScene, generate_synthetic_scene
from stereo_sgm_obstacle.types import SGMConfig, UVDisparityConfig

CSV_COLUMNS: tuple[str, ...] = (
    "scene",
    "method",
    "mae_px",
    "rmse_px",
    "bad_1_pct",
    "bad_2_pct",
    "bad_3_pct",
    "ground_iou",
    "ground_f1",
    "obstacle_iou",
    "obstacle_f1",
    "detected_obstacles",
    "runtime_ms",
)


@dataclass(frozen=True)
class AblationRow:
    """One quantitative evaluation row for a (scene, method) pair."""

    scene: str
    method: str
    mae_px: float
    rmse_px: float
    bad_1_pct: float
    bad_2_pct: float
    bad_3_pct: float
    ground_iou: float | None
    ground_f1: float | None
    obstacle_iou: float | None
    obstacle_f1: float | None
    detected_obstacles: int | None
    runtime_ms: float


def _round_opt(val: float | None, digits: int = 4) -> float | None:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), digits)


def _evaluate_synthetic_scene(scene_name: str, scene: SyntheticScene, seed: int) -> list[AblationRow]:
    eval_mask = (scene.gt_ground_mask | scene.gt_obstacle_mask) & (~scene.gt_occluded_mask)
    rows: list[AblationRow] = []

    # 1. SAD Baseline
    sad_res = compute_sad_disparity(scene.left, scene.right, max_disparity=64, window_size=7)
    m_sad = evaluate_disparity(sad_res.disparity, scene.gt_disparity, eval_mask)
    rows.append(
        AblationRow(
            scene=scene_name,
            method="SAD Baseline",
            mae_px=round(m_sad["mae"], 4),
            rmse_px=round(m_sad["rmse"], 4),
            bad_1_pct=round(m_sad["bad_1"], 3),
            bad_2_pct=round(m_sad["bad_2"], 3),
            bad_3_pct=round(m_sad["bad_3"], 3),
            ground_iou=None,
            ground_f1=None,
            obstacle_iou=None,
            obstacle_f1=None,
            detected_obstacles=None,
            runtime_ms=round(sad_res.runtime_ms, 2),
        )
    )

    # 2. Census Block
    cb_res = compute_census_block_disparity(
        scene.left, scene.right, max_disparity=64, census_window=5, block_window=7
    )
    m_cb = evaluate_disparity(cb_res.disparity, scene.gt_disparity, eval_mask)
    rows.append(
        AblationRow(
            scene=scene_name,
            method="Census Block",
            mae_px=round(m_cb["mae"], 4),
            rmse_px=round(m_cb["rmse"], 4),
            bad_1_pct=round(m_cb["bad_1"], 3),
            bad_2_pct=round(m_cb["bad_2"], 3),
            bad_3_pct=round(m_cb["bad_3"], 3),
            ground_iou=None,
            ground_f1=None,
            obstacle_iou=None,
            obstacle_f1=None,
            detected_obstacles=None,
            runtime_ms=round(cb_res.runtime_ms, 2),
        )
    )

    # 3. Census + SGM (8-path, no LRC, no subpixel)
    sgm_raw_cfg = SGMConfig(
        max_disparity=64,
        census_window=5,
        p1=8.0,
        p2=32.0,
        num_paths=8,
        use_lrc=False,
        subpixel_refinement=False,
        fill_occlusions=False,
    )
    sgm_raw = compute_sgm_disparity(scene.left, scene.right, sgm_raw_cfg)
    m_raw = evaluate_disparity(sgm_raw.disparity, scene.gt_disparity, eval_mask)
    rows.append(
        AblationRow(
            scene=scene_name,
            method="Census + SGM",
            mae_px=round(m_raw["mae"], 4),
            rmse_px=round(m_raw["rmse"], 4),
            bad_1_pct=round(m_raw["bad_1"], 3),
            bad_2_pct=round(m_raw["bad_2"], 3),
            bad_3_pct=round(m_raw["bad_3"], 3),
            ground_iou=None,
            ground_f1=None,
            obstacle_iou=None,
            obstacle_f1=None,
            detected_obstacles=None,
            runtime_ms=round(sgm_raw.runtime_ms, 2),
        )
    )

    # 4. Full pipeline: Census + SGM + LRC + Subpixel + UV-Disparity
    full_cfg = SGMConfig(
        max_disparity=64,
        census_window=5,
        p1=8.0,
        p2=32.0,
        num_paths=8,
        use_lrc=True,
        subpixel_refinement=True,
        fill_occlusions=True,
    )
    out = run_stereo_obstacle_pipeline(
        scene.left, scene.right, scene.camera, full_cfg, UVDisparityConfig(), seed=seed
    )
    m_full = evaluate_disparity(out.disparity.disparity, scene.gt_disparity, eval_mask)
    g_seg = evaluate_segmentation(out.ground_mask, scene.gt_ground_mask) if out.ground_mask is not None else {}
    o_seg = evaluate_segmentation(out.obstacle_mask, scene.gt_obstacle_mask) if out.obstacle_mask is not None else {}

    rows.append(
        AblationRow(
            scene=scene_name,
            method="Census + SGM + LRC + Subpixel + UV-Disparity",
            mae_px=round(m_full["mae"], 4),
            rmse_px=round(m_full["rmse"], 4),
            bad_1_pct=round(m_full["bad_1"], 3),
            bad_2_pct=round(m_full["bad_2"], 3),
            bad_3_pct=round(m_full["bad_3"], 3),
            ground_iou=_round_opt(g_seg.get("iou")),
            ground_f1=_round_opt(g_seg.get("f1")),
            obstacle_iou=_round_opt(o_seg.get("iou")),
            obstacle_f1=_round_opt(o_seg.get("f1")),
            detected_obstacles=len(out.obstacles),
            runtime_ms=round(out.timings_ms.get("total", out.disparity.runtime_ms), 2),
        )
    )

    return rows


def _evaluate_middlebury_scene(data_dir: Path, scene_key: str) -> list[AblationRow]:
    scene = load_middlebury_2003_scene(data_dir, scene_key)
    rows: list[AblationRow] = []

    # 1. SAD Baseline
    sad_res = compute_sad_disparity(
        scene.left, scene.right, max_disparity=scene.max_disparity, window_size=7
    )
    m_sad = evaluate_disparity(sad_res.disparity, scene.gt_disparity, scene.valid_mask)
    rows.append(
        AblationRow(
            scene=scene.name,
            method="SAD Baseline",
            mae_px=round(m_sad["mae"], 4),
            rmse_px=round(m_sad["rmse"], 4),
            bad_1_pct=round(m_sad["bad_1"], 3),
            bad_2_pct=round(m_sad["bad_2"], 3),
            bad_3_pct=round(m_sad["bad_3"], 3),
            ground_iou=None,
            ground_f1=None,
            obstacle_iou=None,
            obstacle_f1=None,
            detected_obstacles=None,
            runtime_ms=round(sad_res.runtime_ms, 2),
        )
    )

    # 2. Census Block
    cb_res = compute_census_block_disparity(
        scene.left,
        scene.right,
        max_disparity=scene.max_disparity,
        census_window=5,
        block_window=7,
    )
    m_cb = evaluate_disparity(cb_res.disparity, scene.gt_disparity, scene.valid_mask)
    rows.append(
        AblationRow(
            scene=scene.name,
            method="Census Block",
            mae_px=round(m_cb["mae"], 4),
            rmse_px=round(m_cb["rmse"], 4),
            bad_1_pct=round(m_cb["bad_1"], 3),
            bad_2_pct=round(m_cb["bad_2"], 3),
            bad_3_pct=round(m_cb["bad_3"], 3),
            ground_iou=None,
            ground_f1=None,
            obstacle_iou=None,
            obstacle_f1=None,
            detected_obstacles=None,
            runtime_ms=round(cb_res.runtime_ms, 2),
        )
    )

    # 3. Census + SGM (8-path, no LRC, no subpixel)
    sgm_raw = compute_sgm_disparity(
        scene.left,
        scene.right,
        SGMConfig(
            max_disparity=scene.max_disparity,
            census_window=5,
            p1=8.0,
            p2=32.0,
            num_paths=8,
            use_lrc=False,
            subpixel_refinement=False,
            fill_occlusions=False,
        ),
    )
    m_raw = evaluate_disparity(sgm_raw.disparity, scene.gt_disparity, scene.valid_mask)
    rows.append(
        AblationRow(
            scene=scene.name,
            method="Census + SGM",
            mae_px=round(m_raw["mae"], 4),
            rmse_px=round(m_raw["rmse"], 4),
            bad_1_pct=round(m_raw["bad_1"], 3),
            bad_2_pct=round(m_raw["bad_2"], 3),
            bad_3_pct=round(m_raw["bad_3"], 3),
            ground_iou=None,
            ground_f1=None,
            obstacle_iou=None,
            obstacle_f1=None,
            detected_obstacles=None,
            runtime_ms=round(sgm_raw.runtime_ms, 2),
        )
    )

    # 4. Census + SGM + LRC + Subpixel + UV-Disparity (disparity evaluation on Middlebury)
    sgm_full = compute_sgm_disparity(
        scene.left,
        scene.right,
        SGMConfig(
            max_disparity=scene.max_disparity,
            census_window=5,
            p1=8.0,
            p2=32.0,
            num_paths=8,
            use_lrc=True,
            subpixel_refinement=True,
            fill_occlusions=True,
        ),
    )
    m_full = evaluate_disparity(sgm_full.disparity, scene.gt_disparity, scene.valid_mask)
    rows.append(
        AblationRow(
            scene=scene.name,
            method="Census + SGM + LRC + Subpixel + UV-Disparity",
            mae_px=round(m_full["mae"], 4),
            rmse_px=round(m_full["rmse"], 4),
            bad_1_pct=round(m_full["bad_1"], 3),
            bad_2_pct=round(m_full["bad_2"], 3),
            bad_3_pct=round(m_full["bad_3"], 3),
            ground_iou=None,
            ground_f1=None,
            obstacle_iou=None,
            obstacle_f1=None,
            detected_obstacles=None,
            runtime_ms=round(sgm_full.runtime_ms, 2),
        )
    )

    return rows


def save_ablation_results(payload: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    """Write ablation_results.json and ablation_results.csv into out_dir."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    json_path = out_path / "ablation_results.json"
    csv_path = out_path / "ablation_results.csv"

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rows: list[dict[str, Any]] = payload.get("results", [])
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            formatted = {col: ("" if row.get(col) is None else row.get(col)) for col in CSV_COLUMNS}
            writer.writerow(formatted)

    return json_path, csv_path


def run_ablation_suite(
    data_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    *,
    include_real: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the 4-method ablation suite on synthetic scenes and (if available) Middlebury 2003."""
    rows: list[AblationRow] = []

    # 1. Synthetic clean
    synth_clean = generate_synthetic_scene(seed=seed, noise_std=0.0, right_gain=1.0, right_bias=0.0)
    rows.extend(_evaluate_synthetic_scene("synthetic_clean", synth_clean, seed=seed))

    # 2. Synthetic illumination shift
    synth_shift = generate_synthetic_scene(seed=seed, noise_std=1.0, right_gain=1.10, right_bias=10.0)
    rows.extend(_evaluate_synthetic_scene("synthetic_illum_shift", synth_shift, seed=seed))

    dataset_manifest: dict[str, Any] | None = None
    if include_real and data_dir is not None:
        d_path = Path(data_dir)
        manifest_path = d_path / "manifest.json"
        if manifest_path.is_file():
            dataset_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for scene_key in ("cones", "teddy"):
            if (d_path / scene_key / "im2.png").is_file():
                rows.extend(_evaluate_middlebury_scene(d_path, scene_key))

    payload: dict[str, Any] = {
        "seed": seed,
        "methods": [
            "SAD Baseline",
            "Census Block",
            "Census + SGM",
            "Census + SGM + LRC + Subpixel + UV-Disparity",
        ],
        "dataset_manifest": dataset_manifest,
        "results": [asdict(r) for r in rows],
    }

    if out_dir is not None:
        save_ablation_results(payload, out_dir)

    return payload
