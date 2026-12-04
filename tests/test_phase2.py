"""Phase 2 tests: synthetic stereo generator, SAD/SSD baseline, metrics, and CLI synth."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from stereo_sgm_obstacle.baseline import compute_sad_disparity, compute_ssd_disparity
from stereo_sgm_obstacle.cli import main
from stereo_sgm_obstacle.metrics import evaluate_disparity, evaluate_segmentation
from stereo_sgm_obstacle.synthetic import generate_synthetic_scene


def test_synthetic_scene_determinism_and_geometry() -> None:
    scene_a = generate_synthetic_scene(seed=42, noise_std=1.5)
    scene_b = generate_synthetic_scene(seed=42, noise_std=1.5)

    assert scene_a.left.shape == (240, 320)
    assert scene_a.right.shape == (240, 320)
    assert scene_a.left.dtype == np.uint8
    assert scene_a.right.dtype == np.uint8
    assert scene_a.gt_disparity.dtype == np.float32
    assert scene_a.gt_ground_mask.dtype == bool
    assert scene_a.gt_obstacle_mask.dtype == bool

    np.testing.assert_array_equal(scene_a.left, scene_b.left)
    np.testing.assert_array_equal(scene_a.right, scene_b.right)
    np.testing.assert_array_equal(scene_a.gt_disparity, scene_b.gt_disparity)
    np.testing.assert_array_equal(scene_a.gt_ground_mask, scene_b.gt_ground_mask)
    np.testing.assert_array_equal(scene_a.gt_obstacle_mask, scene_b.gt_obstacle_mask)
    assert scene_a.gt_obstacles == scene_b.gt_obstacles

    # Ground and obstacle masks must be strictly disjoint and non-empty
    assert np.any(scene_a.gt_ground_mask)
    assert np.any(scene_a.gt_obstacle_mask)
    assert not np.any(scene_a.gt_ground_mask & scene_a.gt_obstacle_mask)
    assert np.any(scene_a.gt_occluded_mask)
    assert len(scene_a.gt_obstacles) >= 3

    # Ground disparity must increase strictly monotonically with image row v (slope > 0)
    assert scene_a.ground_slope > 0.0
    row_means: list[float] = []
    for v in range(int(scene_a.camera.cy) + 5, scene_a.camera.height):
        g_row = scene_a.gt_ground_mask[v]
        if np.any(g_row):
            row_means.append(float(np.mean(scene_a.gt_disparity[v, g_row])))
    assert len(row_means) > 50
    diffs = np.diff(row_means)
    assert np.all(diffs > 0.0), "Ground disparity must increase monotonically with row v."


def test_sad_and_ssd_baseline_accuracy_on_clean_scene() -> None:
    scene = generate_synthetic_scene(seed=42, noise_std=0.0)
    eval_mask = (
        (scene.gt_ground_mask | scene.gt_obstacle_mask)
        & (~scene.gt_occluded_mask)
    )

    sad_res = compute_sad_disparity(scene.left, scene.right, max_disparity=64, window_size=7)
    ssd_res = compute_ssd_disparity(scene.left, scene.right, max_disparity=64, window_size=7)

    assert sad_res.method == "sad"
    assert ssd_res.method == "ssd"
    assert sad_res.disparity.dtype == np.float32
    assert ssd_res.disparity.dtype == np.float32
    assert sad_res.valid_mask is not None
    assert ssd_res.valid_mask is not None
    assert 0.0 < sad_res.runtime_ms < 5000.0
    assert 0.0 < ssd_res.runtime_ms < 5000.0

    sad_metrics = evaluate_disparity(sad_res.disparity, scene.gt_disparity, eval_mask & sad_res.valid_mask)
    ssd_metrics = evaluate_disparity(ssd_res.disparity, scene.gt_disparity, eval_mask & ssd_res.valid_mask)

    assert sad_metrics["valid_ratio"] == pytest.approx(1.0)
    assert ssd_metrics["valid_ratio"] == pytest.approx(1.0)
    assert sad_metrics["mae"] < 1.5
    assert ssd_metrics["mae"] < 1.5
    assert sad_metrics["bad_3"] < 10.0
    assert ssd_metrics["bad_3"] < 10.0


def test_sad_and_ssd_sensitivity_to_radiometric_shift() -> None:
    clean_scene = generate_synthetic_scene(seed=42, noise_std=0.0, right_gain=1.0, right_bias=0.0)
    shifted_scene = generate_synthetic_scene(seed=42, noise_std=0.0, right_gain=1.12, right_bias=14.0)
    eval_mask = (clean_scene.gt_ground_mask | clean_scene.gt_obstacle_mask) & (~clean_scene.gt_occluded_mask)

    sad_clean = compute_sad_disparity(clean_scene.left, clean_scene.right, max_disparity=64, window_size=7)
    sad_shift = compute_sad_disparity(shifted_scene.left, shifted_scene.right, max_disparity=64, window_size=7)

    m_clean = evaluate_disparity(sad_clean.disparity, clean_scene.gt_disparity, eval_mask & sad_clean.valid_mask)
    m_shift = evaluate_disparity(sad_shift.disparity, shifted_scene.gt_disparity, eval_mask & sad_shift.valid_mask)

    assert m_shift["mae"] > m_clean["mae"]
    assert m_shift["bad_2"] > m_clean["bad_2"]


def test_metrics_disparity_and_edge_cases() -> None:
    gt = np.array([[10.0, 20.0], [30.0, 0.0]], dtype=np.float32)
    pred = np.array([[10.5, 22.0], [34.0, 5.0]], dtype=np.float32)
    # Valid GT pixels are (0,0)=10, (0,1)=20, (1,0)=30 -> errors: 0.5, 2.0, 4.0
    m = evaluate_disparity(pred, gt)
    assert m["valid_ratio"] == pytest.approx(1.0)
    assert m["mae"] == pytest.approx((0.5 + 2.0 + 4.0) / 3.0)
    assert m["rmse"] == pytest.approx(np.sqrt((0.25 + 4.0 + 16.0) / 3.0))
    assert m["bad_1"] == pytest.approx(200.0 / 3.0)
    assert m["bad_2"] == pytest.approx(100.0 / 3.0)
    assert m["bad_3"] == pytest.approx(100.0 / 3.0)

    # Empty valid set edge case
    empty = evaluate_disparity(pred, np.zeros_like(gt))
    assert np.isnan(empty["mae"])
    assert empty["valid_ratio"] == 0.0

    # Partial NaN predictions reduce valid_ratio
    pred_nan = pred.copy()
    pred_nan[0, 0] = np.nan
    m_nan = evaluate_disparity(pred_nan, gt)
    assert m_nan["valid_ratio"] == pytest.approx(2.0 / 3.0)

    with pytest.raises(ValueError):
        evaluate_disparity(np.zeros((2, 2), dtype=np.float32), np.zeros((3, 3), dtype=np.float32))


def test_metrics_segmentation_and_edge_cases() -> None:
    gt = np.array([[True, True], [False, False]], dtype=bool)
    pred = np.array([[True, False], [True, False]], dtype=bool)
    # tp=1, fp=1, fn=1 -> iou=1/3, prec=0.5, rec=0.5, f1=0.5
    m = evaluate_segmentation(pred, gt)
    assert m["iou"] == pytest.approx(1.0 / 3.0)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)

    # Both empty -> perfect 1.0
    both_empty = evaluate_segmentation(np.zeros((2, 2), dtype=bool), np.zeros((2, 2), dtype=bool))
    assert both_empty == {"iou": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}

    # One empty -> 0.0
    one_empty = evaluate_segmentation(np.zeros((2, 2), dtype=bool), gt)
    assert one_empty == {"iou": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    with pytest.raises(ValueError):
        evaluate_segmentation(np.zeros((2, 2), dtype=bool), np.zeros((2, 3), dtype=bool))


def test_cli_synth_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "synth_out"
    code = main(
        [
            "synth",
            "--out",
            str(out_dir),
            "--seed",
            "42",
            "--noise-std",
            "2.0",
            "--right-gain",
            "1.05",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "synth" in captured.out

    assert (out_dir / "left.png").is_file()
    assert (out_dir / "right.png").is_file()
    assert (out_dir / "gt_disparity.npy").is_file()
    assert (out_dir / "gt_ground_mask.png").is_file()
    assert (out_dir / "gt_obstacle_mask.png").is_file()
    meta_file = out_dir / "metadata.json"
    assert meta_file.is_file()

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta["seed"] == 42
    assert len(meta["gt_obstacles"]) >= 3
