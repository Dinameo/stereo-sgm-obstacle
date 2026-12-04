"""Phase 3 tests: rectification, Census, SGM, LRC, subpixel, U/V-disparity 3D, and pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from stereo_sgm_obstacle.baseline import compute_sad_disparity
from stereo_sgm_obstacle.census import (
    compute_census_block_disparity,
    compute_census_transform,
    compute_hamming_cost_volume,
    derive_right_cost_volume,
)
from stereo_sgm_obstacle.cli import main
from stereo_sgm_obstacle.metrics import evaluate_disparity, evaluate_segmentation
from stereo_sgm_obstacle.pipeline import run_stereo_obstacle_pipeline
from stereo_sgm_obstacle.rectification import rectify_stereo_pair, triangulate_disparity
from stereo_sgm_obstacle.sgm import (
    compute_sgm_disparity,
    fill_occlusions,
    left_right_consistency_check,
    wta_disparity,
)
from stereo_sgm_obstacle.synthetic import generate_synthetic_scene
from stereo_sgm_obstacle.types import SGMConfig, UVDisparityConfig


def test_rectification_and_triangulation_roundtrip() -> None:
    scene = generate_synthetic_scene(seed=42, noise_std=0.0)
    cam = scene.camera

    K = np.array([[cam.fx, 0.0, cam.cx], [0.0, cam.fy, cam.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.zeros(5, dtype=np.float64)
    R = np.eye(3, dtype=np.float64)
    T = np.array([-cam.baseline_m, 0.0, 0.0], dtype=np.float64)

    rect = rectify_stereo_pair(scene.left, scene.right, K, D, K, D, R, T)
    assert rect.left_rect.shape == scene.left.shape
    assert rect.right_rect.shape == scene.right.shape
    assert rect.Q.shape == (4, 4)
    assert rect.camera.baseline_m == pytest.approx(cam.baseline_m, abs=1e-4)

    pts, depth, valid = triangulate_disparity(scene.gt_disparity, cam, min_disparity=1.0)
    assert pts.shape == (cam.height, cam.width, 3)
    assert depth.shape == (cam.height, cam.width)
    # Sky pixels have disparity 0 -> must be excluded by d >= 1.0 guard
    assert not np.any(valid[: int(cam.cy) - 20, :])
    assert np.any(valid & scene.gt_obstacle_mask)

    # Verify exact analytical triangulation Z = fx * B / d on valid ground/obstacle pixels
    check = valid & scene.gt_obstacle_mask
    expected_z = cam.focal_baseline / scene.gt_disparity[check]
    np.testing.assert_allclose(depth[check], expected_z, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("window_size,expected_dtype", [(5, np.uint32), (7, np.uint64)])
def test_census_monotonic_brightness_invariance(window_size: int, expected_dtype: type) -> None:
    rng = np.random.default_rng(7)
    # Keep intensities in [20, 180] so 1.15 * I + 12 never clips
    img = rng.integers(20, 180, size=(64, 80), dtype=np.uint8)
    shifted = np.rint(1.15 * img.astype(np.float32) + 12.0).astype(np.uint8)

    c1 = compute_census_transform(img, window_size=window_size)
    c2 = compute_census_transform(shifted, window_size=window_size)

    assert c1.dtype == expected_dtype
    np.testing.assert_array_equal(c1, c2)


def test_right_cost_volume_reuse_and_census_block() -> None:
    scene = generate_synthetic_scene(seed=42, noise_std=0.0)
    cost_l = compute_hamming_cost_volume(scene.left, scene.right, max_disparity=32, window_size=5)
    cost_r = derive_right_cost_volume(cost_l, max_cost=24)

    assert cost_l.dtype == np.uint8
    assert cost_r.shape == cost_l.shape
    for d in (0, 5, 17, 31):
        np.testing.assert_array_equal(cost_r[:, : cost_l.shape[1] - d, d], cost_l[:, d:, d])

    cb = compute_census_block_disparity(scene.left, scene.right, max_disparity=64, census_window=5, block_window=7)
    assert cb.method == "census_block"
    assert cb.disparity.shape == scene.left.shape


def test_wta_parabolic_subpixel_exactness() -> None:
    d_max = 32
    d_true = 14.32
    ds = np.arange(d_max, dtype=np.float64)[None, None, :]
    cost = 5.0 * (ds - d_true) ** 2 + 3.0
    cost_vol = np.broadcast_to(cost, (8, 10, d_max)).copy()

    disp = wta_disparity(cost_vol, subpixel=True)
    np.testing.assert_allclose(disp, d_true, atol=1e-4)


def test_lrc_and_occlusion_fill() -> None:
    dl = np.full((12, 24), 5.0, dtype=np.float32)
    dr = np.full((12, 24), 5.0, dtype=np.float32)
    # Inject a corrupted occluded strip in left disparity
    dl[:, 10:13] = 15.0

    valid, occ = left_right_consistency_check(dl, dr, max_diff=1.0)
    assert np.all(occ[:, 10:13])
    assert np.all(valid[:, 13:])

    filled = fill_occlusions(dl, valid, median_filter_size=3)
    np.testing.assert_allclose(filled[:, 10:13], 5.0, atol=1e-4)


def test_sgm_outperforms_sad_under_radiometric_shift() -> None:
    scene = generate_synthetic_scene(seed=42, noise_std=1.0, right_gain=1.10, right_bias=10.0)
    eval_mask = (scene.gt_ground_mask | scene.gt_obstacle_mask) & (~scene.gt_occluded_mask)

    sad_res = compute_sad_disparity(scene.left, scene.right, max_disparity=64, window_size=7)
    sgm_4p = compute_sgm_disparity(
        scene.left,
        scene.right,
        SGMConfig(max_disparity=64, census_window=5, p1=8.0, p2=32.0, num_paths=4),
    )
    sgm_8p = compute_sgm_disparity(
        scene.left,
        scene.right,
        SGMConfig(max_disparity=64, census_window=5, p1=8.0, p2=32.0, num_paths=8, adaptive_p2=True),
    )

    m_sad = evaluate_disparity(sad_res.disparity, scene.gt_disparity, eval_mask & sad_res.valid_mask)
    m_4p = evaluate_disparity(sgm_4p.disparity, scene.gt_disparity, eval_mask)
    m_8p = evaluate_disparity(sgm_8p.disparity, scene.gt_disparity, eval_mask)

    assert m_4p["mae"] < m_sad["mae"] * 0.4
    assert m_8p["mae"] < m_sad["mae"] * 0.4
    assert m_8p["mae"] < 0.8
    assert m_8p["bad_2"] < 5.0


def test_full_pipeline_ground_fit_segmentation_and_3d_obstacles() -> None:
    scene = generate_synthetic_scene(seed=42, noise_std=1.0, right_gain=1.08, right_bias=8.0)
    sgm_cfg = SGMConfig(max_disparity=64, census_window=5, p1=8.0, p2=32.0, num_paths=8)
    uv_cfg = UVDisparityConfig()

    out = run_stereo_obstacle_pipeline(scene.left, scene.right, scene.camera, sgm_cfg, uv_cfg, seed=42)

    assert out.ground_model is not None and out.ground_model.valid
    assert out.ground_model.slope == pytest.approx(scene.ground_slope, abs=0.03)
    assert out.ground_model.intercept == pytest.approx(scene.ground_intercept, abs=4.0)

    assert out.ground_mask is not None
    assert out.obstacle_mask is not None
    ground_seg = evaluate_segmentation(out.ground_mask, scene.gt_ground_mask)
    obs_seg = evaluate_segmentation(out.obstacle_mask, scene.gt_obstacle_mask)

    assert ground_seg["f1"] > 0.85
    assert obs_seg["f1"] > 0.80
    assert obs_seg["iou"] > 0.70

    # Verify all 4 synthetic 3D obstacles are detected and accurately localized in (X, Z)
    assert len(out.obstacles) == len(scene.gt_obstacles)
    for gt_obs in scene.gt_obstacles:
        best_match = min(
            out.obstacles,
            key=lambda det: abs(det.center_3d[0] - gt_obs.center_3d[0])
            + abs(det.center_3d[2] - gt_obs.min_depth_m),
        )
        assert abs(best_match.center_3d[0] - gt_obs.center_3d[0]) < 0.35
        assert abs(best_match.center_3d[2] - gt_obs.min_depth_m) < 0.55


def test_cli_run_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "run_out"
    code = main(["run", "--out", str(out_dir), "--num-paths", "4"])
    captured = capsys.readouterr()

    assert code == 0
    assert "run" in captured.out
    assert (out_dir / "disparity.npy").is_file()
    assert (out_dir / "disparity_vis.png").is_file()
    assert (out_dir / "ground_mask.png").is_file()
    assert (out_dir / "obstacle_mask.png").is_file()

    payload = json.loads((out_dir / "obstacles.json").read_text(encoding="utf-8"))
    assert payload["ground_model"]["valid"] is True
    assert len(payload["obstacles"]) >= 3
