"""End-to-end pure mathematical stereo SGM + U/V-disparity 3D obstacle detection pipeline."""

from __future__ import annotations

import time

import numpy as np
from numpy.typing import NDArray

from stereo_sgm_obstacle.config import default_sgm_config, default_uv_config
from stereo_sgm_obstacle.rectification import triangulate_disparity
from stereo_sgm_obstacle.sgm import compute_sgm_disparity
from stereo_sgm_obstacle.types import (
    PipelineOutput,
    SGMConfig,
    StereoCameraParams,
    UVDisparityConfig,
)
from stereo_sgm_obstacle.uv_disparity import (
    compute_u_disparity,
    compute_v_disparity,
    detect_obstacles_3d,
    fit_ground_plane_v_disparity,
    segment_ground_and_obstacles,
)


def run_stereo_obstacle_pipeline(
    left: NDArray[np.generic],
    right: NDArray[np.generic],
    camera: StereoCameraParams,
    sgm_config: SGMConfig | None = None,
    uv_config: UVDisparityConfig | None = None,
    *,
    seed: int = 42,
) -> PipelineOutput:
    """Run the full Census + SGM + LRC + Subpixel + U/V-Disparity 3D obstacle pipeline."""
    s_cfg = sgm_config or default_sgm_config(real=False)
    u_cfg = uv_config or default_uv_config(real=False)
    timings_ms: dict[str, float] = {}

    t_total = time.perf_counter()

    # 1. Disparity estimation (Census + SGM + LRC + Subpixel + Occlusion Fill)
    disp_result = compute_sgm_disparity(left, right, s_cfg)
    timings_ms["sgm_disparity"] = disp_result.runtime_ms

    # 2. V-Disparity & ground plane modeling (use LRC-valid pixels to avoid occlusion bias)
    t0 = time.perf_counter()
    v_disp = compute_v_disparity(
        disp_result.disparity,
        max_disparity=s_cfg.max_disparity,
        valid_mask=disp_result.valid_mask,
    )
    ground_model = fit_ground_plane_v_disparity(
        v_disp,
        seed=seed,
        min_row_ratio=max(u_cfg.ground_min_row_ratio, 0.4),
        inlier_threshold=u_cfg.ground_inlier_threshold_px,
    )
    timings_ms["v_disparity_ground"] = (time.perf_counter() - t0) * 1000.0

    # 3. Ground vs. Obstacle segmentation
    t0 = time.perf_counter()
    ground_mask, obstacle_mask = segment_ground_and_obstacles(
        disp_result.disparity,
        ground_model,
        valid_mask=None if s_cfg.fill_occlusions else disp_result.valid_mask,
        ground_tol=2.0,
        obstacle_margin=max(u_cfg.ground_margin_disp, 2.5),
    )
    timings_ms["segmentation"] = (time.perf_counter() - t0) * 1000.0

    # 4. 3D Triangulation & U-Disparity obstacle detection (exclude LRC-occluded bridges)
    t0 = time.perf_counter()
    points_3d, depth_map_m, _ = triangulate_disparity(
        disp_result.disparity,
        camera,
        valid_mask=None if s_cfg.fill_occlusions else disp_result.valid_mask,
        min_disparity=1.0,
        min_depth_m=u_cfg.min_depth_m,
        max_depth_m=u_cfg.max_depth_m,
    )
    u_obs_mask = (
        obstacle_mask & disp_result.valid_mask
        if disp_result.valid_mask is not None
        else obstacle_mask
    )
    u_disp = compute_u_disparity(
        disp_result.disparity,
        u_obs_mask,
        max_disparity=s_cfg.max_disparity,
    )
    obstacles = detect_obstacles_3d(
        disp_result.disparity,
        u_obs_mask,
        u_disp,
        camera,
        u_cfg,
        points_3d=points_3d,
    )
    timings_ms["u_disparity_3d"] = (time.perf_counter() - t0) * 1000.0
    timings_ms["total"] = (time.perf_counter() - t_total) * 1000.0

    return PipelineOutput(
        disparity=disp_result,
        v_disparity=v_disp,
        u_disparity=u_disp,
        ground_model=ground_model,
        ground_mask=ground_mask,
        obstacle_mask=obstacle_mask,
        depth_map_m=depth_map_m,
        points_3d=points_3d,
        obstacles=obstacles,
        timings_ms=timings_ms,
    )
