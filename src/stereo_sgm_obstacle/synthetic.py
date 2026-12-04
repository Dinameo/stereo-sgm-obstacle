"""Deterministic synthetic rectified stereo scene generator with exact ground truth."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from stereo_sgm_obstacle.types import Obstacle3D, StereoCameraParams


@dataclass(frozen=True)
class SyntheticObstacleSpec:
    """Analytical specification of a vertical 3D box obstacle resting on the ground plane."""

    obstacle_id: int
    center_x_m: float
    front_z_m: float
    width_m: float
    height_m: float
    depth_m: float = 0.45


@dataclass
class SyntheticScene:
    """Complete synthetic rectified stereo scene with exact geometric ground truth."""

    left: NDArray[np.uint8]
    right: NDArray[np.uint8]
    gt_disparity: NDArray[np.float32]
    gt_ground_mask: NDArray[np.bool_]
    gt_obstacle_mask: NDArray[np.bool_]
    gt_occluded_mask: NDArray[np.bool_]
    gt_obstacles: list[Obstacle3D]
    camera: StereoCameraParams
    ground_slope: float
    ground_intercept: float
    seed: int


def default_synthetic_scene_camera() -> StereoCameraParams:
    """Default rectified stereo camera for synthetic scenes (fx=fy=320, B=0.25m, 320x240)."""
    return StereoCameraParams(
        fx=320.0,
        fy=320.0,
        cx=160.0,
        cy=120.0,
        baseline_m=0.25,
        width=320,
        height=240,
        camera_height_m=1.20,
        pitch_rad=0.0,
    )


def default_obstacle_specs() -> list[SyntheticObstacleSpec]:
    """Return 4 well-separated vertical 3D obstacles resting on the ground plane."""
    return [
        SyntheticObstacleSpec(
            obstacle_id=1,
            center_x_m=-1.05,
            front_z_m=3.6,
            width_m=0.48,
            height_m=1.05,
            depth_m=0.40,
        ),
        SyntheticObstacleSpec(
            obstacle_id=2,
            center_x_m=1.25,
            front_z_m=4.2,
            width_m=0.56,
            height_m=1.15,
            depth_m=0.45,
        ),
        SyntheticObstacleSpec(
            obstacle_id=3,
            center_x_m=0.35,
            front_z_m=5.2,
            width_m=0.62,
            height_m=1.30,
            depth_m=0.45,
        ),
        SyntheticObstacleSpec(
            obstacle_id=4,
            center_x_m=-0.50,
            front_z_m=7.2,
            width_m=0.72,
            height_m=1.45,
            depth_m=0.50,
        ),
    ]


def _sample_value_noise_2d(
    grid: NDArray[np.float32],
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> NDArray[np.float32]:
    """Bilinearly sample a 2D texture grid at continuous world coordinates (x, y)."""
    h, w = grid.shape
    u = np.mod(x, float(w))
    v = np.mod(y, float(h))

    u0 = np.floor(u).astype(np.int32)
    v0 = np.floor(v).astype(np.int32)
    u1 = (u0 + 1) % w
    v1 = (v0 + 1) % h

    du = (u - u0).astype(np.float32)
    dv = (v - v0).astype(np.float32)

    c00 = grid[v0, u0]
    c10 = grid[v0, u1]
    c01 = grid[v1, u0]
    c11 = grid[v1, u1]

    top = c00 * (1.0 - du) + c10 * du
    bot = c01 * (1.0 - du) + c11 * du
    return (top * (1.0 - dv) + bot * dv).astype(np.float32)


def _evaluate_multi_octave_texture(
    grids: Sequence[NDArray[np.float32]],
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    base_scale: float,
    mean_intensity: float,
    contrast: float,
) -> NDArray[np.float32]:
    """Evaluate a deterministic, non-repeating 3-octave value-noise texture."""
    val = (
        0.50 * _sample_value_noise_2d(grids[0], x * base_scale, y * base_scale)
        + 0.32 * _sample_value_noise_2d(grids[1], x * (base_scale * 2.7), y * (base_scale * 2.7))
        + 0.18 * _sample_value_noise_2d(grids[2], x * (base_scale * 6.3), y * (base_scale * 6.3))
    )
    return (mean_intensity + contrast * (val - 0.5)).astype(np.float32)


def _render_view(
    camera: StereoCameraParams,
    cam_x_offset_m: float,
    obstacles: Sequence[SyntheticObstacleSpec],
    ground_grids: Sequence[NDArray[np.float32]],
    obstacle_grids: Sequence[Sequence[NDArray[np.float32]]],
    sky_grid: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float64], NDArray[np.bool_], NDArray[np.int32]]:
    """Render one rectified camera view with exact analytical Z-buffer occlusion."""
    h, w = camera.height, camera.width
    uu, vv = np.meshgrid(
        np.arange(w, dtype=np.float64),
        np.arange(h, dtype=np.float64),
    )

    image = np.zeros((h, w), dtype=np.float32)
    depth = np.full((h, w), np.inf, dtype=np.float64)
    ground_mask = np.zeros((h, w), dtype=bool)
    obstacle_id_map = np.zeros((h, w), dtype=np.int32)

    # 1. Sky / far backdrop (Z = inf, disparity = 0)
    sky_tex = _sample_value_noise_2d(sky_grid, uu * 0.15, vv * 0.15)
    sky_grad = (185.0 - 0.35 * vv).astype(np.float32)
    image[:, :] = np.clip(sky_grad + 28.0 * (sky_tex - 0.5), 25.0, 235.0)

    # 2. Flat ground plane at Y = camera_height_m (for rows strictly below horizon cy)
    ground_rows = vv > (camera.cy + 1.0)
    if np.any(ground_rows):
        dv = vv[ground_rows] - camera.cy
        z_g = (camera.fy * camera.camera_height_m) / dv
        x_w = cam_x_offset_m + (uu[ground_rows] - camera.cx) * z_g / camera.fx

        g_tex = _evaluate_multi_octave_texture(
            ground_grids,
            x_w + 50.0,
            z_g + 50.0,
            base_scale=3.2,
            mean_intensity=118.0,
            contrast=115.0,
        )
        # Subtle road lane stripes in world coordinates for extra geometric realism
        lane_mask = (np.abs(np.abs(x_w) - 1.55) < 0.06) & (np.mod(z_g, 2.0) < 1.1)
        g_tex = np.where(lane_mask, np.minimum(g_tex + 45.0, 235.0), g_tex)

        image[ground_rows] = np.clip(g_tex, 15.0, 240.0)
        depth[ground_rows] = z_g
        ground_mask[ground_rows] = True

    # 3. Vertical 3D obstacles rendered with strict Z-buffer (painter's order independent)
    for idx, obs in enumerate(obstacles):
        z_obs = obs.front_z_m
        x_w = cam_x_offset_m + (uu - camera.cx) * z_obs / camera.fx
        y_w = (vv - camera.cy) * z_obs / camera.fy

        y_bottom = camera.camera_height_m
        y_top = camera.camera_height_m - obs.height_m
        x_min = obs.center_x_m - 0.5 * obs.width_m
        x_max = obs.center_x_m + 0.5 * obs.width_m

        inside = (
            (x_w >= x_min)
            & (x_w <= x_max)
            & (y_w >= y_top)
            & (y_w <= y_bottom)
            & (z_obs < depth)
        )
        if not np.any(inside):
            continue

        local_x = x_w[inside] - x_min
        local_y = y_w[inside] - y_top
        obs_tex = _evaluate_multi_octave_texture(
            obstacle_grids[idx],
            local_x + 10.0 * (idx + 1),
            local_y + 10.0 * (idx + 1),
            base_scale=11.0,
            mean_intensity=128.0 + (idx % 2) * 14.0 - 7.0,
            contrast=145.0,
        )
        # Add fine deterministic multi-frequency modulation for crisp local gradients
        fine = 18.0 * np.sin(24.0 * local_x + 17.0 * local_y) * np.cos(19.0 * local_x - 29.0 * local_y)
        image[inside] = np.clip(obs_tex + fine.astype(np.float32), 15.0, 245.0)
        depth[inside] = z_obs
        ground_mask[inside] = False
        obstacle_id_map[inside] = obs.obstacle_id

    return image, depth, ground_mask, obstacle_id_map


def generate_synthetic_scene(
    camera: StereoCameraParams | None = None,
    obstacles: Sequence[SyntheticObstacleSpec] | None = None,
    *,
    seed: int = 42,
    noise_std: float = 0.0,
    right_gain: float = 1.0,
    right_bias: float = 0.0,
) -> SyntheticScene:
    """Generate a deterministic rectified stereo pair with exact ground truth.

    Parameters
    ----------
    camera:
        Rectified stereo camera parameters. Defaults to 320x240, fx=fy=320, B=0.25m.
    obstacles:
        Sequence of 3D box obstacle specs resting on the ground plane.
    seed:
        Random seed controlling texture generation and Gaussian noise.
    noise_std:
        Standard deviation of additive Gaussian noise (in gray levels [0, 255]).
    right_gain:
        Multiplicative radiometric gain applied to the right image (e.g. 1.08 for ablation).
    right_bias:
        Additive radiometric offset applied to the right image (e.g. +8.0 for ablation).
    """
    cam = camera or default_synthetic_scene_camera()
    obs_specs = list(obstacles) if obstacles is not None else default_obstacle_specs()

    rng = np.random.default_rng(seed)
    ground_grids = [rng.random((128, 128), dtype=np.float32) for _ in range(3)]
    obstacle_grids = [
        [rng.random((96, 96), dtype=np.float32) for _ in range(3)]
        for _ in obs_specs
    ]
    sky_grid = rng.random((64, 64), dtype=np.float32)

    left_f, depth_l, gt_ground_mask, obs_id_l = _render_view(
        cam, 0.0, obs_specs, ground_grids, obstacle_grids, sky_grid
    )
    right_f, depth_r, _, _ = _render_view(
        cam, cam.baseline_m, obs_specs, ground_grids, obstacle_grids, sky_grid
    )

    # Exact analytical ground-truth disparity in left view: d = fx * B / Z
    gt_disparity = np.zeros((cam.height, cam.width), dtype=np.float32)
    finite_depth = np.isfinite(depth_l) & (depth_l > 0.0)
    gt_disparity[finite_depth] = (cam.focal_baseline / depth_l[finite_depth]).astype(np.float32)

    # Exact physical occlusion mask: left pixel (u, v) is occluded if u - d < 0
    # or if a closer surface occupies the corresponding right-view pixel.
    uu, vv = np.meshgrid(np.arange(cam.width, dtype=np.int32), np.arange(cam.height, dtype=np.int32))
    u_r = np.rint(uu.astype(np.float32) - gt_disparity).astype(np.int32)
    out_of_bounds = u_r < 0
    u_r_clamped = np.clip(u_r, 0, cam.width - 1)
    depth_r_at_match = depth_r[vv, u_r_clamped]
    gt_occluded_mask = finite_depth & (out_of_bounds | (depth_r_at_match < (depth_l - 1e-3)))

    gt_obstacle_mask = obs_id_l > 0

    # Build ground-truth Obstacle3D list from visible pixels
    gt_obstacles: list[Obstacle3D] = []
    for obs in obs_specs:
        mask = obs_id_l == obs.obstacle_id
        pixel_count = int(np.count_nonzero(mask))
        if pixel_count == 0:
            continue
        ys, xs = np.nonzero(mask)
        bbox_2d = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        mean_disp = float(np.mean(gt_disparity[mask]))
        center_y_m = cam.camera_height_m - 0.5 * obs.height_m
        center_z_m = obs.front_z_m + 0.5 * obs.depth_m
        gt_obstacles.append(
            Obstacle3D(
                obstacle_id=obs.obstacle_id,
                bbox_2d=bbox_2d,
                center_3d=(obs.center_x_m, center_y_m, center_z_m),
                size_3d=(obs.width_m, obs.height_m, obs.depth_m),
                mean_disparity=mean_disp,
                min_depth_m=obs.front_z_m,
                max_depth_m=obs.front_z_m + obs.depth_m,
                pixel_count=pixel_count,
                confidence=1.0,
            )
        )

    # Apply radiometric gain/bias to right image and optional Gaussian noise
    right_f = right_f * float(right_gain) + float(right_bias)
    if noise_std > 0.0:
        left_f = left_f + rng.normal(0.0, noise_std, size=left_f.shape).astype(np.float32)
        right_f = right_f + rng.normal(0.0, noise_std, size=right_f.shape).astype(np.float32)

    left_u8 = np.clip(np.rint(left_f), 0.0, 255.0).astype(np.uint8)
    right_u8 = np.clip(np.rint(right_f), 0.0, 255.0).astype(np.uint8)

    ground_slope = (cam.fx * cam.baseline_m) / (cam.fy * cam.camera_height_m)
    ground_intercept = -ground_slope * cam.cy

    return SyntheticScene(
        left=left_u8,
        right=right_u8,
        gt_disparity=gt_disparity,
        gt_ground_mask=gt_ground_mask,
        gt_obstacle_mask=gt_obstacle_mask,
        gt_occluded_mask=gt_occluded_mask,
        gt_obstacles=gt_obstacles,
        camera=cam,
        ground_slope=ground_slope,
        ground_intercept=ground_intercept,
        seed=seed,
    )


def save_synthetic_scene(scene: SyntheticScene, out_dir: str | Path) -> Path:
    """Save synthetic stereo images, ground-truth arrays, masks, and metadata to disk."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(out_path / "left.png"), scene.left)
    cv2.imwrite(str(out_path / "right.png"), scene.right)
    np.save(out_path / "gt_disparity.npy", scene.gt_disparity)

    max_d = float(max(np.max(scene.gt_disparity), 1.0))
    disp_vis = np.clip((scene.gt_disparity / max_d) * 255.0, 0.0, 255.0).astype(np.uint8)
    cv2.imwrite(str(out_path / "gt_disparity_vis.png"), disp_vis)
    cv2.imwrite(str(out_path / "gt_ground_mask.png"), scene.gt_ground_mask.astype(np.uint8) * 255)
    cv2.imwrite(str(out_path / "gt_obstacle_mask.png"), scene.gt_obstacle_mask.astype(np.uint8) * 255)
    cv2.imwrite(str(out_path / "gt_occluded_mask.png"), scene.gt_occluded_mask.astype(np.uint8) * 255)

    metadata = {
        "seed": scene.seed,
        "camera": asdict(scene.camera),
        "ground_model": {
            "slope": scene.ground_slope,
            "intercept": scene.ground_intercept,
        },
        "gt_obstacles": [asdict(obs) for obs in scene.gt_obstacles],
    }
    (out_path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out_path
