"""U/V-Disparity ground plane estimation (Weighted RANSAC + WLS) and 3D obstacle extraction."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from stereo_sgm_obstacle.rectification import triangulate_disparity
from stereo_sgm_obstacle.types import (
    GroundPlaneModel,
    Obstacle3D,
    StereoCameraParams,
    UVDisparityConfig,
)


def compute_v_disparity(
    disparity: NDArray[np.floating],
    max_disparity: int,
    valid_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.int32]:
    """Compute V-disparity histogram of shape (H, max_disparity) in int32."""
    disp = np.asarray(disparity, dtype=np.float32)
    if disp.ndim != 2:
        raise ValueError(f"Expected 2D disparity map, got shape {disp.shape}.")
    if max_disparity <= 1:
        raise ValueError("max_disparity must be > 1.")

    h, w = disp.shape
    v_disp = np.zeros((h, max_disparity), dtype=np.int32)

    d_bin = np.rint(disp).astype(np.int32)
    mask = np.isfinite(disp) & (d_bin >= 1) & (d_bin < max_disparity)
    if valid_mask is not None:
        mask = mask & np.asarray(valid_mask, dtype=bool)

    ys, xs = np.nonzero(mask)
    if ys.size > 0:
        np.add.at(v_disp, (ys, d_bin[ys, xs]), 1)
    return v_disp


def _weighted_linear_fit(
    v: NDArray[np.float64],
    d: NDArray[np.float64],
    w: NDArray[np.float64],
) -> tuple[float, float] | None:
    """Closed-form Weighted Least Squares fit for d = a * v + b."""
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return None
    v_mean = float(np.sum(w * v) / w_sum)
    d_mean = float(np.sum(w * d) / w_sum)
    dv = v - v_mean
    denom = float(np.sum(w * dv * dv))
    if denom < 1e-12:
        return None
    slope = float(np.sum(w * dv * (d - d_mean)) / denom)
    intercept = d_mean - slope * v_mean
    return slope, intercept


def fit_ground_plane_v_disparity(
    v_disp: NDArray[np.integer],
    *,
    seed: int = 42,
    min_row_ratio: float = 0.4,
    max_horizon_ratio: float = 0.7,
    inlier_threshold: float = 1.5,
    num_iterations: int = 400,
    min_bin_count: int = 3,
) -> GroundPlaneModel:
    """Fit linear ground profile d_ground(v) = a * v + b using Weighted RANSAC + WLS refit."""
    v_arr = np.asarray(v_disp, dtype=np.int32)
    if v_arr.ndim != 2:
        raise ValueError(f"Expected 2D V-disparity array (H, D), got shape {v_arr.shape}.")

    h, d_max = v_arr.shape
    v_start = int(np.floor(min_row_ratio * h))
    max_horizon = max_horizon_ratio * float(h)

    sub = v_arr[v_start:, 1:]
    ys_rel, ds_rel = np.nonzero(sub >= min_bin_count)
    if ys_rel.size < 2:
        return GroundPlaneModel(slope=0.0, intercept=0.0, inlier_ratio=0.0, residual_px=0.0, valid=False)

    vs = (ys_rel + v_start).astype(np.float64)
    ds = (ds_rel + 1).astype(np.float64)
    ws = sub[ys_rel, ds_rel].astype(np.float64)
    total_weight = float(np.sum(ws))
    probs = ws / total_weight

    rng = np.random.default_rng(seed)
    n_pts = vs.size
    best_score = -1.0
    best_model: tuple[float, float] | None = None

    for _ in range(num_iterations):
        idx = rng.choice(n_pts, size=2, replace=False, p=probs)
        v1, v2 = vs[idx[0]], vs[idx[1]]
        if abs(v2 - v1) < 2.0:
            continue
        d1, d2 = ds[idx[0]], ds[idx[1]]
        a = (d2 - d1) / (v2 - v1)
        if a <= 1e-4:
            continue
        b = d1 - a * v1
        horizon = -b / a
        if horizon >= max_horizon:
            continue

        residuals = np.abs(ds - (a * vs + b))
        score = float(np.sum(ws[residuals <= inlier_threshold]))
        if score > best_score:
            best_score = score
            best_model = (float(a), float(b))

    if best_model is None:
        return GroundPlaneModel(slope=0.0, intercept=0.0, inlier_ratio=0.0, residual_px=0.0, valid=False)

    a_best, b_best = best_model
    inliers = np.abs(ds - (a_best * vs + b_best)) <= inlier_threshold

    refit = _weighted_linear_fit(vs[inliers], ds[inliers], ws[inliers])
    if refit is not None:
        a_ref, b_ref = refit
        if a_ref > 1e-4 and (-b_ref / a_ref) < max_horizon:
            a_best, b_best = a_ref, b_ref
            inliers = np.abs(ds - (a_best * vs + b_best)) <= inlier_threshold

    inlier_w = float(np.sum(ws[inliers]))
    inlier_ratio = float(inlier_w / total_weight) if total_weight > 0.0 else 0.0
    if inlier_w > 0.0:
        res_inliers = np.abs(ds[inliers] - (a_best * vs[inliers] + b_best))
        residual_px = float(np.sum(ws[inliers] * res_inliers) / inlier_w)
    else:
        residual_px = 0.0

    return GroundPlaneModel(
        slope=float(a_best),
        intercept=float(b_best),
        inlier_ratio=inlier_ratio,
        residual_px=residual_px,
        valid=True,
    )


def segment_ground_and_obstacles(
    disparity: NDArray[np.floating],
    ground_model: GroundPlaneModel,
    valid_mask: NDArray[np.bool_] | None = None,
    *,
    ground_tol: float = 2.0,
    obstacle_margin: float = 2.5,
    min_disparity: float = 1.0,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Classify pixels into ground_mask and obstacle_mask using the V-disparity ground model."""
    disp = np.asarray(disparity, dtype=np.float32)
    if disp.ndim != 2:
        raise ValueError(f"Expected 2D disparity map, got shape {disp.shape}.")

    h, w = disp.shape
    valid = np.isfinite(disp) & (disp >= float(min_disparity))
    if valid_mask is not None:
        valid = valid & np.asarray(valid_mask, dtype=bool)

    if not ground_model.valid:
        return np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=bool)

    v_coords = np.arange(h, dtype=np.float32)[:, None]
    d_ground = ground_model.slope * v_coords + ground_model.intercept
    d_ground_clamped = np.maximum(d_ground, 0.0)

    obstacle_mask = valid & (disp > (d_ground_clamped + float(obstacle_margin)))
    ground_mask = valid & (d_ground > 0.0) & (np.abs(disp - d_ground) <= float(ground_tol)) & (~obstacle_mask)

    return ground_mask, obstacle_mask


def compute_u_disparity(
    disparity: NDArray[np.floating],
    obstacle_mask: NDArray[np.bool_],
    max_disparity: int,
) -> NDArray[np.int32]:
    """Compute U-disparity histogram of shape (max_disparity, W) over obstacle pixels."""
    disp = np.asarray(disparity, dtype=np.float32)
    obs = np.asarray(obstacle_mask, dtype=bool)
    if disp.shape != obs.shape:
        raise ValueError(f"disparity and obstacle_mask shapes must match, got {disp.shape} vs {obs.shape}.")

    _, w = disp.shape
    u_disp = np.zeros((max_disparity, w), dtype=np.int32)

    d_bin = np.rint(disp).astype(np.int32)
    mask = obs & np.isfinite(disp) & (d_bin >= 1) & (d_bin < max_disparity)
    ys, xs = np.nonzero(mask)
    if ys.size > 0:
        np.add.at(u_disp, (d_bin[ys, xs], xs), 1)
    return u_disp


def detect_obstacles_3d(
    disparity: NDArray[np.floating],
    obstacle_mask: NDArray[np.bool_],
    u_disp: NDArray[np.integer],
    camera: StereoCameraParams,
    config: UVDisparityConfig | None = None,
    *,
    points_3d: NDArray[np.float32] | None = None,
    min_component_area: int = 15,
) -> list[Obstacle3D]:
    """Extract 3D obstacle clusters from U-disparity connected components and triangulated points."""
    cfg = config or UVDisparityConfig()
    disp = np.asarray(disparity, dtype=np.float32)
    obs_mask = np.asarray(obstacle_mask, dtype=bool)
    u_arr = np.asarray(u_disp, dtype=np.int32)
    d_max, w = u_arr.shape
    h = disp.shape[0]

    tau_u = max(5, int(np.floor(0.03 * h)))
    u_bin = (u_arr >= tau_u).astype(np.uint8) * 255

    # Morphological closing with 3 (disparity) x 5 (column) structuring element
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    u_closed = cv2.morphologyEx(u_bin, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(u_closed, connectivity=8)
    if num_labels <= 1:
        return []

    if points_3d is None:
        pts_3d, _, valid_3d = triangulate_disparity(
            disp,
            camera,
            valid_mask=obs_mask,
            min_disparity=1.0,
            min_depth_m=cfg.min_depth_m,
            max_depth_m=cfg.max_depth_m,
        )
    else:
        pts_3d = points_3d
        valid_3d = obs_mask & np.isfinite(pts_3d[:, :, 2]) & (pts_3d[:, :, 2] >= cfg.min_depth_m) & (pts_3d[:, :, 2] <= cfg.max_depth_m)

    d_bin = np.rint(disp).astype(np.int32)
    in_disp = (d_bin >= 0) & (d_bin < d_max)
    ys_all, xs_all = np.nonzero(valid_3d & in_disp)
    if ys_all.size == 0:
        return []

    pixel_labels = labels[d_bin[ys_all, xs_all], xs_all]
    detected: list[Obstacle3D] = []

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_component_area:
            continue

        sel = pixel_labels == lbl
        pixel_count = int(np.count_nonzero(sel))
        if pixel_count < cfg.min_obstacle_pixels:
            continue

        ys = ys_all[sel]
        xs = xs_all[sel]
        pts = pts_3d[ys, xs]

        # Robust 2D bounding box (2% - 98% percentiles)
        u_min = int(np.floor(np.percentile(xs, 2.0)))
        u_max = int(np.ceil(np.percentile(xs, 98.0)))
        v_min = int(np.floor(np.percentile(ys, 2.0)))
        v_max = int(np.ceil(np.percentile(ys, 98.0)))

        # Robust 3D bounding box (5% - 95% percentiles)
        x_lo, x_hi = np.percentile(pts[:, 0], [5.0, 95.0])
        y_lo, y_hi = np.percentile(pts[:, 1], [5.0, 95.0])
        z_lo, z_hi = np.percentile(pts[:, 2], [5.0, 95.0])

        width_m = float(max(x_hi - x_lo, 0.0))
        height_m = float(max(y_hi - y_lo, 0.0))
        depth_m = float(max(z_hi - z_lo, 0.0))

        if height_m < cfg.min_obstacle_height_m:
            continue

        center_x = float(0.5 * (x_lo + x_hi))
        center_y = float(0.5 * (y_lo + y_hi))
        center_z = float(np.median(pts[:, 2]))
        mean_disp = float(np.mean(disp[ys, xs]))

        detected.append(
            Obstacle3D(
                obstacle_id=lbl,
                bbox_2d=(u_min, v_min, u_max, v_max),
                center_3d=(center_x, center_y, center_z),
                size_3d=(width_m, height_m, depth_m),
                mean_disparity=mean_disp,
                min_depth_m=float(z_lo),
                max_depth_m=float(z_hi),
                pixel_count=pixel_count,
                confidence=1.0,
            )
        )

    # Sort closest obstacle first and assign clean 1..N IDs
    detected.sort(key=lambda o: o.center_3d[2])
    return [
        Obstacle3D(
            obstacle_id=idx + 1,
            bbox_2d=o.bbox_2d,
            center_3d=o.center_3d,
            size_3d=o.size_3d,
            mean_disparity=o.mean_disparity,
            min_depth_m=o.min_depth_m,
            max_depth_m=o.max_depth_m,
            pixel_count=o.pixel_count,
            confidence=o.confidence,
        )
        for idx, o in enumerate(detected)
    ]
