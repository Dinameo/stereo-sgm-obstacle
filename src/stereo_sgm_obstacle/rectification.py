"""Stereo rectification and epipolar 3D triangulation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from stereo_sgm_obstacle.types import StereoCameraParams


@dataclass
class RectificationResult:
    """Outputs of calibrated stereo rectification."""

    left_rect: NDArray[np.uint8]
    right_rect: NDArray[np.uint8]
    Q: NDArray[np.float64]
    camera: StereoCameraParams
    R1: NDArray[np.float64]
    R2: NDArray[np.float64]
    P1: NDArray[np.float64]
    P2: NDArray[np.float64]


def rectify_stereo_pair(
    left: NDArray[np.uint8],
    right: NDArray[np.uint8],
    K1: NDArray[np.floating],
    D1: NDArray[np.floating],
    K2: NDArray[np.floating],
    D2: NDArray[np.floating],
    R: NDArray[np.floating],
    T: NDArray[np.floating],
    *,
    alpha: float = 0.0,
    camera_height_m: float = 1.2,
    pitch_rad: float = 0.0,
) -> RectificationResult:
    """Rectify a calibrated stereo image pair using OpenCV Bouguet rectification."""
    if left.shape[:2] != right.shape[:2]:
        raise ValueError(
            f"Left and right images must have identical spatial size, got {left.shape[:2]} vs {right.shape[:2]}."
        )

    h, w = left.shape[:2]
    image_size = (w, h)

    K1_f = np.asarray(K1, dtype=np.float64)
    D1_f = np.asarray(D1, dtype=np.float64)
    K2_f = np.asarray(K2, dtype=np.float64)
    D2_f = np.asarray(D2, dtype=np.float64)
    R_f = np.asarray(R, dtype=np.float64)
    T_f = np.asarray(T, dtype=np.float64).reshape(3, 1)

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1_f,
        D1_f,
        K2_f,
        D2_f,
        image_size,
        R_f,
        T_f,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=alpha,
    )

    map1_l, map2_l = cv2.initUndistortRectifyMap(K1_f, D1_f, R1, P1, image_size, cv2.CV_32FC1)
    map1_r, map2_r = cv2.initUndistortRectifyMap(K2_f, D2_f, R2, P2, image_size, cv2.CV_32FC1)

    left_rect = cv2.remap(left, map1_l, map2_l, interpolation=cv2.INTER_LINEAR)
    right_rect = cv2.remap(right, map1_r, map2_r, interpolation=cv2.INTER_LINEAR)

    fx = float(P1[0, 0])
    fy = float(P1[1, 1])
    cx = float(P1[0, 2])
    cy = float(P1[1, 2])
    tx = abs(float(P2[0, 3]))
    baseline_m = tx / fx if (fx > 0.0 and tx > 0.0) else float(np.linalg.norm(T_f))
    disparity_offset = float(P2[0, 2] - P1[0, 2])

    camera = StereoCameraParams(
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        baseline_m=baseline_m,
        width=w,
        height=h,
        camera_height_m=camera_height_m,
        pitch_rad=pitch_rad,
        disparity_offset=disparity_offset,
    )

    return RectificationResult(
        left_rect=left_rect,
        right_rect=right_rect,
        Q=Q,
        camera=camera,
        R1=R1,
        R2=R2,
        P1=P1,
        P2=P2,
    )


def triangulate_disparity(
    disparity: NDArray[np.floating],
    camera: StereoCameraParams,
    valid_mask: NDArray[np.bool_] | None = None,
    *,
    min_disparity: float = 1.0,
    min_depth_m: float = 0.2,
    max_depth_m: float = 100.0,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
    """Back-project rectified disparity map into 3D camera coordinates (X, Y, Z).

    Uses:
        Z = (fx * B) / (d + d_offs)
        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy
    """
    disp = np.asarray(disparity, dtype=np.float64)
    if disp.ndim != 2:
        raise ValueError(f"Expected 2D disparity map, got shape {disp.shape}.")

    h, w = disp.shape
    denom = disp + float(camera.disparity_offset)
    valid = np.isfinite(disp) & (disp >= float(min_disparity)) & (denom > 1e-6)
    if valid_mask is not None:
        mask_arr = np.asarray(valid_mask, dtype=bool)
        if mask_arr.shape != disp.shape:
            raise ValueError(
                f"valid_mask shape must match disparity, got {mask_arr.shape} vs {disp.shape}."
            )
        valid = valid & mask_arr

    depth = np.full((h, w), np.nan, dtype=np.float32)
    points_3d = np.full((h, w, 3), np.nan, dtype=np.float32)

    if not np.any(valid):
        return points_3d, depth, valid

    z_vals = (camera.fx * camera.baseline_m) / denom[valid]
    in_range = (z_vals >= float(min_depth_m)) & (z_vals <= float(max_depth_m))

    valid_idx = np.flatnonzero(valid)
    kept_idx = valid_idx[in_range]
    out_valid = np.zeros((h, w), dtype=bool)
    out_valid.ravel()[kept_idx] = True

    if kept_idx.size == 0:
        return points_3d, depth, out_valid

    ys, xs = np.unravel_index(kept_idx, (h, w))
    z_kept = z_vals[in_range]
    x_kept = (xs.astype(np.float64) - camera.cx) * z_kept / camera.fx
    y_kept = (ys.astype(np.float64) - camera.cy) * z_kept / camera.fy

    depth[ys, xs] = z_kept.astype(np.float32)
    points_3d[ys, xs, 0] = x_kept.astype(np.float32)
    points_3d[ys, xs, 1] = y_kept.astype(np.float32)
    points_3d[ys, xs, 2] = z_kept.astype(np.float32)

    return points_3d, depth, out_valid
