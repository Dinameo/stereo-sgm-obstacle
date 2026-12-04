"""Vectorized CPU baseline stereo block matching (SAD and SSD)."""

from __future__ import annotations

import time

import cv2
import numpy as np
from numpy.typing import NDArray

from stereo_sgm_obstacle.types import DisparityResult


def _to_float32_gray(image: NDArray[np.generic]) -> NDArray[np.float32]:
    arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        else:
            arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale or 3-channel image, got shape {arr.shape}.")
    return arr.astype(np.float32, copy=False)


def _compute_block_matching(
    left: NDArray[np.generic],
    right: NDArray[np.generic],
    *,
    method: str,
    max_disparity: int = 64,
    window_size: int = 7,
    min_disparity: int = 0,
) -> DisparityResult:
    if min_disparity < 0:
        raise ValueError("min_disparity must be non-negative.")
    if max_disparity <= min_disparity:
        raise ValueError("max_disparity must be greater than min_disparity.")
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer.")

    left_f = _to_float32_gray(left)
    right_f = _to_float32_gray(right)
    if left_f.shape != right_f.shape:
        raise ValueError(
            f"Left and right image shapes must match, got {left_f.shape} vs {right_f.shape}."
        )

    h, w = left_f.shape
    t0 = time.perf_counter()

    best_cost = np.full((h, w), np.inf, dtype=np.float32)
    best_disp = np.zeros((h, w), dtype=np.float32)

    ksize = (window_size, window_size)
    half_w = window_size // 2
    effective_max = min(max_disparity, w)

    for d in range(min_disparity, effective_max):
        if d == 0:
            diff = left_f - right_f
        else:
            shifted = np.empty_like(right_f)
            shifted[:, d:] = right_f[:, : w - d]
            shifted[:, :d] = right_f[:, :1]
            diff = left_f - shifted

        if method == "sad":
            pixel_cost = np.abs(diff)
        elif method == "ssd":
            pixel_cost = diff * diff
        else:
            raise ValueError(f"Unsupported block matching method: {method!r}")

        agg_cost = cv2.boxFilter(
            pixel_cost,
            ddepth=cv2.CV_32F,
            ksize=ksize,
            normalize=True,
            borderType=cv2.BORDER_REPLICATE,
        )

        # Invalidate hypotheses that step outside the left border of the right image
        if d > 0:
            agg_cost[:, :d] = np.inf

        better = agg_cost < best_cost
        best_cost = np.where(better, agg_cost, best_cost)
        best_disp = np.where(better, np.float32(d), best_disp)

    runtime_ms = (time.perf_counter() - t0) * 1000.0

    valid_mask = np.isfinite(best_cost)
    if half_w > 0:
        valid_mask[:half_w, :] = False
        valid_mask[-half_w:, :] = False
        valid_mask[:, -half_w:] = False
        valid_mask[:, :half_w] = False

    return DisparityResult(
        disparity_left=best_disp,
        valid_mask=valid_mask,
        runtime_ms=runtime_ms,
        method=method,
        metadata={
            "min_disparity": min_disparity,
            "max_disparity": max_disparity,
            "window_size": window_size,
        },
    )


def compute_sad_disparity(
    left: NDArray[np.generic],
    right: NDArray[np.generic],
    *,
    max_disparity: int = 64,
    window_size: int = 7,
    min_disparity: int = 0,
) -> DisparityResult:
    """Compute disparity via vectorized Sum of Absolute Differences (SAD) block matching."""
    return _compute_block_matching(
        left,
        right,
        method="sad",
        max_disparity=max_disparity,
        window_size=window_size,
        min_disparity=min_disparity,
    )


def compute_ssd_disparity(
    left: NDArray[np.generic],
    right: NDArray[np.generic],
    *,
    max_disparity: int = 64,
    window_size: int = 7,
    min_disparity: int = 0,
) -> DisparityResult:
    """Compute disparity via vectorized Sum of Squared Differences (SSD) block matching."""
    return _compute_block_matching(
        left,
        right,
        method="ssd",
        max_disparity=max_disparity,
        window_size=window_size,
        min_disparity=min_disparity,
    )
