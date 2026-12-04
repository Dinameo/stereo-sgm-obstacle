"""Vectorized Census transform, Hamming cost volume (LUT16), and Census block baseline."""

from __future__ import annotations

import time

import cv2
import numpy as np
from numpy.typing import NDArray

from stereo_sgm_obstacle.types import DisparityResult


def _build_lut16() -> NDArray[np.uint8]:
    """Build a 65,536-entry uint8 popcount lookup table for 16-bit unsigned integers."""
    x = np.arange(65536, dtype=np.uint32)
    x = x - ((x >> 1) & 0x5555)
    x = (x & 0x3333) + ((x >> 2) & 0x3333)
    x = (x + (x >> 4)) & 0x0F0F
    x = (x + (x >> 8)) & 0x001F
    return x.astype(np.uint8)


LUT16: NDArray[np.uint8] = _build_lut16()


def _to_gray_array(image: NDArray[np.generic]) -> NDArray[np.float32]:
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


def compute_census_transform(
    gray: NDArray[np.generic],
    window_size: int = 5,
) -> NDArray[np.uint32] | NDArray[np.uint64]:
    """Compute vectorized Census bit-strings for 5x5 (uint32, 24-bit) or 7x7 (uint64, 48-bit)."""
    if window_size not in (5, 7):
        raise ValueError(f"window_size must be 5 or 7, got {window_size}.")

    img = _to_gray_array(gray)
    h, w = img.shape
    radius = window_size // 2
    padded = np.pad(img, pad_width=radius, mode="edge")
    center = padded[radius : radius + h, radius : radius + w]

    dtype = np.uint32 if window_size == 5 else np.uint64
    census = np.zeros((h, w), dtype=dtype)

    bit_idx = 0
    for dy in range(-radius, radius + 1):
        y0 = radius + dy
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            x0 = radius + dx
            neighbor = padded[y0 : y0 + h, x0 : x0 + w]
            bit = (neighbor < center).astype(dtype)
            census |= bit << dtype(bit_idx)
            bit_idx += 1

    return census


def compute_hamming_cost_volume(
    left_gray: NDArray[np.generic],
    right_gray: NDArray[np.generic],
    max_disparity: int,
    window_size: int = 5,
) -> NDArray[np.uint8]:
    """Compute left-view Hamming matching cost volume C_L(y, x, d) of shape (H, W, D) in uint8."""
    if max_disparity <= 0:
        raise ValueError("max_disparity must be positive.")

    c_left = compute_census_transform(left_gray, window_size=window_size)
    c_right = compute_census_transform(right_gray, window_size=window_size)
    if c_left.shape != c_right.shape:
        raise ValueError(
            f"Left and right shapes must match, got {c_left.shape} vs {c_right.shape}."
        )

    h, w = c_left.shape
    max_cost = np.uint8(window_size * window_size - 1)
    cost = np.full((h, w, max_disparity), max_cost, dtype=np.uint8)
    effective_max = min(max_disparity, w)

    if window_size == 5:
        mask16 = np.uint32(0xFFFF)
        for d in range(effective_max):
            xor = c_left[:, d:] ^ c_right[:, : w - d]
            cost[:, d:, d] = LUT16[xor & mask16] + LUT16[(xor >> np.uint32(16)) & mask16]
    else:
        mask16 = np.uint64(0xFFFF)
        for d in range(effective_max):
            xor = c_left[:, d:] ^ c_right[:, : w - d]
            cost[:, d:, d] = (
                LUT16[xor & mask16]
                + LUT16[(xor >> np.uint64(16)) & mask16]
                + LUT16[(xor >> np.uint64(32)) & mask16]
            )

    return cost


def derive_right_cost_volume(
    cost_left: NDArray[np.uint8],
    max_cost: int | None = None,
) -> NDArray[np.uint8]:
    """Reuse left cost volume to construct C_R(y, x_R, d) = C_L(y, x_R + d, d)."""
    if cost_left.ndim != 3:
        raise ValueError(f"Expected 3D cost volume (H, W, D), got shape {cost_left.shape}.")

    h, w, d_max = cost_left.shape
    fill_val = np.uint8(max_cost if max_cost is not None else int(np.max(cost_left)))
    cost_right = np.full((h, w, d_max), fill_val, dtype=np.uint8)

    effective_max = min(d_max, w)
    cost_right[:, :, 0] = cost_left[:, :, 0]
    for d in range(1, effective_max):
        cost_right[:, : w - d, d] = cost_left[:, d:, d]

    return cost_right


def compute_census_block_disparity(
    left: NDArray[np.generic],
    right: NDArray[np.generic],
    *,
    max_disparity: int = 64,
    census_window: int = 5,
    block_window: int = 7,
) -> DisparityResult:
    """Compute disparity using Census Hamming cost aggregated by a box filter (ablation baseline)."""
    if block_window < 1 or block_window % 2 == 0:
        raise ValueError("block_window must be a positive odd integer.")

    t0 = time.perf_counter()
    cost_vol = compute_hamming_cost_volume(
        left, right, max_disparity=max_disparity, window_size=census_window
    )
    h, w, d_max = cost_vol.shape

    best_cost = np.full((h, w), np.inf, dtype=np.float32)
    best_disp = np.zeros((h, w), dtype=np.float32)
    ksize = (block_window, block_window)

    for d in range(min(d_max, w)):
        agg = cv2.boxFilter(
            cost_vol[:, :, d].astype(np.float32),
            ddepth=cv2.CV_32F,
            ksize=ksize,
            normalize=True,
            borderType=cv2.BORDER_REPLICATE,
        )
        if d > 0:
            agg[:, :d] = np.inf
        better = agg < best_cost
        best_cost = np.where(better, agg, best_cost)
        best_disp = np.where(better, np.float32(d), best_disp)

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    half_b = max(block_window // 2, census_window // 2)
    valid_mask = np.isfinite(best_cost)
    if half_b > 0:
        valid_mask[:half_b, :] = False
        valid_mask[-half_b:, :] = False
        valid_mask[:, :half_b] = False
        valid_mask[:, -half_b:] = False

    return DisparityResult(
        disparity_left=best_disp,
        valid_mask=valid_mask,
        runtime_ms=runtime_ms,
        method="census_block",
        metadata={
            "max_disparity": max_disparity,
            "census_window": census_window,
            "block_window": block_window,
        },
    )
