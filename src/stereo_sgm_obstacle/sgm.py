"""Vectorized CPU Semi-Global Matching (SGM), sub-pixel refinement, LRC, and occlusion filling."""

from __future__ import annotations

import time

import cv2
import numpy as np
from numpy.typing import NDArray

from stereo_sgm_obstacle.census import (
    compute_hamming_cost_volume,
    derive_right_cost_volume,
)
from stereo_sgm_obstacle.types import DisparityResult, SGMConfig


def _sgm_step(
    cost_slice: NDArray[np.int32],
    prev_l: NDArray[np.int32],
    p1: int,
    p2: int | NDArray[np.int32],
) -> NDArray[np.int32]:
    """Single vectorized Hirschmuller SGM recurrence step on a (N, D) slice."""
    prev_min = np.min(prev_l, axis=1, keepdims=True)  # (N, 1)

    # Candidate 0: same disparity d
    best = prev_l.copy()

    # Candidate 1: disparity d - 1 with penalty P1
    c_minus = prev_l[:, :-1] + p1
    best[:, 1:] = np.minimum(best[:, 1:], c_minus)

    # Candidate 2: disparity d + 1 with penalty P1
    c_plus = prev_l[:, 1:] + p1
    best[:, :-1] = np.minimum(best[:, :-1], c_plus)

    # Candidate 3: arbitrary disparity jump with penalty P2
    best = np.minimum(best, prev_min + p2)

    return cost_slice + best - prev_min


def _adaptive_p2_values(
    curr_gray: NDArray[np.float32],
    prev_gray: NDArray[np.float32],
    p1: int,
    p2_base: int,
    p2_min: int,
    gradient_sigma: float,
) -> NDArray[np.int32]:
    """Compute edge-aware adaptive P2 penalties of shape (N, 1) in int32."""
    grad = np.abs(curr_gray - prev_gray)
    p2_eff = np.rint(float(p2_base) / (1.0 + grad / max(float(gradient_sigma), 1e-3)))
    p2_eff = np.maximum(p2_eff, float(max(p2_min, p1))).astype(np.int32)
    return p2_eff[:, None]


def aggregate_sgm_cost(
    cost_volume: NDArray[np.integer],
    *,
    p1: int = 8,
    p2: int = 32,
    num_paths: int = 8,
    guide_image: NDArray[np.generic] | None = None,
    adaptive_p2: bool = False,
    p2_min: int = 12,
    gradient_sigma: float = 10.0,
) -> NDArray[np.int32]:
    """Aggregate matching cost volume along 4 or 8 scanline directions using int32 accumulators."""
    if cost_volume.ndim != 3:
        raise ValueError(f"Expected 3D cost volume (H, W, D), got shape {cost_volume.shape}.")
    if num_paths not in (4, 8):
        raise ValueError(f"num_paths must be 4 or 8, got {num_paths}.")
    if p1 <= 0 or p2 < p1:
        raise ValueError("Penalties must satisfy 0 < p1 <= p2.")

    cost = np.asarray(cost_volume, dtype=np.int32)
    h, w, d_max = cost.shape
    agg = np.zeros((h, w, d_max), dtype=np.int32)

    guide: NDArray[np.float32] | None = None
    if adaptive_p2 and guide_image is not None:
        g = np.asarray(guide_image)
        if g.ndim == 3:
            g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        guide = g.astype(np.float32, copy=False)

    p1_i = int(p1)
    p2_i = int(p2)
    p2_min_i = int(p2_min)

    # 1. Left -> Right (0, +1)
    prev = cost[:, 0, :].copy()
    agg[:, 0, :] += prev
    for x in range(1, w):
        p2_cur: int | NDArray[np.int32] = (
            _adaptive_p2_values(guide[:, x], guide[:, x - 1], p1_i, p2_i, p2_min_i, gradient_sigma)
            if guide is not None
            else p2_i
        )
        prev = _sgm_step(cost[:, x, :], prev, p1_i, p2_cur)
        agg[:, x, :] += prev

    # 2. Right -> Left (0, -1)
    prev = cost[:, w - 1, :].copy()
    agg[:, w - 1, :] += prev
    for x in range(w - 2, -1, -1):
        p2_cur = (
            _adaptive_p2_values(guide[:, x], guide[:, x + 1], p1_i, p2_i, p2_min_i, gradient_sigma)
            if guide is not None
            else p2_i
        )
        prev = _sgm_step(cost[:, x, :], prev, p1_i, p2_cur)
        agg[:, x, :] += prev

    # 3. Top -> Bottom (+1, 0)
    prev = cost[0, :, :].copy()
    agg[0, :, :] += prev
    for y in range(1, h):
        p2_cur = (
            _adaptive_p2_values(guide[y, :], guide[y - 1, :], p1_i, p2_i, p2_min_i, gradient_sigma)
            if guide is not None
            else p2_i
        )
        prev = _sgm_step(cost[y, :, :], prev, p1_i, p2_cur)
        agg[y, :, :] += prev

    # 4. Bottom -> Top (-1, 0)
    prev = cost[h - 1, :, :].copy()
    agg[h - 1, :, :] += prev
    for y in range(h - 2, -1, -1):
        p2_cur = (
            _adaptive_p2_values(guide[y, :], guide[y + 1, :], p1_i, p2_i, p2_min_i, gradient_sigma)
            if guide is not None
            else p2_i
        )
        prev = _sgm_step(cost[y, :, :], prev, p1_i, p2_cur)
        agg[y, :, :] += prev

    if num_paths == 8:
        # 5. Top-Left -> Bottom-Right (+1, +1)
        prev = cost[0, :, :].copy()
        agg[0, :, :] += prev
        for y in range(1, h):
            cur = cost[y, :, :].copy()
            if w > 1:
                p2_cur = (
                    _adaptive_p2_values(
                        guide[y, 1:], guide[y - 1, :-1], p1_i, p2_i, p2_min_i, gradient_sigma
                    )
                    if guide is not None
                    else p2_i
                )
                cur[1:, :] = _sgm_step(cost[y, 1:, :], prev[:-1, :], p1_i, p2_cur)
            agg[y, :, :] += cur
            prev = cur

        # 6. Top-Right -> Bottom-Left (+1, -1)
        prev = cost[0, :, :].copy()
        agg[0, :, :] += prev
        for y in range(1, h):
            cur = cost[y, :, :].copy()
            if w > 1:
                p2_cur = (
                    _adaptive_p2_values(
                        guide[y, :-1], guide[y - 1, 1:], p1_i, p2_i, p2_min_i, gradient_sigma
                    )
                    if guide is not None
                    else p2_i
                )
                cur[:-1, :] = _sgm_step(cost[y, :-1, :], prev[1:, :], p1_i, p2_cur)
            agg[y, :, :] += cur
            prev = cur

        # 7. Bottom-Left -> Top-Right (-1, +1)
        prev = cost[h - 1, :, :].copy()
        agg[h - 1, :, :] += prev
        for y in range(h - 2, -1, -1):
            cur = cost[y, :, :].copy()
            if w > 1:
                p2_cur = (
                    _adaptive_p2_values(
                        guide[y, 1:], guide[y + 1, :-1], p1_i, p2_i, p2_min_i, gradient_sigma
                    )
                    if guide is not None
                    else p2_i
                )
                cur[1:, :] = _sgm_step(cost[y, 1:, :], prev[:-1, :], p1_i, p2_cur)
            agg[y, :, :] += cur
            prev = cur

        # 8. Bottom-Right -> Top-Left (-1, -1)
        prev = cost[h - 1, :, :].copy()
        agg[h - 1, :, :] += prev
        for y in range(h - 2, -1, -1):
            cur = cost[y, :, :].copy()
            if w > 1:
                p2_cur = (
                    _adaptive_p2_values(
                        guide[y, :-1], guide[y + 1, 1:], p1_i, p2_i, p2_min_i, gradient_sigma
                    )
                    if guide is not None
                    else p2_i
                )
                cur[:-1, :] = _sgm_step(cost[y, :-1, :], prev[1:, :], p1_i, p2_cur)
            agg[y, :, :] += cur
            prev = cur

    return agg


def wta_disparity(
    agg_cost: NDArray[np.number],
    *,
    subpixel: bool = True,
    eps: float = 1e-6,
) -> NDArray[np.float32]:
    """Winner-Takes-All disparity selection with optional parabolic sub-pixel refinement."""
    if agg_cost.ndim != 3:
        raise ValueError(f"Expected 3D aggregated cost (H, W, D), got shape {agg_cost.shape}.")

    h, w, d_max = agg_cost.shape
    best_d = np.argmin(agg_cost, axis=2)
    disp = best_d.astype(np.float64)

    if not subpixel or d_max < 3:
        return disp.astype(np.float32)

    interior = (best_d > 0) & (best_d < (d_max - 1))
    if np.any(interior):
        ys, xs = np.nonzero(interior)
        ds = best_d[ys, xs]
        c_minus = agg_cost[ys, xs, ds - 1].astype(np.float64)
        c_zero = agg_cost[ys, xs, ds].astype(np.float64)
        c_plus = agg_cost[ys, xs, ds + 1].astype(np.float64)

        denom = 2.0 * (c_minus - 2.0 * c_zero + c_plus)
        delta = np.zeros_like(denom)
        safe = np.abs(denom) > eps
        delta[safe] = np.clip((c_minus[safe] - c_plus[safe]) / denom[safe], -0.5, 0.5)
        disp[ys, xs] += delta

    return disp.astype(np.float32)


def left_right_consistency_check(
    disp_left: NDArray[np.floating],
    disp_right: NDArray[np.floating],
    max_diff: float = 1.0,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Perform Left-Right Consistency (LRC) check to detect occluded/mismatched pixels."""
    dl = np.asarray(disp_left, dtype=np.float32)
    dr = np.asarray(disp_right, dtype=np.float32)
    if dl.shape != dr.shape:
        raise ValueError(f"disp_left and disp_right shapes must match, got {dl.shape} vs {dr.shape}.")

    h, w = dl.shape
    xs = np.arange(w, dtype=np.float32)[None, :]
    x_r = np.rint(xs - dl).astype(np.int32)
    in_bounds = np.isfinite(dl) & (x_r >= 0) & (x_r < w)

    x_r_safe = np.clip(x_r, 0, w - 1)
    ys = np.arange(h, dtype=np.int32)[:, None]
    dr_matched = dr[ys, x_r_safe]

    valid_mask = in_bounds & np.isfinite(dr_matched) & (np.abs(dl - dr_matched) <= float(max_diff))
    occlusion_mask = ~valid_mask
    return valid_mask, occlusion_mask


def fill_occlusions(
    disparity: NDArray[np.floating],
    valid_mask: NDArray[np.bool_],
    *,
    median_filter_size: int = 3,
) -> NDArray[np.float32]:
    """Fill occluded/invalid disparity pixels via horizontal background interpolation + selective median."""
    disp = np.asarray(disparity, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool)
    if disp.shape != valid.shape:
        raise ValueError(f"disparity and valid_mask shapes must match, got {disp.shape} vs {valid.shape}.")

    h, w = disp.shape
    d_left = np.full((h, w), np.nan, dtype=np.float32)
    d_right = np.full((h, w), np.nan, dtype=np.float32)

    # Propagate nearest valid disparity from the left
    last_val = np.full(h, np.nan, dtype=np.float32)
    for x in range(w):
        v_col = valid[:, x]
        last_val = np.where(v_col, disp[:, x], last_val)
        d_left[:, x] = last_val

    # Propagate nearest valid disparity from the right
    next_val = np.full(h, np.nan, dtype=np.float32)
    for x in range(w - 1, -1, -1):
        v_col = valid[:, x]
        next_val = np.where(v_col, disp[:, x], next_val)
        d_right[:, x] = next_val

    both = np.isfinite(d_left) & np.isfinite(d_right)
    only_left = np.isfinite(d_left) & ~np.isfinite(d_right)
    only_right = ~np.isfinite(d_left) & np.isfinite(d_right)

    interp = np.where(
        both,
        np.minimum(d_left, d_right),
        np.where(only_left, d_left, np.where(only_right, d_right, disp)),
    )
    filled = np.where(valid, disp, interp).astype(np.float32)

    if median_filter_size >= 3 and median_filter_size % 2 == 1:
        # Selective median filter applied only to filled (originally invalid) pixels
        med = cv2.medianBlur(filled, median_filter_size)
        filled = np.where(valid, disp, med).astype(np.float32)

    return filled


def compute_sgm_disparity(
    left: NDArray[np.generic],
    right: NDArray[np.generic],
    config: SGMConfig | None = None,
    *,
    use_lrc: bool | None = None,
    use_subpixel: bool | None = None,
    fill_occ: bool | None = None,
    num_paths: int | None = None,
    adaptive_p2: bool | None = None,
) -> DisparityResult:
    """Run full Census + SGM (+ optional LRC, sub-pixel, occlusion fill) disparity estimation."""
    cfg = config or SGMConfig()
    eff_lrc = cfg.use_lrc if use_lrc is None else bool(use_lrc)
    eff_subpixel = cfg.subpixel_refinement if use_subpixel is None else bool(use_subpixel)
    eff_fill = cfg.fill_occlusions if fill_occ is None else bool(fill_occ)
    eff_paths = cfg.num_paths if num_paths is None else int(num_paths)
    eff_adaptive = cfg.adaptive_p2 if adaptive_p2 is None else bool(adaptive_p2)

    t0 = time.perf_counter()

    cost_left = compute_hamming_cost_volume(
        left, right, max_disparity=cfg.max_disparity, window_size=cfg.census_window
    )
    agg_left = aggregate_sgm_cost(
        cost_left,
        p1=int(round(cfg.p1)),
        p2=int(round(cfg.p2)),
        num_paths=eff_paths,
        guide_image=left if eff_adaptive else None,
        adaptive_p2=eff_adaptive,
        p2_min=int(round(cfg.p2_min)),
        gradient_sigma=cfg.gradient_sigma,
    )
    disp_left = wta_disparity(agg_left, subpixel=eff_subpixel)

    disp_right: NDArray[np.float32] | None = None
    h, w = disp_left.shape
    if eff_lrc:
        max_cost = cfg.census_window * cfg.census_window - 1
        cost_right = derive_right_cost_volume(cost_left, max_cost=max_cost)
        agg_right = aggregate_sgm_cost(
            cost_right,
            p1=int(round(cfg.p1)),
            p2=int(round(cfg.p2)),
            num_paths=eff_paths,
            guide_image=right if eff_adaptive else None,
            adaptive_p2=eff_adaptive,
            p2_min=int(round(cfg.p2_min)),
            gradient_sigma=cfg.gradient_sigma,
        )
        disp_right = wta_disparity(agg_right, subpixel=eff_subpixel)
        valid_mask, occluded_mask = left_right_consistency_check(
            disp_left, disp_right, max_diff=cfg.lrc_threshold
        )
        if eff_fill:
            disp_left = fill_occlusions(
                disp_left, valid_mask, median_filter_size=cfg.median_filter_size
            )
    else:
        valid_mask = np.isfinite(disp_left)
        occluded_mask = np.zeros((h, w), dtype=bool)

    runtime_ms = (time.perf_counter() - t0) * 1000.0

    return DisparityResult(
        disparity_left=disp_left,
        disparity_right=disp_right,
        valid_mask=valid_mask,
        occluded_mask=occluded_mask,
        runtime_ms=runtime_ms,
        method=f"census_sgm_{eff_paths}p",
        metadata={
            "census_window": cfg.census_window,
            "max_disparity": cfg.max_disparity,
            "p1": cfg.p1,
            "p2": cfg.p2,
            "num_paths": eff_paths,
            "use_lrc": eff_lrc,
            "use_subpixel": eff_subpixel,
            "fill_occlusions": eff_fill,
            "adaptive_p2": eff_adaptive,
        },
    )
