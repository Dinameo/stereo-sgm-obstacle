"""Quantitative disparity and segmentation evaluation metrics."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def evaluate_disparity(
    pred: NDArray[np.floating],
    gt: NDArray[np.floating],
    valid_mask: NDArray[np.bool_] | None = None,
) -> dict[str, float]:
    """Evaluate predicted disparity against ground-truth disparity.

    Returns
    -------
    dict with keys:
        - ``mae``: Mean Absolute Error in pixels
        - ``rmse``: Root Mean Squared Error in pixels
        - ``bad_1``: Percentage of pixels with |pred - gt| > 1.0 px (0..100)
        - ``bad_2``: Percentage of pixels with |pred - gt| > 2.0 px (0..100)
        - ``bad_3``: Percentage of pixels with |pred - gt| > 3.0 px (0..100)
        - ``valid_ratio``: Fraction of GT-valid pixels that also have finite predictions (0..1)
    """
    pred_f = np.asarray(pred, dtype=np.float64)
    gt_f = np.asarray(gt, dtype=np.float64)
    if pred_f.shape != gt_f.shape:
        raise ValueError(f"pred and gt shapes must match, got {pred_f.shape} vs {gt_f.shape}.")

    gt_valid = np.isfinite(gt_f) & (gt_f > 0.0)
    if valid_mask is not None:
        mask_arr = np.asarray(valid_mask, dtype=bool)
        if mask_arr.shape != gt_f.shape:
            raise ValueError(
                f"valid_mask shape must match gt, got {mask_arr.shape} vs {gt_f.shape}."
            )
        gt_valid = gt_valid & mask_arr

    gt_count = int(np.count_nonzero(gt_valid))
    if gt_count == 0:
        return {
            "mae": float("nan"),
            "rmse": float("nan"),
            "bad_1": float("nan"),
            "bad_2": float("nan"),
            "bad_3": float("nan"),
            "valid_ratio": 0.0,
        }

    eval_mask = gt_valid & np.isfinite(pred_f)
    eval_count = int(np.count_nonzero(eval_mask))
    valid_ratio = float(eval_count / gt_count)

    if eval_count == 0:
        return {
            "mae": float("nan"),
            "rmse": float("nan"),
            "bad_1": float("nan"),
            "bad_2": float("nan"),
            "bad_3": float("nan"),
            "valid_ratio": 0.0,
        }

    abs_err = np.abs(pred_f[eval_mask] - gt_f[eval_mask])
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(abs_err * abs_err)))
    bad_1 = float(100.0 * np.mean(abs_err > 1.0))
    bad_2 = float(100.0 * np.mean(abs_err > 2.0))
    bad_3 = float(100.0 * np.mean(abs_err > 3.0))

    return {
        "mae": mae,
        "rmse": rmse,
        "bad_1": bad_1,
        "bad_2": bad_2,
        "bad_3": bad_3,
        "valid_ratio": valid_ratio,
    }


def evaluate_segmentation(
    pred_mask: NDArray[np.bool_],
    gt_mask: NDArray[np.bool_],
) -> dict[str, float]:
    """Evaluate binary segmentation mask against ground truth.

    Returns
    -------
    dict with keys: ``iou``, ``precision``, ``recall``, ``f1`` in [0.0, 1.0].
    """
    pred_b = np.asarray(pred_mask, dtype=bool)
    gt_b = np.asarray(gt_mask, dtype=bool)
    if pred_b.shape != gt_b.shape:
        raise ValueError(
            f"pred_mask and gt_mask shapes must match, got {pred_b.shape} vs {gt_b.shape}."
        )

    tp = int(np.count_nonzero(pred_b & gt_b))
    fp = int(np.count_nonzero(pred_b & ~gt_b))
    fn = int(np.count_nonzero(~pred_b & gt_b))

    union = tp + fp + fn
    if union == 0:
        return {"iou": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}

    iou = float(tp / union)
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float((2.0 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

    return {
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
