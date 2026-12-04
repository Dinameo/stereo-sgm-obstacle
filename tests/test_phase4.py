"""Phase 4 tests: Middlebury 2003 decoder/SHA-256 verification and offline ablation suite."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from stereo_sgm_obstacle.datasets import (
    compute_file_sha256,
    decode_middlebury_2003_disparity,
    load_middlebury_2003_scene,
    verify_unique_sha256,
)
from stereo_sgm_obstacle.evaluation import CSV_COLUMNS, run_ablation_suite


def test_middlebury_2003_disparity_decoder() -> None:
    raw = np.array([[0, 4, 20], [64, 255, 0]], dtype=np.uint8)
    gt, valid = decode_middlebury_2003_disparity(raw)

    assert gt.dtype == np.float32
    assert valid.dtype == bool
    np.testing.assert_array_equal(valid, np.array([[False, True, True], [True, True, False]]))
    np.testing.assert_allclose(gt[valid], np.array([1.0, 5.0, 16.0, 63.75], dtype=np.float32))


def test_middlebury_loader_and_unique_sha256_offline(tmp_path: Path) -> None:
    scene_dir = tmp_path / "cones"
    scene_dir.mkdir(parents=True)

    im2 = np.full((16, 20, 3), 100, dtype=np.uint8)
    im6 = np.full((16, 20, 3), 120, dtype=np.uint8)
    disp2 = np.full((16, 20), 40, dtype=np.uint8)
    disp2[0, 0] = 0
    disp6 = np.full((16, 20), 44, dtype=np.uint8)

    cv2.imwrite(str(scene_dir / "im2.png"), im2)
    cv2.imwrite(str(scene_dir / "im6.png"), im6)
    cv2.imwrite(str(scene_dir / "disp2.png"), disp2)
    cv2.imwrite(str(scene_dir / "disp6.png"), disp6)

    hashes = {
        name: compute_file_sha256(scene_dir / name)
        for name in ("im2.png", "im6.png", "disp2.png", "disp6.png")
    }
    assert verify_unique_sha256(hashes) is True

    # Duplicate hash must be rejected
    with pytest.raises(ValueError, match="Duplicate SHA-256"):
        verify_unique_sha256({"a.png": hashes["im2.png"], "b.png": hashes["im2.png"]})

    loaded = load_middlebury_2003_scene(tmp_path, "cones")
    assert loaded.name == "middlebury_cones"
    assert loaded.left.shape == (16, 20, 3)
    assert loaded.gt_disparity.shape == (16, 20)
    assert loaded.valid_mask[0, 0] is np.False_
    assert loaded.gt_disparity[1, 1] == pytest.approx(10.0)


def test_ablation_suite_json_and_csv_schema_offline(tmp_path: Path) -> None:
    payload = run_ablation_suite(data_dir=None, out_dir=tmp_path, include_real=False, seed=42)

    json_path = tmp_path / "ablation_results.json"
    csv_path = tmp_path / "ablation_results.csv"
    assert json_path.is_file()
    assert csv_path.is_file()

    # 2 synthetic scenes x 4 methods = 8 rows
    assert len(payload["results"]) == 8

    loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(loaded_json["results"]) == 8

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == CSV_COLUMNS
        csv_rows = list(reader)
        assert len(csv_rows) == 8

    # Verify full pipeline row has segmentation and obstacle counts populated
    full_rows = [
        r for r in payload["results"] if r["method"] == "Census + SGM + LRC + Subpixel + UV-Disparity"
    ]
    assert len(full_rows) == 2
    for row in full_rows:
        assert row["ground_iou"] is not None and row["ground_iou"] > 0.80
        assert row["obstacle_f1"] is not None and row["obstacle_f1"] > 0.80
        assert row["detected_obstacles"] == 4
