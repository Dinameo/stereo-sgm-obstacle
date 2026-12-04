"""Phase 5 tests: verification PNG generation, docs/results/README consistency, and asset tracking."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess

import cv2
import pytest

from stereo_sgm_obstacle.visualization import ASSET_FILENAMES, generate_verification_assets

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
RESULTS_JSON = REPO_ROOT / "docs" / "results" / "ablation_results.json"
RESULTS_CSV = REPO_ROOT / "docs" / "results" / "ablation_results.csv"
EVAL_MD = REPO_ROOT / "docs" / "evaluation.md"
README_MD = REPO_ROOT / "README.md"


def test_generate_verification_assets_to_tmp_path_offline(tmp_path: Path) -> None:
    paths = generate_verification_assets(
        results_json_path=RESULTS_JSON,
        out_dir=tmp_path,
        data_dir=None,
        seed=42,
        dpi=150,
    )
    assert len(paths) == 4
    for expected_name, path in zip(ASSET_FILENAMES, paths):
        assert path.name == expected_name
        assert path.is_file()
        assert path.stat().st_size > 10_000
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        assert img is not None and img.shape[0] > 400 and img.shape[1] > 600


def test_committed_docs_assets_exist_and_not_gitignored() -> None:
    for filename in ASSET_FILENAMES:
        asset = ASSETS_DIR / filename
        assert asset.is_file(), f"Missing verification asset: {asset}"
        assert asset.stat().st_size > 20_000, f"Asset appears unexpectedly small: {asset}"
        img = cv2.imread(str(asset), cv2.IMREAD_COLOR)
        assert img is not None and img.size > 0

        proc = subprocess.run(
            ["git", "check-ignore", str(asset.relative_to(REPO_ROOT))],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1, f"Asset {filename} must NOT be git-ignored!"


def test_ablation_json_csv_evaluation_and_readme_consistency() -> None:
    json_data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    json_rows = json_data["results"]
    assert len(json_rows) == 16

    with RESULTS_CSV.open("r", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == len(json_rows)

    eval_text = EVAL_MD.read_text(encoding="utf-8")
    readme_text = README_MD.read_text(encoding="utf-8")

    # Every JSON row must match CSV and appear with exact formatted values in docs/evaluation.md
    for j_row, c_row in zip(json_rows, csv_rows):
        assert j_row["scene"] == c_row["scene"]
        assert j_row["method"] == c_row["method"]
        assert float(c_row["mae_px"]) == pytest.approx(j_row["mae_px"], abs=1e-6)
        assert float(c_row["bad_2_pct"]) == pytest.approx(j_row["bad_2_pct"], abs=1e-6)
        assert float(c_row["bad_3_pct"]) == pytest.approx(j_row["bad_3_pct"], abs=1e-6)
        assert float(c_row["runtime_ms"]) == pytest.approx(j_row["runtime_ms"], abs=1e-6)

        mae_str = f"{j_row['mae_px']:.4f}"
        bad2_str = f"{j_row['bad_2_pct']:.3f}"
        bad3_str = f"{j_row['bad_3_pct']:.3f}"
        rt_str = f"{j_row['runtime_ms']:.2f}"
        assert mae_str in eval_text, f"Missing MAE {mae_str} for {j_row['scene']} / {j_row['method']} in evaluation.md"
        assert bad2_str in eval_text, f"Missing Bad-2 {bad2_str} in evaluation.md"
        assert bad3_str in eval_text, f"Missing Bad-3 {bad3_str} in evaluation.md"
        assert rt_str in eval_text, f"Missing Runtime {rt_str} in evaluation.md"

        # Highlighted methods (SAD Baseline & Full Pipeline) must also match README.md exactly
        if j_row["method"] in ("SAD Baseline", "Census + SGM + LRC + Subpixel + UV-Disparity"):
            assert mae_str in readme_text, f"Missing MAE {mae_str} in README.md"
            assert bad2_str in readme_text, f"Missing Bad-2 {bad2_str} in README.md"

    # All 4 assets must be embedded in both docs/evaluation.md and README.md
    for filename in ASSET_FILENAMES:
        assert f"assets/{filename}" in eval_text
        assert f"docs/assets/{filename}" in readme_text
