"""Phase 1 smoke tests and Zero-AI/ML/DL compliance guards."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

import stereo_sgm_obstacle
from stereo_sgm_obstacle import (
    DisparityResult,
    GroundPlaneModel,
    Obstacle3D,
    PipelineOutput,
    SGMConfig,
    StereoCameraParams,
    UVDisparityConfig,
    __version__,
    default_real_config,
    default_synthetic_config,
)
from stereo_sgm_obstacle.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

FORBIDDEN_AI_PACKAGES: frozenset[str] = frozenset(
    {
        "torch",
        "tensorflow",
        "keras",
        "onnx",
        "onnxruntime",
        "sklearn",
        "scikit-learn",
        "scikit_learn",
        "ultralytics",
        "transformers",
        "timm",
        "jax",
        "flax",
        "mediapipe",
        "lightgbm",
        "xgboost",
        "catboost",
    }
)


def _normalize_pkg_name(req: str) -> str:
    base = re.split(r"[<>=!~;\[\s]", req.strip(), maxsplit=1)[0]
    return base.lower().replace("_", "-")


def _load_pyproject() -> dict:
    if sys.version_info >= (3, 11):
        import tomllib

        with PYPROJECT_PATH.open("rb") as f:
            return tomllib.load(f)
    raise RuntimeError("Python 3.11+ tomllib is required to parse pyproject.toml in tests.")


def test_package_import_and_version() -> None:
    assert stereo_sgm_obstacle.__version__ == "0.1.0"
    assert __version__ == "0.1.0"


def test_default_configs_and_types() -> None:
    synth_cfg = default_synthetic_config()
    real_cfg = default_real_config()

    assert synth_cfg.camera.focal_baseline == pytest.approx(64.0)
    assert synth_cfg.sgm.num_disparities == 64
    assert real_cfg.sgm.num_disparities == 128

    ground = GroundPlaneModel(slope=0.25, intercept=-10.0, inlier_ratio=0.92, residual_px=0.4)
    assert ground.disparity_at_row(80.0) == pytest.approx(10.0)
    assert ground.horizon_v == pytest.approx(40.0)

    disp = DisparityResult(disparity_left=np.zeros((8, 8), dtype=np.float32))
    obs = Obstacle3D(
        obstacle_id=1,
        bbox_2d=(10, 20, 30, 40),
        center_3d=(0.5, 0.2, 5.0),
        size_3d=(0.8, 1.2, 0.5),
        mean_disparity=12.8,
        min_depth_m=4.75,
        max_depth_m=5.25,
        pixel_count=200,
    )
    out = PipelineOutput(disparity=disp, ground_model=ground, obstacles=[obs])
    assert len(out.obstacles) == 1


def test_dataclass_validation() -> None:
    with pytest.raises(ValueError):
        StereoCameraParams(fx=-1.0, fy=320.0, cx=160.0, cy=120.0, baseline_m=0.2, width=320, height=240)
    with pytest.raises(ValueError):
        SGMConfig(p1=40.0, p2=10.0)
    with pytest.raises(ValueError):
        UVDisparityConfig(min_depth_m=10.0, max_depth_m=5.0)


@pytest.mark.parametrize("flag", ["--help", "--version"])
def test_cli_flags_subprocess(flag: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "stereo_sgm_obstacle.cli", flag],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI {flag} failed: {proc.stderr}"
    if flag == "--version":
        assert __version__ in proc.stdout
    else:
        assert "stereo-sgm-obstacle" in proc.stdout


@pytest.mark.parametrize("subcommand", ["synth", "run", "eval", "download"])
def test_cli_subcommands_exit_zero(subcommand: str, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main([subcommand])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert subcommand in captured.out


def test_zero_ai_pyproject_guard() -> None:
    data = _load_pyproject()
    project = data.get("project", {})

    all_reqs: list[str] = []
    all_reqs.extend(project.get("dependencies", []))
    for group_reqs in project.get("optional-dependencies", {}).values():
        all_reqs.extend(group_reqs)
    all_reqs.extend(data.get("build-system", {}).get("requires", []))

    forbidden_normalized = {p.replace("_", "-") for p in FORBIDDEN_AI_PACKAGES}
    violations = [req for req in all_reqs if _normalize_pkg_name(req) in forbidden_normalized]
    assert not violations, f"Forbidden AI/ML/DL dependencies found in pyproject.toml: {violations}"


def test_zero_ai_ast_guard() -> None:
    py_files = sorted(SRC_DIR.rglob("*.py"))
    assert py_files, f"No Python source files found under {SRC_DIR}"

    violations: list[str] = []

    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        cv2_aliases: set[str] = {"cv2"}

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    root = name.split(".", 1)[0]
                    if root in FORBIDDEN_AI_PACKAGES or name == "cv2.dnn" or name.startswith("cv2.dnn."):
                        violations.append(f"{py_file}:{node.lineno}: forbidden import '{name}'")
                    if name == "cv2" and alias.asname:
                        cv2_aliases.add(alias.asname)

            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                root = module.split(".", 1)[0]
                if root in FORBIDDEN_AI_PACKAGES or module == "cv2.dnn" or module.startswith("cv2.dnn."):
                    violations.append(f"{py_file}:{node.lineno}: forbidden from-import '{module}'")
                if module == "cv2":
                    for alias in node.names:
                        if alias.name == "dnn":
                            violations.append(f"{py_file}:{node.lineno}: forbidden 'from cv2 import dnn'")

            elif isinstance(node, ast.Attribute):
                if (
                    node.attr == "dnn"
                    and isinstance(node.value, ast.Name)
                    and node.value.id in cv2_aliases
                ):
                    violations.append(
                        f"{py_file}:{node.lineno}: forbidden cv2.dnn access via '{node.value.id}.dnn'"
                    )

    assert not violations, "Zero-AI AST guard detected violations:\n" + "\n".join(violations)
