# stereo-sgm-obstacle

**Pure Mathematical Stereo Vision for 3D Obstacle Detection — 0% AI / ML / Deep Learning.**

`stereo-sgm-obstacle` implements an end-to-end, deterministic, geometry-driven stereo vision pipeline from scratch in Python using only numerical and classical image-processing primitives (`numpy`, `scipy`, `opencv-python-headless`, `matplotlib`):

1. **Census Transform** & Hamming-distance matching cost volume
2. **Semi-Global Matching (SGM)** multi-path dynamic programming cost aggregation
3. **Left-Right Consistency (LRC)** occlusion filtering, uniqueness check, parabolic **subpixel refinement**, and median filtering
4. **V-Disparity** linear ground-plane estimation & **U-Disparity** vertical obstacle projection
5. **3D Reprojection** (`X, Y, Z` bounding boxes in camera coordinates) & quantitative evaluation

---

## Zero-AI / Zero-ML Guarantee

This repository strictly enforces **0% AI / Machine Learning / Deep Learning**:
- **Allowed runtime dependencies:** `numpy`, `scipy`, `opencv-python-headless`, `matplotlib`
- **Allowed dev dependencies:** `pytest`
- **Automated enforcement:** `tests/test_smoke.py` runs an AST guard across `src/` and a `pyproject.toml` dependency guard to reject any AI/ML/DL package (`torch`, `tensorflow`, `keras`, `onnx`, `onnxruntime`, `scikit-learn`, `ultralytics`, `transformers`, `timm`, `jax`, `flax`, `mediapipe`, `lightgbm`, `xgboost`, `catboost`, and `cv2.dnn`).

---

## Pipeline Architecture

```text
Rectified Stereo Pair (I_L, I_R)
        │
        ▼
[1] Census Transform (5x5 bit-string) + Hamming Cost Volume C(u, v, d)
        │
        ▼
[2] Semi-Global Matching (SGM: 4/8-direction DP with penalties P1, P2)
        │
        ▼
[3] Winner-Takes-All + Uniqueness + LRC Occlusion Check + Parabolic Subpixel
        │
        ▼
[4] V-Disparity (Ground Plane d_g(v) = a*v + b) & U-Disparity (Obstacle Peaks)
        │
        ▼
[5] Connected Components + Pinhole Stereo Triangulation (Z = f*B / d) -> Obstacle3D[]
```

---

## 5-Phase Roadmap

| Phase | Branch | Scope | Status |
| :--- | :--- | :--- | :--- |
| **Phase 1** | `chore/init-repo` | Repo scaffolding (`src/` layout), typed dataclasses, default configs, CLI skeleton, Zero-AI AST & `pyproject.toml` guard | In Progress |
| **Phase 2** | `feat/synthetic-scene` | Deterministic synthetic stereo scene generator (road plane + 3D obstacles + ground-truth disparity & 3D boxes) | Planned |
| **Phase 3** | `feat/sgm-matcher` | Pure mathematical Census + SGM + LRC + parabolic subpixel disparity estimator | Planned |
| **Phase 4** | `feat/uv-disparity-obstacles` | V-disparity ground modeling, U-disparity obstacle extraction, 3D bounding boxes, synthetic metrics | Planned |
| **Phase 5** | `feat/real-eval-and-docs` | Real-world public stereo benchmark download, end-to-end validation, visual artifacts (`docs/assets/*.png`) | Planned |

---

## Installation

Requires **Python 3.11+**.

```bash
pip install -e ".[dev]"
```

---

## Running Tests & CLI

Run the test suite (including the Zero-AI AST & dependency guards):

```bash
pytest -v
```

Check the CLI:

```bash
stereo-sgm-obstacle --version
stereo-sgm-obstacle --help
```

Planned subcommands:
- `stereo-sgm-obstacle synth` — Generate synthetic stereo pairs with ground truth
- `stereo-sgm-obstacle run` — Run SGM + U/V-disparity 3D obstacle detection
- `stereo-sgm-obstacle eval` — Evaluate disparity and 3D obstacle metrics
- `stereo-sgm-obstacle download` — Download public real-world stereo samples

---

## Documentation & Dataset Attribution

See [docs/plan.md](docs/plan.md) for the full 5-phase engineering specification, verified mathematical formulas, acceptance criteria, and Git branching workflow.

### Real-World Benchmark Datasets
- **Middlebury Stereo 2003** (`cones`, `teddy` quarter-size $450 \times 375$): D. Scharstein and R. Szeliski, *"High-Accuracy Stereo Depth Maps Using Structured Light,"* IEEE CVPR 2003.
- **Middlebury Stereo 2014** (`Adirondack-perfect`, optional 3D calibrated evaluation): D. Scharstein et al., *"High-Resolution Stereo Datasets with Subpixel-Accurate Ground Truth,"* GCPR 2014.
