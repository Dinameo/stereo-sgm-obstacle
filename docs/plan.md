# Technical Plan: `stereo-sgm-obstacle`

Pure Mathematical Stereo Vision (**Census + SGM + LRC + Subpixel + U/V-Disparity 3D Obstacle Detection**), strictly **0% AI / ML / DL**.

---

## 1. Core Constraints

1. **0% AI / ML / DL:**
   - Runtime dependencies are restricted to `numpy`, `scipy`, `opencv-python-headless`, and `matplotlib`.
   - Dev dependencies are restricted to `pytest`.
   - Every commit is verified by automated AST and `pyproject.toml` guards in `tests/test_smoke.py` blocking `torch`, `tensorflow`, `keras`, `onnx`, `onnxruntime`, `sklearn`, `scikit-learn`, `ultralytics`, `transformers`, `timm`, `jax`, `flax`, `mediapipe`, `lightgbm`, `xgboost`, `catboost`, and `cv2.dnn`.
2. **Deterministic & Reproducible:**
   - All synthetic generation, matching, and geometric fitting must be deterministic given fixed parameters/seeds.
3. **Clean Repository Hygiene:**
   - Large datasets (`data/`) and raw outputs (`outputs/`) are git-ignored.
   - Curated visual evidence PNGs are explicitly allowed under `docs/assets/*.png`.

---

## 2. Target Directory Structure

```text
stereo-sgm-obstacle/
├── .gitignore
├── pyproject.toml
├── README.md
├── docs/
│   ├── plan.md
│   └── assets/                  # Curated evaluation & visualization PNGs
├── src/
│   └── stereo_sgm_obstacle/
│       ├── __init__.py          # Package version & public API exports
│       ├── types.py             # Typed dataclasses for camera, SGM, U/V-disparity, 3D obstacles
│       ├── config.py            # Default synthetic & real stereo configurations
│       ├── cli.py               # Argparse CLI (synth, run, eval, download)
│       ├── synthetic.py         # (Phase 2) Deterministic synthetic stereo + GT generator
│       ├── census.py            # (Phase 3) Census transform & Hamming cost volume
│       ├── sgm.py               # (Phase 3) Multi-path SGM aggregation, LRC, subpixel
│       ├── uv_disparity.py      # (Phase 4) V-disparity ground fit & U-disparity obstacle detection
│       ├── reproject.py         # (Phase 4) 3D stereo triangulation & Obstacle3D extraction
│       ├── pipeline.py          # (Phase 4) End-to-end PipelineOutput orchestrator
│       ├── metrics.py           # (Phase 4-5) MAE, RMSE, Bad-1px/2px, 3D IoU/depth error
│       ├── datasets.py          # (Phase 5) Public real stereo dataset downloader/loader
│       └── viz.py               # (Phase 4-5) Disparity, U/V-disparity, BEV & 3D box plots
└── tests/
    └── test_smoke.py            # Smoke tests + Zero-AI AST & pyproject.toml guards
```

---

## 3. Five-Phase Execution Plan

### Phase 1: Repository Initialization & Scaffolding (`chore/init-repo`)
- Initialize Git repository with `main` root commit and feature branch `chore/init-repo`.
- Create `pyproject.toml` (`setuptools`, `src/` layout, CLI entry point), `.gitignore`, `README.md`, and `docs/plan.md`.
- Implement `types.py`, `config.py`, `__init__.py`, and CLI skeleton in `cli.py`.
- Implement `tests/test_smoke.py` including the Zero-AI AST & `pyproject.toml` guards.
- **Acceptance Criteria:** `pip install -e ".[dev]"` succeeds, `pytest -v` 100% PASS, `stereo-sgm-obstacle --version` and `--help` exit 0, `git status` clean.

### Phase 2: Synthetic Rectified Stereo Generator (`feat/synthetic-scene`)
- Generate textured ground plane + multiple 3D box/pillar obstacles at known depths and lateral positions.
- Render rectified left/right grayscale/RGB pairs with exact analytical ground-truth disparity, occlusion mask, ground mask, and ground-truth `Obstacle3D` list.
- Wire `stereo-sgm-obstacle synth` subcommand.
- **Acceptance Criteria:** Deterministic generation, verified epipolar geometry (`v_L == v_R`), exact disparity-to-depth consistency ($Z = f_x B / d$), unit tests PASS.

### Phase 3: Census + SGM + LRC + Subpixel Disparity (`feat/sgm-matcher`)
- Vectorized Census transform (5x5 window) and Hamming distance matching cost volume.
- Multi-path SGM dynamic programming aggregation (4-path and 8-path) with smoothness penalties $P_1, P_2$.
- Winner-Takes-All (WTA) with uniqueness ratio, Left-Right Consistency (LRC) occlusion rejection, quadratic/parabolic subpixel refinement, and median filtering.
- **Acceptance Criteria:** Low disparity error on Phase 2 synthetic scenes (target MAE < 1.0 px on non-occluded regions, Bad-2px rate well within spec), unit & regression tests PASS.

### Phase 4: U/V-Disparity Ground Modeling & 3D Obstacle Extraction (`feat/uv-disparity-obstacles`)
- Compute V-disparity histogram and fit linear ground profile $d_{\text{ground}}(v) = a v + b$ using robust geometric estimation (e.g., Hough/RANSAC/IRLS — pure math).
- Mask ground pixels, compute U-disparity histogram, threshold obstacle columns/disparities, and cluster connected obstacle regions.
- Triangulate 3D coordinates $(X, Y, Z)$ and emit `Obstacle3D` detections via `PipelineOutput`.
- Wire `stereo-sgm-obstacle run` and `stereo-sgm-obstacle eval` for synthetic scenes.
- **Acceptance Criteria:** Accurate ground-plane slope/intercept recovery, high precision/recall on synthetic 3D obstacles, depth error within tolerance, full pipeline tests PASS.

### Phase 5: Real Stereo Validation & Documentation (`feat/real-eval-and-docs`)
- Implement `stereo-sgm-obstacle download` for public rectified stereo benchmark samples.
- Run end-to-end evaluation on real stereo pairs and generate clean visual figures in `docs/assets/*.png` (disparity map, V/U-disparity plots, 2D/BEV obstacle overlay).
- Finalize `README.md` with benchmark tables and visual results.
- **Acceptance Criteria:** Reproducible real-dataset evaluation, all tests PASS, Zero-AI guard PASS, QA Gate PASS.

---

## 4. Mathematical Formulas & Real Dataset Specification

> *Note: This section will be populated with the finalized mathematical derivations (Census, SGM recursion, parabolic subpixel, V-disparity road geometry, U-disparity thresholding) and verified public real-stereo dataset URLs once `Researcher1` completes the Phase 1 specification.*

---

## 5. Git Branching Strategy & Checkpoint Tags

- **`main` branch:** Protected clean branch. Never commit unverified work directly to `main`.
- **Feature branches:** Each phase is developed on its dedicated branch (`chore/init-repo`, `feat/synthetic-scene`, `feat/sgm-matcher`, `feat/uv-disparity-obstacles`, `feat/real-eval-and-docs`).
- **QA Gate:** Before merging any phase branch into `main`, `Tester2` runs full automated verification (tests, CLI, Zero-AI guards, git hygiene).
- **Checkpoint Tags:** Created on `main` after each QA-approved merge:
  - `v0.1.0-phase1` — Repository scaffolding & Zero-AI guard
  - `v0.2.0-phase2` — Synthetic stereo benchmark generator
  - `v0.3.0-phase3` — Pure math Census + SGM + LRC + Subpixel
  - `v0.4.0-phase4` — U/V-Disparity 3D obstacle detection
  - `v1.0.0` — Real stereo validation & complete documentation
