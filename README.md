# stereo-sgm-obstacle

**Pure Mathematical Stereo Vision for 3D Obstacle Detection — 0% AI / ML / Deep Learning.**

`stereo-sgm-obstacle` is a deterministic, geometry-driven stereo vision and 3D obstacle detection pipeline implemented from scratch in vectorized NumPy + SciPy + OpenCV (classical primitives only — zero neural networks, zero learned weights, zero `cv2.dnn`).

---

## Zero-AI / Zero-ML Guarantee

- **Allowed runtime dependencies:** `numpy`, `scipy`, `opencv-python-headless`, `matplotlib`
- **Allowed dev dependencies:** `pytest`
- **Automated CI/Test enforcement:** `tests/test_smoke.py` inspects the full AST of every file in `src/` and parses `pyproject.toml` to guarantee **0%** usage of `torch`, `tensorflow`, `keras`, `onnx`, `onnxruntime`, `scikit-learn`, `ultralytics`, `transformers`, `timm`, `jax`, `flax`, `mediapipe`, `lightgbm`, `xgboost`, `catboost`, and `cv2.dnn`.

---

## Mathematical Pipeline Architecture

```text
Rectified Stereo Pair (I_L, I_R)
        │
        ▼
[1] Census Transform (5x5 uint32 / 7x7 uint64) + LUT16 Hamming Cost Volume C_L(y, x, d)
        │
        ▼
[2] Semi-Global Matching (4/8-path DP, int32 accumulators, P1=8, P2=32, optional adaptive P2)
        │
        ▼
[3] Winner-Takes-All + Parabolic Sub-Pixel + Left-Right Consistency (LRC, C_R reused from C_L)
    + Horizontal Background Occlusion Fill + Selective 3x3 Median Filter
        │
        ▼
[4] V-Disparity Weighted RANSAC + WLS Ground Fit (d_g(v) = a*v + b)
    & U-Disparity Obstacle Segmentation (Morph Close 3x5 + Connected Components)
        │
        ▼
[5] Epipolar Triangulation (Z = f*B / (d + d_offs)) -> Robust 2D/3D Obstacle3D[] Bounding Boxes
```

---

## Quantitative Benchmark Highlights

All metrics below are reproduced directly from [`docs/results/ablation_results.json`](docs/results/ablation_results.json) and [`docs/results/ablation_results.csv`](docs/results/ablation_results.csv) (see [docs/evaluation.md](docs/evaluation.md) for the complete 16-row table and SHA-256 dataset manifest):

| Scene | SAD Baseline MAE (px) | SAD Bad-2.0 (%) | Full Pipeline MAE (px) | Full Bad-2.0 (%) | Full Bad-3.0 (%) | Ground F1 | Obstacle F1 | 3D Obstacles |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `synthetic_clean` (`320x240`) | 0.4774 | 1.694 | **0.2109** | **0.425** | **0.344** | **0.9426** | **0.8872** | **4 / 4** |
| `synthetic_illum_shift` (`320x240`, gain `1.10`, bias `+10`) | 17.6760 | 88.297 | **0.2589** | **0.500** | **0.410** | **0.9438** | **0.8853** | **4 / 4** |
| `middlebury_cones` (`450x375` real) | 3.8662 | 23.650 | **0.8139** | **7.776** | **6.656** | — | — | — |
| `middlebury_teddy` (`450x375` real) | 4.3508 | 26.511 | **0.9785** | **8.291** | **5.310** | — | — | — |

---

## Visual Verification Gallery

### 1. Synthetic & Real Middlebury 2003 Contact Sheet
![Stereo Contact Sheet](docs/assets/01_stereo_contact_sheet.png)

### 2. Disparity Ablation: GT vs. SAD Baseline vs. Full SGM Pipeline
![Disparity Ablation Comparison](docs/assets/02_disparity_ablation_comparison.png)

### 3. U/V-Disparity Ground Modeling, Segmentation & 3D Obstacle Localization
![U/V-Disparity and 3D Obstacles](docs/assets/03_uv_disparity_obstacles_3d.png)

### 4. Quantitative Ablation Metrics (MAE, Bad-2.0%, Bad-3.0%, Runtime)
![Ablation Metrics Chart](docs/assets/04_ablation_metrics_chart.png)

---

## Installation & CLI Usage

Requires **Python 3.11+**.

```bash
pip install -e ".[dev]"
```

Run all 5 CLI commands:

```bash
# 1. Generate deterministic synthetic stereo pair + ground truth
stereo-sgm-obstacle synth --out outputs/synth --seed 42 --noise-std 1.0 --right-gain 1.10 --right-bias 10.0

# 2. Download & verify Middlebury Stereo 2003 real benchmark scenes (8/8 unique SHA-256)
stereo-sgm-obstacle download --out data/real_stereo

# 3. Run full Census + SGM + LRC + Subpixel + U/V-Disparity 3D obstacle detection
stereo-sgm-obstacle run --out outputs/run --num-paths 8

# 4. Run full 4-method x 4-scene quantitative ablation benchmark
stereo-sgm-obstacle eval --data-dir data/real_stereo --out outputs

# 5. Generate all 4 high-DPI verification PNG figures from ablation_results.json
stereo-sgm-obstacle visualize --data-dir data/real_stereo --results docs/results/ablation_results.json --out docs/assets
```

Run the complete test suite (including Zero-AI AST & `pyproject.toml` guards and documentation consistency checks):

```bash
pytest -v
```

---

## Documentation & Dataset Attribution

- Technical architecture & verified mathematical formulas: [docs/plan.md](docs/plan.md)
- Full 16-row quantitative evaluation & SHA-256 manifest: [docs/evaluation.md](docs/evaluation.md)
- Raw reproducible metrics: [docs/results/ablation_results.json](docs/results/ablation_results.json), [docs/results/ablation_results.csv](docs/results/ablation_results.csv)

### Real-World Benchmark Datasets
- **Middlebury Stereo 2003** (`cones`, `teddy` quarter-size $450 \times 375$, permission granted to use and publish images & disparity maps with attribution):
  D. Scharstein and R. Szeliski, *"High-Accuracy Stereo Depth Maps Using Structured Light,"* IEEE CVPR 2003.
- **Middlebury Stereo 2014** (`Adirondack-perfect`, optional 3D calibrated evaluation):
  D. Scharstein et al., *"High-Resolution Stereo Datasets with Subpixel-Accurate Ground Truth,"* GCPR 2014.
