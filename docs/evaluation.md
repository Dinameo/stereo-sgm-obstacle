# Quantitative Evaluation Report: `stereo-sgm-obstacle`

**Pure Mathematical Stereo Vision (Census + SGM + LRC + Subpixel + U/V-Disparity 3D Obstacle Detection) — 0% AI / ML / DL.**

All metrics in this report are exported directly from [`docs/results/ablation_results.json`](results/ablation_results.json) and [`docs/results/ablation_results.csv`](results/ablation_results.csv), and all 4 visual figures are generated programmatically by `stereo-sgm-obstacle visualize` at 160 DPI.

---

## 1. Benchmark Datasets & SHA-256 Integrity Manifest

### 1.1 Synthetic Rectified Stereo Scenes (`320 × 240`, `D_max = 64`, `seed = 42`)
- **`synthetic_clean`**: Textured ground plane ($d_{\text{ground}}(v) = 0.2083v - 25.0$) + 4 vertical 3D obstacles at depths $Z \in \{3.6, 4.2, 5.2, 7.2\}\text{ m}$ with exact Z-buffer occlusion and zero noise.
- **`synthetic_illum_shift`**: Identical geometry with additive Gaussian noise (`noise_std = 1.0`) and asymmetric right-camera exposure (`right_gain = 1.10`, `right_bias = +10.0`) to stress-test radiometric invariance.

### 1.2 Real-World Middlebury Stereo 2003 (`450 × 375`, `D_max = 64`, `scale = 4.0`, `0 = unknown`)
All 8 downloaded PNG files have strictly unique, verified SHA-256 checksums:

| Scene | File | Bytes | Shape | SHA-256 |
| :--- | :--- | ---: | :--- | :--- |
| `cones` | `im2.png` | 362,946 | `375x450x3` | `e9875cec273b9c7a36ab8a0556b5c8451dd90cf50b5c8f30f4ab3bc8f201da92` |
| `cones` | `im6.png` | 364,420 | `375x450x3` | `a3795d564445b1e041a88fec490d4140efec87c9a4c64c1b56f7240c3a4fc727` |
| `cones` | `disp2.png` | 29,279 | `375x450` | `d082b192d7893ef597dfaa9af5c7fea9cb0196808be42d40b80fbf47bb96f561` |
| `cones` | `disp6.png` | 29,456 | `375x450` | `0300ae8e912e700337b3cbcc5c767d381844a0a50f40aa23e4340b19d28452fe` |
| `teddy` | `im2.png` | 342,036 | `375x450x3` | `092142723fd63f1f4867daaf66d85e8228a4fe2c704becd0091b7b599e618f00` |
| `teddy` | `im6.png` | 343,316 | `375x450x3` | `b13366171eaa15cbb30c1cfb6bb0d18bec7a3977c92c49a641245dc40f75ec9b` |
| `teddy` | `disp2.png` | 26,939 | `375x450` | `695e92dd08819e82e22a0001cd5a34e67859246475db5df38a0ab55e66d1f412` |
| `teddy` | `disp6.png` | 27,301 | `375x450` | `53da1af1e01089d806109713aed342179b4deae2caa8157e1a119f22f306395e` |

**License & Citation:** Middlebury Stereo Datasets — permission granted to use and publish images & disparity maps with citation:
> D. Scharstein and R. Szeliski, *"High-Accuracy Stereo Depth Maps Using Structured Light,"* IEEE CVPR 2003.

![Stereo Contact Sheet](assets/01_stereo_contact_sheet.png)

---

## 2. Full 16-Row Ablation Benchmark Table

Exact figures matching `docs/results/ablation_results.json` and `docs/results/ablation_results.csv`:

| Scene | Method | MAE (px) | RMSE (px) | Bad-1.0 (%) | Bad-2.0 (%) | Bad-3.0 (%) | Ground IoU | Ground F1 | Obs IoU | Obs F1 | Obs Count | Runtime (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `synthetic_clean` | SAD Baseline | 0.4774 | 2.3954 | 2.278 | 1.694 | 1.393 | — | — | — | — | — | 23.41 |
| `synthetic_clean` | Census Block | 0.4197 | 1.8673 | 2.315 | 1.587 | 1.165 | — | — | — | — | — | 74.33 |
| `synthetic_clean` | Census + SGM | 0.3147 | 0.9859 | 1.223 | 0.541 | 0.425 | — | — | — | — | — | 272.42 |
| `synthetic_clean` | **Census + SGM + LRC + Subpixel + UV-Disparity** | **0.2109** | **0.8120** | **0.838** | **0.425** | **0.344** | **0.8915** | **0.9426** | **0.7972** | **0.8872** | **4** | 566.08 |
| `synthetic_illum_shift` | SAD Baseline | 17.6760 | 22.9806 | 93.962 | 88.297 | 84.345 | — | — | — | — | — | 16.89 |
| `synthetic_illum_shift` | Census Block | 0.4392 | 1.8487 | 2.934 | 1.708 | 1.194 | — | — | — | — | — | 70.32 |
| `synthetic_illum_shift` | Census + SGM | 0.3530 | 1.0241 | 2.604 | 0.653 | 0.468 | — | — | — | — | — | 273.71 |
| `synthetic_illum_shift` | **Census + SGM + LRC + Subpixel + UV-Disparity** | **0.2589** | **0.8885** | **1.648** | **0.500** | **0.410** | **0.8936** | **0.9438** | **0.7941** | **0.8853** | **4** | 630.67 |
| `middlebury_cones` | SAD Baseline | 3.8662 | 9.9874 | 26.936 | 23.650 | 21.116 | — | — | — | — | — | 41.95 |
| `middlebury_cones` | Census Block | 3.2884 | 10.1158 | 15.793 | 14.833 | 13.900 | — | — | — | — | — | 271.36 |
| `middlebury_cones` | Census + SGM | 3.0850 | 10.1560 | 14.341 | 12.779 | 11.819 | — | — | — | — | — | 651.02 |
| `middlebury_cones` | **Census + SGM + LRC + Subpixel + UV-Disparity** | **0.8139** | **2.5688** | **9.808** | **7.776** | **6.656** | — | — | — | — | — | 1313.25 |
| `middlebury_teddy` | SAD Baseline | 4.3508 | 9.7747 | 30.245 | 26.511 | 23.806 | — | — | — | — | — | 40.92 |
| `middlebury_teddy` | Census Block | 3.7075 | 9.7103 | 20.825 | 18.426 | 16.813 | — | — | — | — | — | 248.31 |
| `middlebury_teddy` | Census + SGM | 3.1706 | 9.0828 | 17.156 | 14.325 | 13.047 | — | — | — | — | — | 641.77 |
| `middlebury_teddy` | **Census + SGM + LRC + Subpixel + UV-Disparity** | **0.9785** | **3.7813** | **14.106** | **8.291** | **5.310** | — | — | — | — | — | 1253.27 |

---

## 3. Visual Verification & Analysis

### 3.1 Disparity Ablation: GT vs. SAD Baseline vs. Full SGM Pipeline
- Under asymmetric illumination (`synthetic_illum_shift`), `SAD Baseline` collapses to **17.6760 px MAE** (`88.297%` Bad-2.0), whereas the rank-based Census + 8-path SGM + LRC + Subpixel pipeline achieves **0.2589 px MAE** (`0.500%` Bad-2.0).
- On real Middlebury 2003 scenes, adding LRC occlusion rejection + horizontal background interpolation + parabolic subpixel refinement reduces MAE by **4.75×** on `cones` (`3.8662 -> 0.8139 px`) and **4.45×** on `teddy` (`4.3508 -> 0.9785 px`) compared to `SAD Baseline`.

![Disparity Ablation Comparison](assets/02_disparity_ablation_comparison.png)

### 3.2 U/V-Disparity Ground Modeling & 3D Obstacle Localization
Weighted RANSAC + WLS accurately recovers the linear ground profile $d_{\text{ground}}(v) = a v + b$ in V-disparity space, achieving **Ground F1 = 0.9438**, **Obstacle F1 = 0.8853**, and **4/4** 3D obstacle detections accurately localized in $(X, Y, Z)$ camera coordinates.

![U/V-Disparity and 3D Obstacles](assets/03_uv_disparity_obstacles_3d.png)

### 3.3 Quantitative Ablation Charts

![Ablation Metrics Chart](assets/04_ablation_metrics_chart.png)

---

## 4. Exact Reproduction Commands

```bash
# 1. Install package (Python 3.11+, 0% AI/ML/DL)
pip install -e ".[dev]"

# 2. Download & verify Middlebury Stereo 2003 (8/8 unique SHA-256)
stereo-sgm-obstacle download --out data/real_stereo

# 3. Run full 16-row ablation benchmark (synthetic + Middlebury 2003)
stereo-sgm-obstacle eval --data-dir data/real_stereo --out outputs

# 4. Regenerate all 4 high-DPI verification PNG assets
stereo-sgm-obstacle visualize --data-dir data/real_stereo --results docs/results/ablation_results.json --out docs/assets

# 5. Run full test suite including Zero-AI AST & pyproject.toml guards
pytest -v
```
