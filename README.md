<div align="center">

# `stereo-sgm-obstacle`

**Thị giác lập thể thuần Toán học (Census Transform + Semi-Global Matching + LRC + Subpixel + U/V-Disparity) cho bài toán ước lượng chiều sâu và phát hiện vật cản 3D — 0% AI/ML/DL.**

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Pure Classical CV | 0% AI/ML](https://img.shields.io/badge/Pure_Classical_CV-0%25_AI%2FML-0F766E?style=flat-square)
![Pytest 32 passed](https://img.shields.io/badge/Pytest-32_passed-16A34A?style=flat-square&logo=pytest&logoColor=white)
![License MIT](https://img.shields.io/badge/License-MIT-16A34A?style=flat-square)

[Demo Trực quan](#demo-truc-quan) · [Tổng quan](#tong-quan) · [Kiến trúc & Toán học](#kien-truc-va-toan-hoc) · [Cài đặt & Quickstart](#cai-dat-va-quickstart) · [Tham chiếu CLI](#tham-chieu-cli) · [Thực nghiệm & Ablation](#thuc-nghiem-va-ablation) · [Cấu trúc Thư mục](#cau-truc-thu-muc) · [Dữ liệu & Trích dẫn](#du-lieu-va-trich-dan)

</div>

---

<a id="demo-truc-quan"></a>
## Demo Trực quan

### 1. Đối sánh Bản đồ Độ lệch (Disparity Ablation: GT vs. SAD Baseline vs. Full SGM Pipeline)
![Đối sánh bản đồ độ lệch giữa Ground Truth, SAD Baseline và Full SGM Pipeline](docs/assets/02_disparity_ablation_comparison.png)
> Trong điều kiện lệch phơi sáng bất đối xứng giữa 2 camera (`synthetic_illum_shift`, gain `1.10`, bias `+10.0`), **SAD Baseline** sụp đổ với sai số `17.6760 px` MAE (`88.297%` Bad-2.0), trong khi pipeline **Census + SGM + LRC + Subpixel** giữ vững **`0.2589 px` MAE (`0.500%` Bad-2.0)**. Trên cảnh thật **Middlebury Stereo 2003**, MAE giảm **4.75×** trên `cones` (`3.8662 -> 0.8139 px`) và **4.45×** trên `teddy` (`4.3508 -> 0.9785 px`).

### 2. Mô hình hóa Mặt đường V-Disparity, Phân đoạn U-Disparity & Định vị Vật cản 3D
![Mô hình hóa mặt đường V-Disparity, phân đoạn U-Disparity và hộp bao vật cản 3D](docs/assets/03_uv_disparity_obstacles_3d.png)
> Không gian **V-Disparity** (Weighted RANSAC + WLS) khôi phục chính xác đường thẳng mặt đường $d_g(v) = a v + b$ với **`Ground F1 = 0.9438`**, kết hợp **U-Disparity** tách nền và tam giác hóa hình học giao cực để phát hiện chính xác **`4 / 4` vật cản 3D** (`Obstacle F1 = 0.8853`) trong hệ tọa độ camera $(X, Y, Z)$.

---

<a id="tong-quan"></a>
## Tổng quan & Triết lý 0% AI/ML

Trong robot tự hành và hệ thống hỗ trợ lái (ADAS), các mạng học sâu ước lượng chiều sâu thường suy giảm khi gặp chênh lệch phơi sáng giữa hai ống kính (*domain/radiometric shift*), đòi hỏi GPU và khó chứng minh biên sai số hình học.

`stereo-sgm-obstacle` cài đặt toàn bộ chuỗi thị giác lập thể kinh điển từ đầu bằng **NumPy + SciPy + OpenCV vector hóa hoàn toàn trên CPU**:

- **Bất biến quang độ (*Radiometric Invariance*):** Biến đổi hạng phi tham số **Census Transform** (`5×5 uint32` / `7×7 uint64`) kết hợp bảng tra Hamming `LUT16` miễn nhiễm với lệch độ sáng tuyến tính và phi tuyến đơn điệu giữa camera trái/phải.
- **Tối ưu hóa năng lượng đa hướng (*Semi-Global Matching*):** Quy hoạch động 4 hoặc 8 hướng (`int32` accumulators) với cặp phạt $P_1, P_2$ (hỗ trợ `--adaptive-p2` theo gradient biên) giúp mượt bề mặt đồng thời bảo toàn cạnh sắc nét.
- **Hậu xử lý hình học chặt chẽ:** Tái sử dụng trực tiếp khối chi phí trái $C_L$ để xây dựng $C_R$ kiểm tra nhất quán trái–phải (**LRC**), nội suy parabol sub-pixel, bù che khuất nền ngang (*Horizontal Background Fill*) và lọc trung vị chọn lọc `3×3`.
- **Tách mặt đất & Định vị 3D không cần huấn luyện:** Mô hình hóa mặt phẳng đường bằng **V-Disparity** (`Weighted RANSAC + WLS`) và phân cụm vật cản bằng **U-Disparity** + tam giác hóa hình học giao cực.
- **Cơ chế bảo vệ `Zero-AI AST Guard` tự động:** Bài kiểm thử `tests/test_smoke.py` phân tích AST toàn bộ `src/` và `pyproject.toml` để đảm bảo **0%** sử dụng `torch`, `tensorflow`, `keras`, `onnx`, `onnxruntime`, `scikit-learn`, `ultralytics`, `transformers`, `timm`, `jax`, `flax`, `mediapipe`, `lightgbm`, `xgboost`, `catboost` và `cv2.dnn`.

---

<a id="kien-truc-va-toan-hoc"></a>
## Kiến trúc & Cơ sở Toán học

```mermaid
flowchart TD
    I["Cặp ảnh Stereo đã hiệu chỉnh giao cực (I_L, I_R)"] --> C["[1] Census Transform (5x5 uint32 / 7x7 uint64) + LUT16 Hamming Cost Volume C_L(y,x,d)"]
    C --> SGM["[2] Semi-Global Matching (4/8-path DP, int32, P1=8, P2=32, optional Adaptive P2)"]
    SGM --> POST["[3] WTA + Nội suy Parabol Sub-pixel + Kiểm tra LRC (tái dùng C_L -> C_R)"]
    POST --> FILL["Bù che khuất nền ngang + Lọc trung vị chọn lọc 3x3"]
    FILL --> VD["[4a] V-Disparity: Weighted RANSAC + WLS hồi quy mặt đường d_g(v) = a*v + b"]
    FILL --> UD["[4b] U-Disparity: Trừ mặt đất + Morph Close 3x5 + Connected Components"]
    VD --> TRI["[5] Tam giác hóa hình học giao cực Z = f*B / (d + d_offs)"]
    UD --> TRI
    TRI --> OUT["Đầu ra: Bản đồ chiều sâu, Mặt nạ Ground/Obstacle & Danh sách Obstacle3D[]"]
```

### Tóm tắt Cơ sở Toán học

1. **Census Transform & Chi phí Hamming (`census.py`):**
   - Mã hóa tương quan thứ tự cường độ lân cận $W \times W$ quanh pixel tâm $p$ thành chuỗi bit $B(p) = \bigotimes_{q \in \mathcal{N}(p)} \mathbb{I}[I(q) < I(p)]$. Chi phí khớp tại độ lệch $d$ là khoảng cách Hamming $C_L(y, x, d) = \text{popcount}\big(B_L(y, x) \oplus B_R(y, x - d)\big)$ tăng tốc bằng bảng tra `LUT16`.
2. **Quy hoạch động Semi-Global Matching (`sgm.py`):**
   - Tích lũy chi phí theo từng hướng $\mathbf{r} \in \{4, 8\}$:

     $$
     L_{\mathbf{r}}(\mathbf{p}, d) = C(\mathbf{p}, d) + \min\Big(L_{\mathbf{r}}(\mathbf{p}-\mathbf{r}, d),\; L_{\mathbf{r}}(\mathbf{p}-\mathbf{r}, d \pm 1) + P_1,\; \min_k L_{\mathbf{r}}(\mathbf{p}-\mathbf{r}, k) + P_2\Big) - \min_k L_{\mathbf{r}}(\mathbf{p}-\mathbf{r}, k)
     $$
   - Tổng hợp toàn cục $S(\mathbf{p}, d) = \sum_{\mathbf{r}} L_{\mathbf{r}}(\mathbf{p}, d)$.
3. **Tinh chỉnh Sub-pixel & Kiểm tra Nhất quán Trái–Phải (`sgm.py`):**
   - Nội suy parabol quanh $d^* = \arg\min_d S(\mathbf{p}, d)$:

     $$
     d_{\text{sub}} = d^* - \frac{S(d^* + 1) - S(d^* - 1)}{2\big(S(d^* + 1) - 2S(d^*) + S(d^* - 1)\big)}
     $$
   - Loại bỏ điểm che khuất khi $|d_L(y, x) - d_R(y, x - \text{round}(d_L))| > \tau_{\text{LRC}}$.
4. **U/V-Disparity & Tam giác hóa 3D (`uv_disparity.py`, `pipeline.py`):**
   - Trong ảnh **V-Disparity** (histogram độ lệch theo từng hàng ảnh $v$), mặt phẳng đường ánh xạ thành đường thẳng $d_g(v) = a v + b$ (ước lượng bằng Weighted RANSAC + WLS). Các điểm thỏa $d(u, v) > d_g(v) + \Delta d$ được chiếu sang **U-Disparity** để gom cụm vật cản và tam giác hóa sang tọa độ 3D:

     $$
     Z = \frac{f_x \cdot B}{d + d_{\text{offs}}}, \qquad X = \frac{(u - c_x) Z}{f_x}, \qquad Y = \frac{(v - c_y) Z}{f_y}
     $$

---

<a id="cai-dat-va-quickstart"></a>
## Cài đặt & Quickstart 60 Giây

**Yêu cầu hệ thống:** `Python >= 3.11` (chỉ phụ thuộc `numpy`, `scipy`, `opencv-python-headless`, `matplotlib`).

```bash
# 1. Cài đặt gói ở chế độ phát triển kèm pytest
pip install -e ".[dev]"

# 2. Sinh cặp ảnh lập thể tổng hợp có lệch phơi sáng (gain=1.10, bias=+10) kèm GT 3D
stereo-sgm-obstacle synth --out outputs/synth --seed 42 --noise-std 1.0 --right-gain 1.10 --right-bias 10.0

# 3. Chạy toàn bộ pipeline Census + 8-path SGM + LRC + Subpixel + U/V-Disparity
stereo-sgm-obstacle run --out outputs/run --num-paths 8
```

### Tái lập Toàn bộ Benchmark Middlebury 2003 & 4 Ảnh Kiểm chứng

```bash
# 1. Tải & xác thực 8/8 mã băm SHA-256 duy nhất cho Middlebury Stereo 2003 (cones, teddy)
stereo-sgm-obstacle download --out data/real_stereo

# 2. Chạy đầy đủ ma trận Ablation 4 phương pháp x 4 cảnh -> outputs/ablation_results.{json,csv}
stereo-sgm-obstacle eval --data-dir data/real_stereo --out outputs

# 3. Tái sinh tất định cả 4 ảnh kiểm chứng độ phân giải cao (DPI >= 150) -> docs/assets/
stereo-sgm-obstacle visualize --data-dir data/real_stereo --results docs/results/ablation_results.json --out docs/assets
```

---

<a id="tham-chieu-cli"></a>
## Tham chiếu Lệnh CLI

Tất cả lệnh và cờ dưới đây được đối chiếu trực tiếp từ `stereo-sgm-obstacle <command> --help` (`src/stereo_sgm_obstacle/cli.py`):

| Lệnh | Mục đích | Các cờ chính & Tùy chọn |
| :--- | :--- | :--- |
| `stereo-sgm-obstacle --version` | Hiển thị phiên bản gói (`0.1.0`) | `--version` |
| `stereo-sgm-obstacle synth` | Sinh cặp ảnh lập thể tổng hợp kèm GT disparity & 3D boxes | `--out` / `--output-dir`, `--seed`, `--noise-std`, `--right-gain`, `--right-bias` |
| `stereo-sgm-obstacle run` | Chạy đầy đủ Census + SGM + LRC + Subpixel + U/V-Disparity | `--left`, `--right`, `--out` / `--output-dir`, `--max-disparity`, `--census-window {5,7}`, `--p1`, `--p2`, `--num-paths {4,8}`, `--no-lrc`, `--no-subpixel`, `--no-fill`, `--adaptive-p2`, `--fx`, `--fy`, `--cx`, `--cy`, `--baseline`, `--seed`, `--noise-std`, `--right-gain`, `--right-bias` |
| `stereo-sgm-obstacle eval` | Chạy ma trận Ablation 4 phương pháp × 4 cảnh (Synthetic + Middlebury) | `--data-dir` / `--dataset-dir`, `--out` / `--output-dir`, `--synthetic-only`, `--seed` |
| `stereo-sgm-obstacle download` | Tải & xác thực SHA-256 tập ảnh thực tế Middlebury Stereo 2003 | `--out` / `--dest`, `--force` |
| `stereo-sgm-obstacle visualize` | Sinh 4 ảnh kiểm chứng PNG trực tiếp từ `ablation_results.json` | `--data-dir`, `--results`, `--out` / `--output-dir`, `--seed`, `--dpi` |

---

<a id="thuc-nghiem-va-ablation"></a>
## Thực nghiệm Định lượng & Nghiên cứu Ablation

Toàn bộ số liệu dưới đây khớp chính xác **100.0%** với [`docs/results/ablation_results.json`](docs/results/ablation_results.json) và [`docs/results/ablation_results.csv`](docs/results/ablation_results.csv). Xem bảng manifest SHA-256 chi tiết 8 tệp Middlebury tại [`docs/evaluation.md`](docs/evaluation.md).

### 1. Bảng Đối sánh Nổi bật (`SAD Baseline` vs. `Full SGM Pipeline`)

| Cảnh đánh giá | SAD MAE (px) | SAD Bad-2.0 (%) | Full MAE (px) | Full Bad-2.0 (%) | Full Bad-3.0 (%) | Ground F1 | Obstacle F1 | Vật cản 3D |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `synthetic_clean` (`320×240`) | `0.4774` | `1.694` | **`0.2109`** | **`0.425`** | **`0.344`** | **`0.9426`** | **`0.8872`** | **`4 / 4`** |
| `synthetic_illum_shift` (`gain 1.10, bias +10`) | `17.6760` | `88.297` | **`0.2589`** | **`0.500`** | **`0.410`** | **`0.9438`** | **`0.8853`** | **`4 / 4`** |
| `middlebury_cones` (`450×375` real) | `3.8662` | `23.650` | **`0.8139`** | **`7.776`** | **`6.656`** | — | — | — |
| `middlebury_teddy` (`450×375` real) | `4.3508` | `26.511` | **`0.9785`** | **`8.291`** | **`5.310`** | — | — | — |

### 2. Bảng Ablation Đầy đủ 16 Dòng (4 Phương pháp × 4 Cảnh)

| Cảnh | Phương pháp | MAE (px) | RMSE (px) | Bad-1.0 (%) | Bad-2.0 (%) | Bad-3.0 (%) | Ground IoU | Ground F1 | Obs IoU | Obs F1 | Obs Count | Runtime (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `synthetic_clean` | SAD Baseline | `0.4774` | `2.3954` | `2.278` | `1.694` | `1.393` | — | — | — | — | — | `23.41` |
| `synthetic_clean` | Census Block | `0.4197` | `1.8673` | `2.315` | `1.587` | `1.165` | — | — | — | — | — | `74.33` |
| `synthetic_clean` | Census + SGM | `0.3147` | `0.9859` | `1.223` | `0.541` | `0.425` | — | — | — | — | — | `272.42` |
| `synthetic_clean` | **Census + SGM + LRC + Subpixel + UV-Disparity** | **`0.2109`** | **`0.8120`** | **`0.838`** | **`0.425`** | **`0.344`** | **`0.8915`** | **`0.9426`** | **`0.7972`** | **`0.8872`** | **`4`** | `566.08` |
| `synthetic_illum_shift` | SAD Baseline | `17.6760` | `22.9806` | `93.962` | `88.297` | `84.345` | — | — | — | — | — | `16.89` |
| `synthetic_illum_shift` | Census Block | `0.4392` | `1.8487` | `2.934` | `1.708` | `1.194` | — | — | — | — | — | `70.32` |
| `synthetic_illum_shift` | Census + SGM | `0.3530` | `1.0241` | `2.604` | `0.653` | `0.468` | — | — | — | — | — | `273.71` |
| `synthetic_illum_shift` | **Census + SGM + LRC + Subpixel + UV-Disparity** | **`0.2589`** | **`0.8885`** | **`1.648`** | **`0.500`** | **`0.410`** | **`0.8936`** | **`0.9438`** | **`0.7941`** | **`0.8853`** | **`4`** | `630.67` |
| `middlebury_cones` | SAD Baseline | `3.8662` | `9.9874` | `26.936` | `23.650` | `21.116` | — | — | — | — | — | `41.95` |
| `middlebury_cones` | Census Block | `3.2884` | `10.1158` | `15.793` | `14.833` | `13.900` | — | — | — | — | — | `271.36` |
| `middlebury_cones` | Census + SGM | `3.0850` | `10.1560` | `14.341` | `12.779` | `11.819` | — | — | — | — | — | `651.02` |
| `middlebury_cones` | **Census + SGM + LRC + Subpixel + UV-Disparity** | **`0.8139`** | **`2.5688`** | **`9.808`** | **`7.776`** | **`6.656`** | — | — | — | — | — | `1313.25` |
| `middlebury_teddy` | SAD Baseline | `4.3508` | `9.7747` | `30.245` | `26.511` | `23.806` | — | — | — | — | — | `40.92` |
| `middlebury_teddy` | Census Block | `3.7075` | `9.7103` | `20.825` | `18.426` | `16.813` | — | — | — | — | — | `248.31` |
| `middlebury_teddy` | Census + SGM | `3.1706` | `9.0828` | `17.156` | `14.325` | `13.047` | — | — | — | — | — | `641.77` |
| `middlebury_teddy` | **Census + SGM + LRC + Subpixel + UV-Disparity** | **`0.9785`** | **`3.7813`** | **`14.106`** | **`8.291`** | **`5.310`** | — | — | — | — | — | `1253.27` |

**Nhận xét kỹ thuật & Giới hạn thực tế:**
- **Đóng góp tuần tự rõ rệt:** `Census` giải quyết triệt để sai số lệch sáng (`17.6760 -> 0.4392 px`); `SGM` khử nhiễu vùng phẳng và biên vật thể; `LRC + Occlusion Fill + Parabolic Subpixel` tạo bước nhảy lớn nhất trên cảnh thật có che khuất mạnh (giảm MAE trên `cones` từ `3.0850` xuống `0.8139 px`, trên `teddy` từ `3.1706` xuống `0.9785 px`).
- **Đánh đổi tốc độ thuần Python/NumPy:** Pipeline đầy đủ 8 hướng chạy trong `566–631 ms` (`320×240`) và `1.25–1.31 s` (`450×375`) trên CPU thuần NumPy; trong triển khai thời gian thực tốc độ khung hình cao, có thể chuyển sang chế độ 4 hướng (`--num-paths 4`) hoặc port lõi quy hoạch động sang C++/SIMD.

![Tập ảnh kiểm chứng Synthetic và Middlebury Stereo 2003](docs/assets/01_stereo_contact_sheet.png)

![Biểu đồ định lượng Ablation MAE, Bad-2.0%, Bad-3.0% và Runtime](docs/assets/04_ablation_metrics_chart.png)

---

<a id="cau-truc-thu-muc"></a>
## Cấu trúc Thư mục & Kiểm thử

```text
stereo-sgm-obstacle/
├── pyproject.toml                                 # Cấu hình gói thuần cổ điển, MIT license & CLI entrypoint
├── .gitignore                                     # Loại trừ data/, outputs/, .venv/; giữ docs/assets/ & docs/results/
├── README.md                                      # Tài liệu tổng quan dự án
├── docs/
│   ├── plan.md                                    # Kiến trúc kỹ thuật & công thức toán học 5 giai đoạn
│   ├── evaluation.md                              # Báo cáo định lượng 16 dòng & manifest SHA-256 Middlebury
│   ├── assets/
│   │   ├── 01_stereo_contact_sheet.png
│   │   ├── 02_disparity_ablation_comparison.png
│   │   ├── 03_uv_disparity_obstacles_3d.png
│   │   └── 04_ablation_metrics_chart.png
│   └── results/
│       ├── ablation_results.csv
│       └── ablation_results.json
├── src/
│   └── stereo_sgm_obstacle/
│       ├── __init__.py                            # Public API & __version__ = "0.1.0"
│       ├── cli.py                                 # CLI: synth, run, eval, download, visualize
│       ├── config.py                              # Tham số camera, Census, SGM và U/V-Disparity
│       ├── types.py                               # Cấu trúc dữ liệu Obstacle3D, PipelineOutput
│       ├── rectification.py                       # Hiệu chỉnh hình học giao cực (Stereo Rectification)
│       ├── synthetic.py                           # Bộ sinh cặp stereo tổng hợp có Z-buffer & GT 3D
│       ├── baseline.py                            # Baseline SAD Block Matching
│       ├── census.py                              # Census Transform (5x5/7x7) & LUT16 Hamming Cost Volume
│       ├── sgm.py                                 # 4/8-path SGM DP, LRC, Parabolic Subpixel & Occlusion Fill
│       ├── uv_disparity.py                        # V-Disparity Weighted RANSAC/WLS & U-Disparity Segmentation
│       ├── pipeline.py                            # Ghép nối end-to-end & tam giác hóa 3D
│       ├── datasets.py                            # Tải & kiểm chứng 8/8 SHA-256 Middlebury Stereo 2003
│       ├── metrics.py                             # MAE, RMSE, Bad-1/2/3%, Ground/Obstacle IoU & F1
│       ├── evaluation.py                          # Bộ benchmark Ablation 16 dòng xuất JSON/CSV
│       └── visualization.py                       # Sinh 4 ảnh kiểm chứng PNG độ phân giải cao
└── tests/
    ├── test_smoke.py                              # Smoke CLI & Zero-AI AST / pyproject.toml guard
    ├── test_phase2.py                             # Kiểm thử synthetic stereo, SAD baseline & metrics
    ├── test_phase3.py                             # Kiểm thử Census, SGM, LRC, Subpixel & U/V-Disparity
    ├── test_phase4.py                             # Kiểm thử datasets Middlebury SHA-256 & ablation eval
    └── test_phase5.py                             # Kiểm thử 4 ảnh PNG & tính nhất quán JSON/CSV/docs/README
```

### Chạy Bộ Kiểm thử (`pytest`)

```bash
pytest -v
```

Bộ kiểm thử gồm **32 test cases** xác thực: Zero-AI AST & `pyproject.toml` guard, độ chính xác Census/SGM/LRC/Subpixel, phân đoạn mặt đường & vật cản 3D U/V-Disparity, tính toàn vẹn 8/8 tệp Middlebury và **đối chiếu tự động 100% số liệu & ảnh nhúng giữa `ablation_results.json`, `ablation_results.csv`, `docs/evaluation.md` và `README.md`**.

---

<a id="du-lieu-va-trich-dan"></a>
## Bản quyền, Dữ liệu & Trích dẫn Học thuật

- **Bản quyền mã nguồn:** Phân phối theo giấy phép **MIT License** (khai báo trong [`pyproject.toml`](pyproject.toml)).
- **Middlebury Stereo 2003** (`cones`, `teddy` — quarter-size `450×375`): Cho phép sử dụng và công bố ảnh cùng bản đồ disparity kèm trích dẫn học thuật:
  D. Scharstein & R. Szeliski (2003). *High-Accuracy Stereo Depth Maps Using Structured Light*. IEEE CVPR 2003.
- **Middlebury Stereo 2014 (`Adirondack-perfect`, tùy chọn đánh giá 3D hiệu chuẩn):**
  D. Scharstein, H. Hirschmüller, Y. Kitajima, G. Krathwohl, N. Nešić, X. Wang, & P. Westling (2014). *High-Resolution Stereo Datasets with Subpixel-Accurate Ground Truth*. GCPR 2014.
- **Semi-Global Matching (SGM):**
  H. Hirschmüller (2008). *Stereo Processing by Semiglobal Matching and Mutual Information*. IEEE TPAMI, 30(2), 328–341.
- **U/V-Disparity Ground & Obstacle Modeling:**
  R. Labayrade, D. Aubert, & J.-P. Tarel (2002). *Real Time Obstacle Detection in Stereovision on Non Flat Road Geometry Through "V-disparity" Representation*. IEEE Intelligent Vehicle Symposium (IV 2002).
