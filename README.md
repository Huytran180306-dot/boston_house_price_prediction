# Dự đoán giá nhà Boston – MLP (PyTorch) vs. Hồi quy truyền thống

[![CI](https://github.com/Huytran180306-dot/boston_house_price_prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Huytran180306-dot/boston_house_price_prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-MLP-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-LR%20%7C%20DT%20%7C%20RF-F7931E?logo=scikitlearn&logoColor=white)

Dự án học phần **Máy học (Machine Learning)**. Mục tiêu là dự đoán giá nhà (`MEDV`, đơn vị nghìn USD) trên bộ
dữ liệu **Boston Housing** bằng **mạng nơ-ron nhiều lớp (MLP) viết bằng PyTorch**, sau đó so sánh với ba mô hình hồi
quy truyền thống của **scikit-learn**: **Linear Regression, Decision Tree và Random Forest**.

Project đi qua **đầy đủ 12 bước của quy trình học máy** – từ kiểm tra dữ liệu, EDA, tiền xử lý chống rò rỉ dữ liệu,
tinh chỉnh siêu tham số bằng kiểm định chéo, đánh giá trên tập test độc lập, phân tích lỗi, giải thích mô hình đến
lưu mô hình và dự đoán dữ liệu mới – với mã nguồn mô-đun hoá, cấu hình tập trung, kiểm thử tự động và cấu hình sẵn cho
VS Code.

## Mục lục

1. [Kết quả chính](#1-kết-quả-chính)
2. [Quy trình học máy (12 bước)](#2-quy-trình-học-máy-12-bước)
3. [Cấu trúc thư mục](#3-cấu-trúc-thư-mục)
4. [Cài đặt & chạy trên VS Code](#4-cài-đặt--chạy-trên-vs-code)
5. [Cấu hình thí nghiệm](#5-cấu-hình-thí-nghiệm)
6. [Mô hình](#6-mô-hình)
7. [Phân tích kết quả](#7-phân-tích-kết-quả)
8. [Kết luận & hướng phát triển](#8-kết-luận--hướng-phát-triển)
9. [Tái lập kết quả & kiểm thử](#9-tái-lập-kết-quả--kiểm-thử)
10. [Làm việc với Git & GitHub](#10-làm-việc-với-git--github)
11. [Lưu ý về dữ liệu](#11-lưu-ý-về-dữ-liệu)

---

## 1. Kết quả chính

Tập test gồm 102 căn (20%, chia tầng theo giá, **chưa từng dùng khi huấn luyện/tinh chỉnh**); CV = kiểm định chéo
5-fold trên tập train (404 căn) với siêu tham số tốt nhất.

| Mô hình | RMSE ↓ | MAE ↓ | MAPE (%) ↓ | R² ↑ | CV RMSE (TB ± std) ↓ | CV R² ↑ | Thời gian train |
|---|---|---|---|---|---|---|---|
| **MLP (PyTorch)** | **4.168** | **2.273** | **9.86** | **0.830** | 3.409 ± 0.379 | 0.844 | 0.99 s |
| Random Forest | 4.320 | 2.318 | 9.98 | 0.817 | **3.188 ± 0.358** | **0.871** | 0.33 s |
| Linear Regression | 5.174 | 3.243 | 13.14 | 0.738 | 4.169 ± 0.325 | 0.778 | 0.01 s |
| Decision Tree | 5.642 | 3.382 | 16.35 | 0.688 | 4.108 ± 0.858 | 0.787 | 0.01 s |

![So sánh hiệu năng trên tập test](reports/figures/evaluation/metrics_comparison.png)

**Tóm tắt:**

- **Mô hình phi tuyến vượt trội:** MLP và Random Forest giảm RMSE 16–19% so với Linear Regression.
- **MLP tốt nhất trên tập test** (R² = 0.830), nhưng **Random Forest tốt nhất theo kiểm định chéo** và ổn định hơn.
- Phần lớn sai số đến từ **6 căn có giá bị chặn ở 50** trong tập test; khi bỏ các căn này, Random Forest dẫn đầu rõ rệt
  (RMSE 2.26, R² 0.916) so với MLP (RMSE 2.85, R² 0.867) – xem [mục 7](#7-phân-tích-kết-quả).
- Mô hình triển khai mặc định (`src/predict.py`) là **Random Forest** – được chọn theo CV RMSE, *không* dùng tập test để chọn.

---

## 2. Quy trình học máy (12 bước)

```mermaid
flowchart LR
    A["1. Đọc & kiểm tra<br/>dữ liệu"] --> B["2. EDA"]
    B --> C["3. Làm sạch"]
    C --> D["4. Chia train/test<br/>80/20, chia tầng"]
    D --> E["5. Tiền xử lý<br/>log1p + chuẩn hoá"]
    E --> F["6. Xây dựng<br/>4 mô hình"]
    F --> G["7. GridSearchCV<br/>5-fold"]
    G --> H["8. Huấn luyện lại<br/>trên toàn bộ train"]
    H --> I["9. Đánh giá<br/>trên tập test"]
    I --> J["10. Kiểm định chéo<br/>& so sánh"]
    J --> K["11. Giải thích<br/>mô hình"]
    K --> L["12. Lưu mô hình<br/>& báo cáo"]
```

| # | Bước | Thực hiện ở | Kết quả |
|---|---|---|---|
| 1 | Đọc & kiểm tra chất lượng dữ liệu (thiếu, trùng, ngoại lai, giá trị bị chặn) | `src/data/load.py` | `reports/metrics/data_quality.json` |
| 2 | Khám phá dữ liệu (phân phối, tương quan, VIF, quan hệ phi tuyến, ngoại lai) | `notebooks/01_eda.ipynb`, `src/visualization/eda_plots.py` | `reports/figures/eda/` |
| 3 | Làm sạch (trùng lặp, nhãn thiếu, tuỳ chọn bỏ `MEDV = 50`, bỏ cột) | `src/data/preprocess.py` → `clean_data` | |
| 4 | Chia train/test 80/20, **chia tầng theo phân vị giá** | `split_data` | `data/processed/` |
| 5 | Tiền xử lý: `SimpleImputer` → `log1p(CRIM, LSTAT)` → `StandardScaler`, **fit trong Pipeline** | `build_preprocessor` | |
| 6 | Xây dựng mô hình: MLP PyTorch (API scikit-learn) + LR, DT, RF | `src/models/` | |
| 7 | Tinh chỉnh siêu tham số: `GridSearchCV`, KFold 5, tối ưu RMSE | `src/training/tuning.py` | `reports/metrics/tuning_top5.csv` |
| 8 | Huấn luyện lại cấu hình tốt nhất trên toàn bộ tập train (MLP có early stopping) | `src/training/train.py` | `mlp_learning_curve.png` |
| 9 | Đánh giá trên tập test: MSE, RMSE, MAE, MAPE, R² | `src/evaluation/` | `test_metrics.csv`, `predicted_vs_actual.png`, `residuals.png` |
| 10 | Kiểm định chéo 5-fold để đo độ ổn định, so sánh, chọn mô hình | `cross_validate_models` | `cv_folds.csv`, `metrics_comparison.csv` |
| 11 | Giải thích mô hình bằng permutation importance (dùng được cho cả MLP) | `permutation_importance_frame` | `permutation_importance.png` |
| 12 | Lưu mô hình, metadata và báo cáo tóm tắt; dự đoán dữ liệu mới | `src/pipeline.py`, `src/predict.py` | `models/`, `reports/metrics/summary.md` |

---

## 3. Cấu trúc thư mục

```text
boston_house_price_prediction/
├── .github/workflows/ci.yml        # GitHub Actions: tự chạy pytest + pipeline nhanh mỗi lần push
├── .vscode/                        # cấu hình VS Code dùng chung cho project
│   ├── settings.json               #   interpreter .venv, pytest, notebook chạy từ thư mục gốc
│   ├── launch.json                 #   F5: chạy pipeline / chạy nhanh / dự đoán / file đang mở
│   ├── tasks.json                  #   Run Task: cài môi trường, chạy pipeline, chạy test
│   └── extensions.json             #   extension khuyên dùng (Python, Jupyter, Ruff…)
├── configs/
│   └── config.yaml                 # MỌI siêu tham số, đường dẫn, lưới tinh chỉnh, chế độ chạy nhanh
├── data/
│   ├── raw/BostonHousing.csv       # dữ liệu gốc (không chỉnh sửa)
│   ├── processed/                  # train.csv / test.csv (tạo khi chạy, không đưa lên git)
│   ├── sample/sample_houses.csv    # 5 căn mẫu để demo dự đoán
│   └── README.md                   # từ điển dữ liệu, nguồn gốc, lưu ý
├── docs/
│   └── report.md                   # báo cáo học phần (phương pháp, kết quả, thảo luận)
├── models/                         # mô hình đã huấn luyện (tạo khi chạy, không đưa lên git)
├── notebooks/
│   ├── 01_eda.ipynb                # khám phá dữ liệu → quyết định tiền xử lý
│   └── 02_modeling.ipynb           # MLP PyTorch, tinh chỉnh, đánh giá, so sánh, kết luận
├── reports/
│   ├── figures/eda/                # 6 biểu đồ EDA
│   ├── figures/evaluation/         # 6 biểu đồ đánh giá & so sánh
│   └── metrics/                    # bảng kết quả CSV/JSON + summary.md tự sinh
├── scripts/
│   ├── setup_env.bat               # Windows: tạo .venv + cài thư viện (nhấp đúp là chạy)
│   └── run_all.bat                 # Windows: test → pipeline → dự đoán mẫu
├── src/                            # mã nguồn chính (package Python)
│   ├── config.py                   #   đọc config.yaml, chế độ --quick
│   ├── utils.py                    #   seed, logger, đo thời gian, lưu JSON
│   ├── data/
│   │   ├── load.py                 #   đọc CSV, kiểm tra schema, báo cáo chất lượng
│   │   └── preprocess.py           #   làm sạch, chia tầng, bộ tiền xử lý (ColumnTransformer)
│   ├── models/
│   │   ├── mlp.py                  #   MLPNet (nn.Module) + TorchMLPRegressor (fit/predict, early stopping)
│   │   └── traditional.py          #   LR, DT, RF + danh mục mô hình
│   ├── training/
│   │   ├── tuning.py               #   Pipeline + GridSearchCV
│   │   └── train.py                #   huấn luyện toàn bộ mô hình
│   ├── evaluation/
│   │   ├── metrics.py              #   MSE, RMSE, MAE, MAPE, R²
│   │   └── compare.py              #   đánh giá test, kiểm định chéo, permutation importance, bảng so sánh
│   ├── visualization/
│   │   ├── style.py                #   phong cách & bảng màu thống nhất (an toàn cho người mù màu)
│   │   ├── eda_plots.py            #   biểu đồ EDA
│   │   └── eval_plots.py           #   biểu đồ đánh giá
│   ├── pipeline.py                 #   điều phối 12 bước
│   └── predict.py                  #   CLI dự đoán dữ liệu mới
├── tests/                          # 34 kiểm thử pytest (dữ liệu, mô hình, độ đo, end-to-end)
├── main.py                         # điểm chạy chính: python main.py
├── requirements.txt                # thư viện cần cài
├── pyproject.toml                  # cấu hình pytest, ruff
├── .gitignore / .gitattributes / .editorconfig
└── README.md
```

So với cấu trúc tối giản (một file cho mỗi phần), project tách rõ **cấu hình – dữ liệu – mô hình – huấn luyện – đánh
giá – trực quan hoá**, có **kiểm thử tự động**, **CI**, **notebook đã chạy sẵn kết quả**, **báo cáo** và **cấu hình VS Code**.

---

## 4. Cài đặt & chạy trên VS Code

### Yêu cầu

- Python **3.10 trở lên** (khuyến nghị **3.12**), Git, VS Code với extension **Python** và **Jupyter**.

### Bước 1 – Lấy mã nguồn

```bash
git clone https://github.com/Huytran180306-dot/boston_house_price_prediction.git
cd boston_house_price_prediction
code .
```

### Bước 2 – Tạo môi trường ảo và cài thư viện

**Windows** – chọn một trong ba cách:

- Nhấp đúp `scripts\setup_env.bat`, hoặc
- Trong VS Code: **Terminal → Run Task… → “Cài đặt môi trường (.venv + requirements)”**, hoặc
- Gõ lệnh trong terminal:

  ```powershell
  py -3.12 -m venv .venv
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
  ```

**macOS / Linux:**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Sau đó trong VS Code chọn trình thông dịch `.venv` (**Ctrl+Shift+P → Python: Select Interpreter**). File
`.vscode/settings.json` đã trỏ sẵn tới `.venv`.

### Bước 3 – Chạy

| Việc cần làm | Lệnh | Trong VS Code |
|---|---|---|
| Chạy toàn bộ pipeline (~2 phút) | `python main.py` | **F5** → “1. Chạy toàn bộ pipeline” hoặc **Ctrl+Shift+B** |
| Chạy nhanh để kiểm tra (~20 giây) | `python main.py --quick` | F5 → “2. Chạy nhanh” |
| Bỏ qua vẽ EDA | `python main.py --skip-eda` | |
| Dự đoán dữ liệu mới | `python -m src.predict --input data/sample/sample_houses.csv --model all` | F5 → “3. Dự đoán dữ liệu mẫu” |
| Chạy kiểm thử | `python -m pytest` | Tab **Testing** (biểu tượng ống nghiệm) |
| Xem phân tích từng bước | mở `notebooks/01_eda.ipynb`, `02_modeling.ipynb` | chọn kernel `.venv` → **Run All** |

Kết quả của `main.py`: biểu đồ trong `reports/figures/`, bảng số liệu trong `reports/metrics/` (xem nhanh
`reports/metrics/summary.md`), mô hình trong `models/`, log trong `logs/pipeline.log`.

Ví dụ dự đoán:

```text
$ python -m src.predict --input data/sample/sample_houses.csv --model all
   pred_mlp  pred_linear_regression  pred_decision_tree  pred_random_forest  MEDV_thuc_te
0     10.31                    7.79                5.65                7.52          10.4
1     18.64                   16.34               20.74               20.88          17.5
2     25.05                   19.66               22.13               21.00          21.7
3     27.63                   32.33               24.23               27.64          27.9
4     40.33                   32.92               37.48               40.12          39.8
```

---

## 5. Cấu hình thí nghiệm

Mọi tham số nằm trong [`configs/config.yaml`](configs/config.yaml) – **không cần sửa code** để thử nghiệm:

| Mục | Ý nghĩa | Mặc định |
|---|---|---|
| `seed` | hạt giống ngẫu nhiên chung (numpy, torch, sklearn) | `42` |
| `data.test_size`, `data.stratify_bins` | tỉ lệ tập test, số khoảng phân vị để chia tầng | `0.2`, `5` |
| `data.drop_features` | bỏ bớt cột, ví dụ `[B]` | `[]` |
| `data.remove_censored_target` | bỏ 16 dòng `MEDV = 50` | `false` |
| `preprocessing.log_transform` | các cột áp dụng `log1p` | `[CRIM, LSTAT]` |
| `preprocessing.scaler` | `standard` / `minmax` / `robust` | `standard` |
| `cv.n_splits` | số fold kiểm định chéo | `5` |
| `models.<tên>.params` | tham số cố định của mô hình | xem file |
| `models.<tên>.param_grid` | lưới GridSearchCV (để trống = không tinh chỉnh) | xem file |
| `quick_mode` | ghi đè khi chạy `--quick` (ít epoch, lưới nhỏ) | |

---

## 6. Mô hình

### MLP bằng PyTorch (`src/models/mlp.py`)

- **Kiến trúc:** `13 → [Linear → ReLU → Dropout] × số lớp ẩn → Linear → 1`, khởi tạo Kaiming.
- **Huấn luyện:** `DataLoader` mini-batch 32 (xáo trộn), hàm mất mát **MSE**, tối ưu **Adam** + weight decay (L2),
  `ReduceLROnPlateau`, **early stopping** (patience 40) trên 15% tập train tách làm validation, khôi phục trọng số tốt nhất;
  biến mục tiêu được chuẩn hoá khi huấn luyện và đổi ngược khi dự đoán.
- **Tương thích scikit-learn:** `TorchMLPRegressor` có `fit/predict/get_params` nên dùng chung `Pipeline`, `GridSearchCV`,
  `cross_validate`, `permutation_importance` với các mô hình khác → **cùng một quy trình so sánh công bằng**.
- **Lưu/nạp chuẩn PyTorch:** `save_checkpoint()` / `load_checkpoint()` (`state_dict` + siêu tham số).

### Siêu tham số được chọn (GridSearchCV 5-fold)

| Mô hình | Lưới tìm kiếm | Tốt nhất |
|---|---|---|
| MLP (PyTorch) | lớp ẩn {[64,32], [128,64], [128,64,32]} × dropout {0, 0.1} × lr {1e-3, 3e-3} – 12 cấu hình | `[64, 32]`, dropout 0, lr 0.001 (3 009 tham số, dừng ở epoch 76/116) |
| Linear Regression | – | mặc định |
| Decision Tree | max_depth × min_samples_split × min_samples_leaf – 84 cấu hình | max_depth 6, min_samples_split 10, min_samples_leaf 4 |
| Random Forest (300 cây) | max_depth × min_samples_leaf × max_features – 18 cấu hình | max_depth None, min_samples_leaf 1, max_features 0.5 |

---

## 7. Phân tích kết quả

| Đường cong học của MLP | Dự đoán vs. thực tế (tập test) |
|---|---|
| ![Learning curve](reports/figures/evaluation/mlp_learning_curve.png) | ![Predicted vs actual](reports/figures/evaluation/predicted_vs_actual.png) |
| **Độ ổn định qua 5 fold** | **Độ quan trọng đặc trưng** |
| ![CV](reports/figures/evaluation/cv_rmse_distribution.png) | ![Permutation importance](reports/figures/evaluation/permutation_importance.png) |

**Ảnh hưởng của giá trị bị chặn `MEDV = 50`** (6 căn trong tập test, phân tích ở `notebooks/02_modeling.ipynb`):

| Mô hình | RMSE (toàn bộ test) | R² (toàn bộ test) | RMSE (bỏ MEDV = 50) | R² (bỏ MEDV = 50) |
|---|---|---|---|---|
| MLP (PyTorch) | 4.168 | 0.830 | 2.853 | 0.867 |
| Random Forest | 4.320 | 0.817 | **2.263** | **0.916** |
| Linear Regression | 5.174 | 0.738 | 3.405 | 0.810 |
| Decision Tree | 5.642 | 0.688 | 3.904 | 0.751 |

Nhận xét chính:

- `LSTAT` (tỉ lệ dân thu nhập thấp) và `RM` (số phòng) là hai đặc trưng quan trọng nhất – khớp với EDA (tương quan −0.74 và +0.70).
- Hai căn `MEDV = 50` thuộc nhóm thị trấn `RAD = 24`/`TAX = 666` bị mọi mô hình dự đoán chỉ 20–30 nghìn USD, chiếm phần lớn RMSE.
  MLP thắng trên toàn bộ tập test chủ yếu nhờ ngoại suy được giá cao (> 45) cho vài căn bị chặn.
- Decision Tree dao động mạnh nhất giữa các fold (độ lệch chuẩn CV 0.86) – dấu hiệu quá khớp của một cây đơn lẻ.
- Biểu đồ EDA ở `reports/figures/eda/`, ví dụ ma trận tương quan:

  ![Correlation](reports/figures/eda/03_correlation_heatmap.png)

---

## 8. Kết luận & hướng phát triển

1. Với dữ liệu bảng nhỏ (506 dòng), **MLP (PyTorch) cạnh tranh ngang Random Forest** và vượt xa Linear Regression,
   Decision Tree – nhưng cần chuẩn hoá dữ liệu, tinh chỉnh và early stopping, đồng thời nhạy với cách chia dữ liệu.
2. **Random Forest là lựa chọn cân bằng nhất**: CV RMSE thấp nhất, ổn định, ít tiền xử lý, huấn luyện nhanh.
3. Đánh giá chỉ trên một lần chia train/test có thể gây hiểu nhầm – nên kết hợp **kiểm định chéo và phân tích lỗi**.

Hướng phát triển: kiểm định chéo lồng nhau (nested CV); Gradient Boosting (XGBoost/LightGBM); ensemble MLP + RF;
mô hình hồi quy cho biến bị chặn (censored/Tobit); bỏ cột `B` và đánh giá lại; triển khai API dự đoán (FastAPI).

Báo cáo đầy đủ: [`docs/report.md`](docs/report.md).

---

## 9. Tái lập kết quả & kiểm thử

- Mọi nguồn ngẫu nhiên được cố định bằng `seed: 42` (Python, NumPy, PyTorch, scikit-learn, DataLoader); PyTorch chạy
  1 luồng CPU để kết quả ổn định. Kết quả trên được tạo với Python 3.13, PyTorch 2.15, scikit-learn 1.9, NumPy 2.5,
  pandas 3.0; máy/phiên bản khác có thể chênh lệch nhỏ ở chữ số thập phân thứ 3 đối với MLP.
- `models/metadata.json` lưu lại cấu hình, phiên bản thư viện và kết quả của lần chạy.
- **34 kiểm thử** (`python -m pytest`): đọc & kiểm tra dữ liệu, chống rò rỉ dữ liệu khi tiền xử lý, kiến trúc & khả năng
  học của MLP, tính tái lập, lưu/nạp checkpoint, độ đo so với tính tay, chạy end-to-end và dự đoán.
- **GitHub Actions** (`.github/workflows/ci.yml`) tự chạy kiểm thử và pipeline nhanh mỗi lần push lên `main`.

---

## 10. Làm việc với Git & GitHub

```bash
git status                          # xem file thay đổi
git add .                           # đưa thay đổi vào vùng chuẩn bị
git commit -m "Mô tả thay đổi"      # tạo commit
git push                            # đẩy lên GitHub (nhánh main)

git checkout -b thu-nghiem-xgboost  # tạo nhánh mới để thử nghiệm
git push -u origin thu-nghiem-xgboost
```

Trong VS Code có thể làm tất cả bằng giao diện ở tab **Source Control** (Ctrl+Shift+G).
`.gitignore` đã loại `.venv/`, `models/`, `data/processed/`, `logs/` – các file tái tạo được bằng `python main.py`.

---

## 11. Lưu ý về dữ liệu

- Dữ liệu gốc: Harrison, D. & Rubinfeld, D. L. (1978). *Hedonic prices and the demand for clean air.* Journal of
  Environmental Economics and Management, 5(1), 81–102. Từ điển dữ liệu: [`data/README.md`](data/README.md).
- Cột `B` được xây dựng từ tỉ lệ cư dân da đen theo giả định mang tính phân biệt chủng tộc; scikit-learn đã gỡ hàm
  `load_boston` từ phiên bản 1.2 vì lý do này. Project giữ cột để bám đề bài; có thể bỏ bằng `data.drop_features: [B]`.
  **Không dùng mô hình này cho quyết định thực tế về nhà ở.**
