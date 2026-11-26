# BÁO CÁO HỌC PHẦN MÁY HỌC

## Dự đoán giá nhà Boston: so sánh mạng nơ-ron nhiều lớp (PyTorch) với các mô hình hồi quy truyền thống

| | |
|---|---|
| Sinh viên thực hiện | …………………………… |
| Mã số sinh viên | …………………………… |
| Lớp / Nhóm | …………………………… |
| Giảng viên hướng dẫn | …………………………… |
| Mã nguồn | https://github.com/Huytran180306-dot/boston_house_price_prediction |

---

## Tóm tắt

Báo cáo xây dựng mô hình dự đoán giá nhà trung vị (`MEDV`) của 506 khu dân cư vùng Boston từ 13 đặc trưng kinh tế –
xã hội. Mạng nơ-ron nhiều lớp (MLP) được cài đặt bằng PyTorch và so sánh với Linear Regression, Decision Tree và
Random Forest của scikit-learn trên **cùng một quy trình**: tiền xử lý trong `Pipeline` (chống rò rỉ dữ liệu), tinh
chỉnh siêu tham số bằng `GridSearchCV` 5-fold trên tập train, đánh giá một lần trên tập test độc lập (20%), kiểm định
chéo để đo độ ổn định và phân tích lỗi. Trên tập test, MLP đạt kết quả tốt nhất (RMSE = 4.17 nghìn USD, R² = 0.830),
theo sát là Random Forest (RMSE = 4.32, R² = 0.817); hai mô hình phi tuyến giảm sai số 16–19% so với Linear Regression
(RMSE = 5.17). Tuy nhiên Random Forest có sai số kiểm định chéo thấp nhất (3.19 so với 3.41 của MLP) và vượt trội rõ
khi loại các căn có giá bị chặn ở 50 nghìn USD (R² = 0.916 so với 0.867), nên được chọn làm mô hình triển khai.

---

## 1. Giới thiệu

### 1.1. Bài toán

Cho các đặc trưng của một khu dân cư (tỉ lệ tội phạm, số phòng trung bình, tỉ lệ dân thu nhập thấp…), dự đoán giá
trị trung vị của nhà có chủ ở `MEDV` (nghìn USD). Đây là bài toán **hồi quy có giám sát**.

### 1.2. Mục tiêu

1. Cài đặt mạng MLP bằng PyTorch cho bài toán hồi quy (kiến trúc, DataLoader, vòng lặp huấn luyện, early stopping).
2. Huấn luyện ba mô hình truyền thống: Linear Regression, Decision Tree, Random Forest.
3. So sánh công bằng các mô hình bằng MSE, RMSE, MAE, MAPE, R², kiểm định chéo và thời gian huấn luyện.
4. Thực hiện đầy đủ quy trình học máy và đảm bảo kết quả **tái lập được**.

---

## 2. Dữ liệu và khám phá dữ liệu

### 2.1. Mô tả dữ liệu

506 dòng × 14 cột số (13 đặc trưng + `MEDV`), nguồn Harrison & Rubinfeld (1978). Từ điển dữ liệu chi tiết ở
[`data/README.md`](../data/README.md).

### 2.2. Chất lượng dữ liệu

- Không có giá trị thiếu, không có dòng trùng lặp.
- **16 dòng `MEDV = 50.0`** – giá trị bị chặn trên khi thu thập (giá thật có thể cao hơn).
- Nhiều ngoại lai theo quy tắc 1.5×IQR ở `B` (77), `ZN` (68), `CRIM` (66), `RM` (30) – là giá trị thực, không phải lỗi.

### 2.3. Kết quả EDA chính ([`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb))

| Phát hiện | Bằng chứng | Quyết định |
|---|---|---|
| Thang đo các đặc trưng rất khác nhau | `NOX` 0.39–0.87, `TAX` 187–711 | Chuẩn hoá `StandardScaler` |
| `CRIM` lệch phải cực mạnh | skew = 5.22; sau `log1p` còn 1.27 | `log1p(CRIM)` |
| Quan hệ `LSTAT`–`MEDV` dạng cong | \|r\| tăng 0.738 → 0.811 sau `log1p` | `log1p(LSTAT)` |
| Đặc trưng tương quan mạnh nhất với giá | `LSTAT` (−0.74), `RM` (+0.70), `PTRATIO` (−0.51) | Kỳ vọng là đặc trưng quan trọng |
| Đa cộng tuyến | `RAD`–`TAX` r = 0.91; VIF(`TAX`) = 9.0, VIF(`RAD`) = 7.5 | Giữ đủ đặc trưng; giải thích bằng permutation importance |
| `MEDV` lệch phải, dữ liệu nhỏ | skew = 1.11 | Chia train/test **chia tầng theo 5 khoảng phân vị** của `MEDV` |
| Quan hệ phi tuyến | biểu đồ phân tán `LSTAT`, `RM` | Kỳ vọng RF, MLP tốt hơn LR |

![Phân phối MEDV](../reports/figures/eda/01_target_distribution.png)

![Tương quan với MEDV](../reports/figures/eda/04_target_correlations.png)

---

## 3. Phương pháp

### 3.1. Quy trình tổng thể

`Đọc & kiểm tra dữ liệu → EDA → làm sạch → chia train/test (80/20, chia tầng, seed 42) → tiền xử lý → xây dựng mô hình →
GridSearchCV 5-fold trên tập train → huấn luyện lại cấu hình tốt nhất trên toàn bộ tập train → đánh giá tập test →
kiểm định chéo & so sánh → permutation importance → lưu mô hình & báo cáo`.

Toàn bộ quy trình được cài đặt trong `src/pipeline.py` và chạy bằng một lệnh `python main.py`.

### 3.2. Tiền xử lý

`ColumnTransformer`: với `CRIM`, `LSTAT`: `SimpleImputer(median) → log1p → StandardScaler`; với 11 cột còn lại:
`SimpleImputer(median) → StandardScaler`. Bộ tiền xử lý luôn nằm trong `sklearn.Pipeline` cùng mô hình, nên khi kiểm
định chéo nó được fit lại trên từng fold train – **không rò rỉ thông tin** từ fold validation hay tập test.

### 3.3. Mạng nơ-ron nhiều lớp (MLP) – PyTorch

- **Kiến trúc** (`MLPNet`): `Linear(13, h₁) → ReLU → Dropout → … → Linear(h_k, 1)`, khởi tạo trọng số Kaiming.
- **Hàm mất mát:** MSE trên biến mục tiêu đã chuẩn hoá (z-score theo tập train), dự đoán được đổi ngược về nghìn USD.
- **Tối ưu:** Adam, learning rate 1e-3 hoặc 3e-3, weight decay 1e-4 (L2), mini-batch 32 qua `DataLoader` (xáo trộn mỗi epoch).
- **Điều chỉnh learning rate:** `ReduceLROnPlateau` (giảm một nửa khi validation loss chững lại).
- **Early stopping:** tách 15% tập train làm validation; dừng khi validation loss không giảm sau 40 epoch (tối đa 500)
  và khôi phục trọng số tốt nhất.
- **Tích hợp scikit-learn:** lớp `TorchMLPRegressor` cài `fit`/`predict`/`get_params` để dùng chung `Pipeline`,
  `GridSearchCV`, `cross_validate` với các mô hình truyền thống.

### 3.4. Mô hình truyền thống

| Mô hình | Đặc điểm | Lưới siêu tham số |
|---|---|---|
| Linear Regression | Bình phương tối thiểu, tuyến tính | – |
| Decision Tree | Một cây hồi quy | `max_depth` ∈ {3, 4, 5, 6, 8, 10, None}, `min_samples_split` ∈ {2, 5, 10}, `min_samples_leaf` ∈ {1, 2, 4, 8} |
| Random Forest | 300 cây, bagging + chọn ngẫu nhiên đặc trưng | `max_depth` ∈ {None, 10}, `min_samples_leaf` ∈ {1, 2, 4}, `max_features` ∈ {1.0, 0.5, sqrt} |
| MLP (PyTorch) | xem 3.3 | lớp ẩn ∈ {[64, 32], [128, 64], [128, 64, 32]}, dropout ∈ {0, 0.1}, lr ∈ {1e-3, 3e-3} |

### 3.5. Đánh giá

- **Độ đo:** MSE, RMSE, MAE (nghìn USD), MAPE (%), R².
- **Tập test độc lập** (102 căn) chỉ dùng một lần sau khi đã chọn xong siêu tham số.
- **Kiểm định chéo 5-fold** trên tập train (với siêu tham số tốt nhất) để đo mức trung bình và độ dao động.
- **Tiêu chí chọn mô hình triển khai:** CV RMSE trung bình nhỏ nhất (không dùng tập test để chọn).
- **Giải thích:** permutation importance trên tập test (RMSE tăng khi xáo trộn một đặc trưng).

---

## 4. Kết quả thực nghiệm

### 4.1. Siêu tham số tốt nhất

| Mô hình | Siêu tham số | CV RMSE khi tinh chỉnh |
|---|---|---|
| MLP (PyTorch) | lớp ẩn [64, 32], dropout 0.0, lr 0.001 – 3 009 tham số, epoch tốt nhất 76/116 | 3.409 |
| Linear Regression | mặc định | 4.169 |
| Decision Tree | `max_depth` 6, `min_samples_split` 10, `min_samples_leaf` 4 | 4.108 |
| Random Forest | `max_depth` None, `max_features` 0.5, `min_samples_leaf` 1 | 3.188 |

Năm cấu hình MLP tốt nhất có CV RMSE trong khoảng 3.41–3.45: MLP **không quá nhạy** với các lựa chọn trong lưới.

![Đường cong học MLP](../reports/figures/evaluation/mlp_learning_curve.png)

### 4.2. Kết quả trên tập test

| Mô hình | MSE | RMSE | MAE | MAPE (%) | R² | Thời gian train (s) |
|---|---|---|---|---|---|---|
| **MLP (PyTorch)** | **17.375** | **4.168** | **2.273** | **9.86** | **0.830** | 0.99 |
| Random Forest | 18.662 | 4.320 | 2.318 | 9.98 | 0.817 | 0.33 |
| Linear Regression | 26.767 | 5.174 | 3.243 | 13.14 | 0.738 | 0.01 |
| Decision Tree | 31.829 | 5.642 | 3.382 | 16.35 | 0.688 | 0.01 |

![So sánh trên tập test](../reports/figures/evaluation/metrics_comparison.png)

![Dự đoán vs thực tế](../reports/figures/evaluation/predicted_vs_actual.png)

### 4.3. Kiểm định chéo 5-fold (tập train)

| Mô hình | RMSE (TB ± std) | MAE (TB) | R² (TB ± std) |
|---|---|---|---|
| Random Forest | **3.188 ± 0.358** | **2.211** | **0.871 ± 0.008** |
| MLP (PyTorch) | 3.409 ± 0.379 | 2.460 | 0.844 ± 0.062 |
| Decision Tree | 4.108 ± 0.858 | 2.754 | 0.787 ± 0.052 |
| Linear Regression | 4.169 ± 0.325 | 3.103 | 0.778 ± 0.019 |

![Độ ổn định qua các fold](../reports/figures/evaluation/cv_rmse_distribution.png)

### 4.4. Phân tích lỗi – giá trị bị chặn `MEDV = 50`

Tập test chứa 6 căn `MEDV = 50`. Hai căn trong số đó (thuộc nhóm thị trấn `RAD = 24`, `TAX = 666`, `CRIM` ≈ 8–9) bị
mọi mô hình dự đoán chỉ khoảng 20–30 nghìn USD, đóng góp phần lớn RMSE.

| Mô hình | RMSE (toàn bộ) | R² (toàn bộ) | RMSE (bỏ MEDV = 50) | R² (bỏ MEDV = 50) | MAE (bỏ MEDV = 50) |
|---|---|---|---|---|---|
| MLP (PyTorch) | 4.168 | 0.830 | 2.853 | 0.867 | 1.888 |
| Random Forest | 4.320 | 0.817 | **2.263** | **0.916** | **1.706** |
| Linear Regression | 5.174 | 0.738 | 3.405 | 0.810 | 2.554 |
| Decision Tree | 5.642 | 0.688 | 3.904 | 0.751 | 2.852 |

### 4.5. Độ quan trọng đặc trưng

![Permutation importance](../reports/figures/evaluation/permutation_importance.png)

`LSTAT` có ảnh hưởng lớn ở cả bốn mô hình; `RM` rất quan trọng với MLP, Decision Tree và Random Forest. Linear
Regression dựa nhiều vào `RAD`; MLP sử dụng thông tin trải trên nhiều đặc trưng phụ (`RAD`, `CRIM`, `DIS`, `AGE`, `TAX`),
còn Decision Tree gần như chỉ dùng `RM` và `LSTAT`.

---

## 5. Thảo luận

1. **Phi tuyến là yếu tố quyết định.** Quan hệ cong giữa giá với `LSTAT`, `RM` và tương tác giữa các đặc trưng khiến
   Linear Regression bị lệch có hệ thống ở vùng giá cao; MLP và Random Forest nắm bắt được các quan hệ này.
2. **MLP vs. Random Forest.** MLP thắng trên tập test chủ yếu nhờ khả năng *ngoại suy*: nó dự đoán được giá trên 45
   cho vài căn bị chặn, trong khi Random Forest dự đoán bằng trung bình các giá trong lá nên kéo các căn đắt về phía
   trung bình. Khi loại giá trị bị chặn, hoặc xét kiểm định chéo, Random Forest tốt hơn và ổn định hơn.
3. **Tính ổn định.** Một tập test 102 mẫu cho kết quả phụ thuộc cách chia; kiểm định chéo cho thấy Decision Tree dao
   động mạnh nhất (std 0.86) – đặc trưng của một cây đơn lẻ dễ quá khớp; Random Forest giảm phương sai nhờ lấy trung bình
   nhiều cây.
4. **Chi phí.** MLP cần chuẩn hoá dữ liệu, chuẩn hoá biến mục tiêu, nhiều siêu tham số và early stopping; thời gian
   huấn luyện lớn nhất (≈ 1 s so với 0.3 s của Random Forest với 300 cây). Với dữ liệu bảng nhỏ, mô hình dạng cây
   thường là lựa chọn mặc định hợp lý; MLP phát huy lợi thế khi dữ liệu lớn hơn hoặc cần kết hợp với dữ liệu phi cấu trúc.
5. **Hạn chế.** Siêu tham số MLP được chọn trên lưới nhỏ; kết quả MLP có thể chênh lệch nhẹ giữa các máy/phiên bản
   thư viện; dữ liệu cũ (1970) và chứa cột `B` có vấn đề đạo đức nên mô hình chỉ mang tính học thuật.

---

## 6. Kết luận và hướng phát triển

- Đã xây dựng hoàn chỉnh quy trình học máy cho bài toán dự đoán giá nhà Boston, với MLP bằng PyTorch được tích hợp vào
  cùng hệ sinh thái đánh giá của scikit-learn để so sánh công bằng.
- **MLP (PyTorch)**: tốt nhất trên tập test (RMSE 4.17, R² 0.830). **Random Forest**: tốt nhất theo kiểm định chéo
  (RMSE 3.19) và trên dữ liệu không bị chặn (R² 0.916) – được chọn làm mô hình triển khai.
- Hai mô hình phi tuyến giảm 16–19% RMSE so với Linear Regression; Decision Tree đơn lẻ kém nhất và kém ổn định nhất.

**Hướng phát triển:** nested cross-validation; Gradient Boosting (XGBoost, LightGBM); ensemble MLP + Random Forest;
hồi quy cho biến bị chặn (Tobit); loại cột `B` và đánh giá lại; tìm kiếm siêu tham số MLP rộng hơn (Optuna); triển khai
API dự đoán.

---

## Phụ lục

### A. Tái lập kết quả

```bash
python -m pip install -r requirements.txt
python main.py            # sinh toàn bộ bảng/biểu đồ trong reports/ và mô hình trong models/
python -m pytest          # 34 kiểm thử
```

Môi trường tạo kết quả: Python 3.13, PyTorch 2.15 (CPU, 1 luồng), scikit-learn 1.9, NumPy 2.5, pandas 3.0,
matplotlib 3.11; seed 42. Chi tiết: `models/metadata.json`, `reports/metrics/run_summary.json`.

### B. Tài liệu tham khảo

1. Harrison, D., & Rubinfeld, D. L. (1978). Hedonic prices and the demand for clean air. *Journal of Environmental
   Economics and Management*, 5(1), 81–102.
2. Paszke, A. et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *NeurIPS*.
3. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
4. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
5. Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. *ICLR*.
