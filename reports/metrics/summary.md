# Tóm tắt kết quả (tự sinh bởi `main.py`)

- Thời điểm chạy: 2026-11-27T03:43:12 – thời gian chạy 101.2 giây
- Dữ liệu: 404 mẫu train, 102 mẫu test, 13 đặc trưng
- Mô hình được chọn (CV RMSE nhỏ nhất): **Random Forest**

## So sánh trên tập test và kiểm định chéo

| Mô hình | MSE | RMSE | MAE | MAPE (%) | R² | CV RMSE (TB) | CV RMSE (std) | Thời gian train (s) |
|---|---|---|---|---|---|---|---|---|
| MLP (PyTorch) | 17.375 | 4.168 | 2.273 | 9.861 | 0.830 | 3.409 | 0.379 | 0.992 |
| Random Forest | 18.662 | 4.320 | 2.318 | 9.975 | 0.817 | 3.188 | 0.358 | 0.327 |
| Linear Regression | 26.767 | 5.174 | 3.243 | 13.142 | 0.738 | 4.169 | 0.325 | 0.008 |
| Decision Tree | 31.829 | 5.642 | 3.382 | 16.354 | 0.688 | 4.108 | 0.858 | 0.009 |

Đơn vị MSE: (nghìn USD)²; RMSE, MAE: nghìn USD. MSE: Sai số bình phương trung bình; RMSE: Căn bậc hai MSE (cùng đơn vị nghìn USD); MAE: Sai số tuyệt đối trung bình (nghìn USD); MAPE (%): Sai số phần trăm tuyệt đối trung bình; R²: Hệ số xác định (1 là hoàn hảo).

## Siêu tham số tốt nhất

- **MLP (PyTorch)**: {'dropout': 0.0, 'hidden_layers': [64, 32], 'learning_rate': 0.001}
- **Linear Regression**: mặc định (không có siêu tham số cần tinh chỉnh)
- **Decision Tree**: {'max_depth': 6, 'min_samples_leaf': 4, 'min_samples_split': 10}
- **Random Forest**: {'max_depth': None, 'max_features': 0.5, 'min_samples_leaf': 1}

MLP: 3009 tham số, early stopping tại epoch 76 (chạy 116 epoch).

## Đặc trưng quan trọng nhất (permutation importance, trung bình các mô hình)

1. LSTAT (RMSE tăng 3.42)
2. RM (RMSE tăng 2.71)
3. RAD (RMSE tăng 1.04)
