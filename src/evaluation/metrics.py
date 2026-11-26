"""Các độ đo đánh giá mô hình hồi quy."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)

# Tên hiển thị và chiều tốt hơn của từng độ đo
METRIC_INFO: dict[str, dict[str, str]] = {
    "MSE": {"label": "MSE", "better": "lower", "desc": "Sai số bình phương trung bình"},
    "RMSE": {"label": "RMSE", "better": "lower", "desc": "Căn bậc hai MSE (cùng đơn vị nghìn USD)"},
    "MAE": {"label": "MAE", "better": "lower", "desc": "Sai số tuyệt đối trung bình (nghìn USD)"},
    "MAPE": {
        "label": "MAPE (%)",
        "better": "lower",
        "desc": "Sai số phần trăm tuyệt đối trung bình",
    },
    "R2": {"label": "R²", "better": "higher", "desc": "Hệ số xác định (1 là hoàn hảo)"},
}


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Tính MSE, RMSE, MAE, MAPE (%) và R² giữa giá trị thật và giá trị dự đoán."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Kích thước không khớp: {y_true.shape} và {y_pred.shape}")
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MAPE": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
        "R2": float(r2_score(y_true, y_pred)),
    }
