"""Bước 9–10 – Đánh giá trên tập test, kiểm định chéo, độ quan trọng đặc trưng và so sánh mô hình."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

from src.evaluation.metrics import regression_metrics
from src.models import MODEL_DISPLAY_NAMES


def evaluate_on_test(
    models: Mapping[str, Pipeline], X_test: pd.DataFrame, y_test: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dự đoán trên tập test (chưa từng dùng khi huấn luyện/tinh chỉnh) và tính các độ đo.

    Returns:
        (bảng độ đo – mỗi dòng một mô hình, bảng dự đoán – cột ``y_true`` và mỗi mô hình một cột)
    """
    rows, preds = [], {"y_true": np.asarray(y_test, dtype=float)}
    for name, model in models.items():
        start = time.perf_counter()
        y_pred = model.predict(X_test)
        elapsed_ms = (time.perf_counter() - start) * 1000
        preds[name] = np.asarray(y_pred, dtype=float)
        rows.append({"model": name, **regression_metrics(y_test, y_pred), "predict_ms": elapsed_ms})
    metrics = pd.DataFrame(rows).set_index("model")
    return metrics, pd.DataFrame(preds, index=X_test.index)


def cross_validate_models(
    models: Mapping[str, Pipeline],
    X: pd.DataFrame,
    y: pd.Series,
    cv: KFold,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kiểm định chéo K-fold mỗi pipeline (giữ nguyên siêu tham số đã chọn, fit lại từ đầu mỗi fold)
    để đánh giá độ ổn định của mô hình thay vì chỉ dựa vào một lần chia train/test.

    Returns:
        (kết quả từng fold, bảng tóm tắt mean ± std)
    """
    scoring = {"RMSE": "neg_root_mean_squared_error", "MAE": "neg_mean_absolute_error", "R2": "r2"}
    fold_rows = []
    for name, model in models.items():
        res = cross_validate(clone(model), X, y, cv=cv, scoring=scoring, n_jobs=1)
        for fold in range(len(res["fit_time"])):
            fold_rows.append(
                {
                    "model": name,
                    "fold": fold + 1,
                    "RMSE": -res["test_RMSE"][fold],
                    "MAE": -res["test_MAE"][fold],
                    "R2": res["test_R2"][fold],
                    "fit_time_s": res["fit_time"][fold],
                }
            )
    folds = pd.DataFrame(fold_rows)
    summary = folds.groupby("model", sort=False)[["RMSE", "MAE", "R2", "fit_time_s"]].agg(
        ["mean", "std"]
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return folds, summary


def permutation_importance_frame(
    models: Mapping[str, Pipeline],
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Độ quan trọng hoán vị: RMSE tăng bao nhiêu khi xáo trộn ngẫu nhiên một đặc trưng.

    Áp dụng được cho *mọi* mô hình (kể cả MLP) nên so sánh được giữa các mô hình với nhau.
    """
    rows = []
    for name, model in models.items():
        result = permutation_importance(
            model,
            X,
            y,
            scoring="neg_root_mean_squared_error",
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=1,
        )
        for feature, mean, std in zip(X.columns, result.importances_mean, result.importances_std):
            rows.append(
                {"model": name, "feature": feature, "importance": mean, "importance_std": std}
            )
    return pd.DataFrame(rows)


def build_comparison_table(
    test_metrics: pd.DataFrame,
    cv_summary: pd.DataFrame,
    training: Mapping[str, Mapping[str, Any]],
) -> pd.DataFrame:
    """Bảng so sánh tổng hợp: độ đo test + RMSE/R² kiểm định chéo + thời gian huấn luyện + xếp hạng."""
    table = test_metrics[["MSE", "RMSE", "MAE", "MAPE", "R2"]].copy()
    table["CV_RMSE_mean"] = cv_summary["RMSE_mean"]
    table["CV_RMSE_std"] = cv_summary["RMSE_std"]
    table["CV_R2_mean"] = cv_summary["R2_mean"]
    table["train_time_s"] = [training[name]["fit_time_s"] for name in table.index]
    table["rank_test_RMSE"] = table["RMSE"].rank(method="min").astype(int)
    table.insert(0, "display_name", [MODEL_DISPLAY_NAMES.get(i, i) for i in table.index])
    return table.sort_values("RMSE")


def markdown_table(df: pd.DataFrame, float_format: str = "{:.3f}", index: bool = True) -> str:
    """Chuyển DataFrame thành bảng Markdown (không cần thư viện ``tabulate``)."""
    frame = df.reset_index() if index else df.copy()
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    sep = "|" + "|".join(["---"] * len(frame.columns)) + "|"
    lines = [header, sep]
    for _, row in frame.iterrows():
        cells = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                cells.append(float_format.format(value))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
