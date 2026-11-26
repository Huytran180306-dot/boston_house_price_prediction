"""Bước 6–8 – Xây dựng pipeline (tiền xử lý + mô hình), tinh chỉnh siêu tham số bằng GridSearchCV
và huấn luyện lại mô hình tốt nhất trên toàn bộ tập train."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import Pipeline


def build_pipeline(preprocessor: BaseEstimator, model: BaseEstimator) -> Pipeline:
    """Ghép bộ tiền xử lý và mô hình thành một Pipeline → tiền xử lý luôn được fit lại trên đúng
    dữ liệu train của mỗi fold, không rò rỉ thông tin từ fold validation/test."""
    return Pipeline([("preprocessor", clone(preprocessor)), ("model", model)])


def make_cv(n_splits: int, random_state: int) -> KFold:
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def tune_model(
    pipeline: Pipeline,
    param_grid: dict[str, list[Any]] | None,
    X: pd.DataFrame,
    y: pd.Series,
    cv: KFold,
    scoring: str = "neg_root_mean_squared_error",
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Tinh chỉnh siêu tham số (nếu có lưới) rồi huấn luyện lại cấu hình tốt nhất trên toàn bộ X, y.

    Returns:
        dict gồm ``pipeline`` (đã fit), ``best_params``, ``cv_rmse`` (RMSE kiểm định chéo của cấu hình
        tốt nhất), ``cv_rmse_std``, ``n_candidates``, ``tuning_time_s``, ``fit_time_s`` và
        ``cv_results`` (DataFrame toàn bộ kết quả lưới, có thể rỗng).
    """
    start = time.perf_counter()
    if param_grid:
        grid = {f"model__{key}": list(values) for key, values in param_grid.items()}
        search = GridSearchCV(
            pipeline, grid, cv=cv, scoring=scoring, n_jobs=n_jobs, refit=True, error_score="raise"
        )
        search.fit(X, y)
        best_idx = search.best_index_
        results = pd.DataFrame(search.cv_results_)
        best_pipeline = search.best_estimator_
        best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        cv_rmse = float(-results.loc[best_idx, "mean_test_score"])
        cv_rmse_std = float(results.loc[best_idx, "std_test_score"])
        n_candidates = len(results)
        fit_time = float(search.refit_time_)
    else:
        scores = cross_val_score(clone(pipeline), X, y, cv=cv, scoring=scoring, n_jobs=n_jobs)
        fit_start = time.perf_counter()
        best_pipeline = clone(pipeline).fit(X, y)
        fit_time = time.perf_counter() - fit_start
        results = pd.DataFrame()
        best_params = {}
        cv_rmse, cv_rmse_std = float(-np.mean(scores)), float(np.std(scores))
        n_candidates = 1

    return {
        "pipeline": best_pipeline,
        "best_params": best_params,
        "cv_rmse": cv_rmse,
        "cv_rmse_std": cv_rmse_std,
        "n_candidates": n_candidates,
        "tuning_time_s": time.perf_counter() - start,
        "fit_time_s": fit_time,
        "cv_results": results,
    }


def summarize_cv_results(cv_results: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
    """Rút gọn ``cv_results_`` của GridSearchCV: top-k cấu hình theo RMSE (để đưa vào báo cáo)."""
    if cv_results.empty:
        return cv_results
    param_cols = [c for c in cv_results.columns if c.startswith("param_")]
    out = cv_results[param_cols + ["mean_test_score", "std_test_score", "rank_test_score"]].copy()
    out = out.rename(columns={c: c.replace("param_model__", "") for c in param_cols})
    out["cv_rmse"] = -out.pop("mean_test_score")
    out["cv_rmse_std"] = out.pop("std_test_score")
    return out.sort_values("rank_test_score").head(top_k).reset_index(drop=True)
