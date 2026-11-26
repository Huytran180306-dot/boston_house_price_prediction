"""Huấn luyện toàn bộ mô hình (MLP PyTorch + 3 mô hình truyền thống) theo cùng một quy trình."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator

from src.models import MODEL_DISPLAY_NAMES, create_model, enabled_models
from src.training.tuning import build_pipeline, make_cv, tune_model

logger = logging.getLogger("boston")


def train_all_models(
    cfg: dict[str, Any],
    preprocessor: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, dict[str, Any]]:
    """Với mỗi mô hình được bật: tạo pipeline → GridSearchCV (K-fold trên tập train) → fit lại
    cấu hình tốt nhất trên toàn bộ tập train.

    Returns:
        dict ``{tên_mô_hình: kết_quả_tune_model}``.
    """
    cv = make_cv(cfg["cv"]["n_splits"], cfg["seed"])
    scoring = cfg["cv"].get("scoring", "neg_root_mean_squared_error")
    results: dict[str, dict[str, Any]] = {}

    for name in enabled_models(cfg["models"]):
        model_cfg = cfg["models"][name]
        pipeline = build_pipeline(preprocessor, create_model(name, model_cfg.get("params")))
        param_grid = model_cfg.get("param_grid") or {}
        n_candidates = 1
        for values in param_grid.values():
            n_candidates *= len(values)
        logger.info(
            "  • %-18s %3d cấu hình × %d fold ...",
            MODEL_DISPLAY_NAMES[name],
            n_candidates,
            cv.get_n_splits(),
        )
        result = tune_model(pipeline, param_grid, X_train, y_train, cv=cv, scoring=scoring)
        results[name] = result
        logger.info(
            "    → CV RMSE = %.3f ± %.3f | tham số tốt nhất: %s | %.1fs",
            result["cv_rmse"],
            result["cv_rmse_std"],
            result["best_params"] or "(mặc định)",
            result["tuning_time_s"],
        )
    return results
