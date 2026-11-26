"""Kiểm thử end-to-end: chạy toàn bộ quy trình ở chế độ nhanh vào thư mục tạm, rồi dự đoán."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import load_config
from src.pipeline import run_pipeline
from src.predict import predict


@pytest.fixture(scope="module")
def pipeline_result(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    overrides = {
        "paths": {
            "processed_dir": str(out / "processed"),
            "models_dir": str(out / "models"),
            "figures_dir": str(out / "figures"),
            "metrics_dir": str(out / "metrics"),
            "logs_dir": str(out / "logs"),
        }
    }
    cfg = load_config(quick=True, overrides=overrides)
    return run_pipeline(cfg, skip_eda=False), out


def test_pipeline_produces_all_artifacts(pipeline_result):
    result, out = pipeline_result
    for name in ["mlp", "linear_regression", "decision_tree", "random_forest"]:
        assert (out / "models" / f"{name}.joblib").exists()
    for file in [
        "models/metadata.json",
        "models/mlp_checkpoint.pt",
        "metrics/metrics_comparison.csv",
        "metrics/test_metrics.csv",
        "metrics/cv_folds.csv",
        "metrics/summary.md",
        "figures/eda/03_correlation_heatmap.png",
        "figures/evaluation/predicted_vs_actual.png",
        "figures/evaluation/mlp_learning_curve.png",
        "processed/train.csv",
    ]:
        assert (out / file).exists(), file


def test_pipeline_metrics_are_reasonable(pipeline_result):
    result, _ = pipeline_result
    comparison = result["comparison"]
    assert len(comparison) == 4
    # ngay cả ở chế độ nhanh, mọi mô hình phải tốt hơn hẳn việc đoán bằng giá trung bình (R² = 0)
    assert (comparison["R2"] > 0.5).all()
    assert result["best_model"] in comparison.index


def test_train_and_test_do_not_overlap(pipeline_result):
    result, _ = pipeline_result
    assert set(result["data"]["X_train"].index).isdisjoint(result["data"]["X_test"].index)


def test_predict_with_saved_models(pipeline_result):
    result, out = pipeline_result
    sample = (
        result["data"]["X_test"].head(5).rename(columns=str.lower)
    )  # tên cột chữ thường vẫn được
    preds = predict(sample, model_name="all", models_dir=out / "models")
    pred_cols = [c for c in preds.columns if c.startswith("pred_")]
    assert len(pred_cols) == 4
    assert preds[pred_cols].notna().all().all()
    best = predict(sample, model_name="best", models_dir=out / "models")
    assert f"pred_{result['best_model']}" in best.columns


def test_predict_rejects_missing_features(pipeline_result):
    _, out = pipeline_result
    with pytest.raises(ValueError):
        predict(pd.DataFrame({"RM": [6.0]}), models_dir=out / "models")
